# When Does a Hand-Written INT8 GQA Decode Kernel Beat Tensor-Core FP16?

In grouped-query attention (GQA), multiple query heads share each KV head—for example, in Llama-3.2-3B, 3 query heads share each of the 8 KV heads (`G = 3`). Standard tensor-core attention kernels (such as Triton's `tl.dot`) require matrix tiles of at least 16 rows (`M >= 16`), so during single-token decode a `G = 3` group has to be padded with 13 rows of zeros. That means **81.2% of the tile is dead computation** (and extra register pressure), which on Turing causes latency to collapse to ~500 us.

To avoid that padding waste—and halve KV-cache memory traffic at the same time—I wrote an unpadded decode-attention kernel that stores the KV cache in INT8 and runs on plain CUDA cores (SIMT, using `__dp4a`) instead of tensor cores. The question I wanted to answer is simple: **when does an unpadded SIMT INT8 kernel actually beat a tensor-core FP16 kernel across GPU generations, and why?**

**Short answer.** In batched serving (`B=32`, context 8192), my kernel is **1.53x faster than the best FP16 baseline on A100** and **1.62x faster on H100**, reaching 82-84% of the pure INT8 memory-read floor. It **loses on B200 (0.80x)** and **at `B=1` on all three HBM GPUs**.

The main things I got out of the project:

- **Turing kernel & quality check:** Stripping `tl.dot` padding and warp barriers (`BAR.SYNC` 44 to 0) hit 99.7% of the FP16 load floor on RTX 2080 Ti, and no-Hadamard INT8 matched FP16 on Wikitext-2 (+0.0007 PPL).
- **Latency diagnosis:** A 5-rung ablation ladder and `ncu` showed the initial CUDA `__dp4a` kernel was mostly waiting on global memory (`long_scoreboard` 69–71%), not limited by INT8 unpacking.
- **Register-prefetch fix:** Loading the next tile into registers before computing the current one beat `cp.async` and gave 1.34x–1.53x over the original kernel across A100, H100, and B200 (82–84% of the INT8 load floor on A100/H100).
- **Cross-GPU limits (6 GPUs):** Cold-L2 sweeps across `sm_75`–`sm_120` showed where SIMT INT8 wins and loses, overturning three of my earlier hypotheses (Section 10).

### A few terms used throughout

- GQA group size `G`: how many query heads share one KV head. Llama-3.2-3B has 24 query heads and 8 KV heads, so `G = 3`.
- Decode attention: generating one token at a time. Each step reads the whole KV cache once, so it is mostly a memory-bandwidth problem.
- Split-KV: the KV cache is split into `sp` chunks that different thread blocks process in parallel (Stage 1). A second small kernel merges the partial results (Stage 2).
- Padded tensor-core kernel: a kernel using `tl.dot`, which needs tiles of at least 16 rows, so with `G = 3` most of the tile is padding.
- Cold-L2: the cache is read from DRAM, not from the GPU's L2 cache. At small batch sizes the KV cache can fit entirely in L2 on newer GPUs, which makes timings look much better than real serving.
- Load-only kernel: a kernel that just reads the same bytes and does no attention math. It is my estimate of the fastest any attention kernel could possibly run.

---

## 1. Setup and Methodology

### Hardware

Two different GPUs are called "Blackwell": the RTX PRO 5000 (`sm_120`, GDDR7) and the B200 (`sm_100`, HBM3e). I keep them separate everywhere. Also, I used two different A100s: an A100-SXM4-40GB for the early exploratory runs and an A100 80GB PCIe for the final sweep. I never compare numbers across the two.

| GPU | Arch | SMs | Memory | L2 | Measured read BW | Role |
|---|---|---|---|---|---|---|
| RTX 2080 Ti | `sm_75` (Turing) | 68 | 11 GB GDDR6 | 5.5 MB | 588.0 GB/s | Kernel development |
| NVIDIA L4 | `sm_89` (Ada) | 58 | 24 GB GDDR6 | 48 MB | 260.1 GB/s | Cross-arch check (`orig` kernel only) |
| RTX PRO 5000 | `sm_120` | 110 | 48 GB GDDR7 | 96 MB | 1,199.3 GB/s | Cross-arch check (`orig` kernel only) |
| A100-SXM4-40GB | `sm_80` (Ampere) | 108 | 40 GB HBM2e | 40 MB | 1,410.8 GB/s | Early `cp.async` and cold-L2 runs |
| A100 80GB PCIe | `sm_80` | 108 | 80 GB HBM2e | 40 MB | not measured (INT8 load-only at B=32 is 354.3 us, about 1.52 TB/s effective on 537 MB) | Final sweep |
| H100 80GB HBM3 | `sm_90` (Hopper) | 132 | 80 GB HBM3 | 50 MB | 3,045.6 GB/s | Final sweep, ladder, ncu |
| NVIDIA B200 | `sm_100` | 148 | HBM3e | 126.5 MB | 5,948.1 GB/s | Final sweep, ladder, ncu |

The "measured read BW" column comes from a 1 GB `torch.sum` reduction. That is a simple, reproducible number, but it probably under-saturates the bus on the fastest parts (see Section 7 for the B200 case), so I treat it as a conservative reference and not as the hardware peak.

### Workload

Llama-3.2-3B shapes: `H_Q = 24`, `H_KV = 8`, `G = 3`, `D = 128`, 28 layers, context `S = 8192`.

- `B=1`, cold-L2: 32 MiB of FP16 KV, or 16 MiB in INT8.
- `B=32`: 1,024 MiB of FP16 KV, or 512 MiB in INT8. This is bigger than every L2 cache, so it is a true DRAM-bound serving case.

### Kernels

- FP16 SIMT: a 1-warp, unpadded Split-KV Triton kernel. Phase 2 also has a CUDA version with 128-bit register prefetch.
- INT8 `dp4a` (CUDA): each warp (32 threads = 4 tokens x 8 `uint4` chunks) does Stage 1 with `__dp4a`. The static per-channel key scale is folded into the INT8 query, and values use a per-token FP16 scale. Three variants:
  - `orig`: loads a tile, waits, computes, then loads the next one.
  - `reg_prefetch`: issues the loads for tile `i+1` into registers before computing tile `i`.
  - `cp_async`: a 3- or 4-stage `cp.async` ring buffer in shared memory.
- Load-only control: a Triton INT8 load-only kernel (4 warps, vectorized `int32` loads). It reaches 90.98 us at `B=32` on B200, about 99% of the 5.95 TB/s measured bus, so I treat it as the real ceiling. An earlier 1-warp CUDA loader used in the ladder gave 128.74 us on B200. That was a weaker floor, which I only noticed later.

### Baselines

- PyTorch `scaled_dot_product_attention` with `enable_gqa=True`. I checked this with a control that expands K/V manually: the expanded version is 2.5x-2.8x slower, so `enable_gqa=True` is not secretly reading 3x the KV.
- FlashInfer: `single_decode_with_kv_cache` at `B=1`, and `BatchDecodeWithPagedKVCacheWrapper` (`page_size=16`, both SIMT and tensor-core modes) at `B=32`.
- Padded `tl.dot` (`BLOCK_G=16`).

### Timing protocol

- Every timing is a replay of a static CUDA graph, reported as median [p10, p90] over 60 iterations after warmup.
- Cold-L2 at `B=1` is forced by cycling through several KV buffers totaling more than 2.2x the L2 size. `B=32` is already larger than L2.
- Every kernel gets its best split count (`sp` in {2,4,8,16,32,64} at `B=32`; {32,64,128,256} at `B=1`), and I compare best against best.
- Modal containers: CUDA 12.8.1, driver 620.70.06. GPU clocks were not locked, and idle SM clocks were sampled before warmup. `ncu` ran with `--clock-control none`.

---

## 2. Turing Results (RTX 2080 Ti)

- Why the padded tensor-core kernel is slow here. With `G = 3` forced into a `BLOCK_G = 16` tile, 81.2% of the rows are padding. The kernel takes 498.6 us (207 registers, 12 `BAR.SYNC`). Making the tile bigger does not help: `BLOCK_G = 32` hits the 255-register limit and spills (664 B of spill stores), and `BLOCK_G = 64` spills 4,700 B and takes 3,765.76 us.
- The fix on Turing: one warp, no padding. With `num_warps=1`, `BLOCK_K=16`, `sp=32`, the kernel replaces block-wide reductions with warp shuffles. `BAR.SYNC` goes from 44 (`w=2`, 84.52 us) to 0, and the time drops to 66.78 us, which is 7.47x faster than the padded kernel and 99.7% of the 67.0 us FP16 load-only floor.
- Crossover. Against the padded kernel, SIMT wins by 2.02x-7.47x for `G <= 8` and crosses over around `G = 11`.
- An honest note on the 7.5x number. It is a rescue of a bad baseline, not a 7.5x gain over an ideal FP16 kernel. The INT8 version (62.56 us) is only 1.07x faster than the FP16 SIMT kernel at `B=1`.
- Bandwidth at `B=32`, `S=8192`. INT8 K+V is 536,870,912 bytes. In the Hadamard write+read benchmark (`quantize_on_write.csv`), the read-only INT8 path takes 1,226.55 us, which is 437.7 GB/s (74.4% of the 588 GB/s bus). The no-Hadamard `dp4a` kernel takes 1,159.7 us, which is 464 GB/s (79%); that number comes from `bench/benchmarks/bench_dp4a_nohad.py`. The 588 GB/s figure is the measured bus peak, not a kernel result.

---

## 3. Cross-Architecture Findings

### What did not carry over from Turing

- The `tl.dot` collapse disappears on `sm_80` and newer. Checking the compiled code shows why: the padded tensor-core kernel uses 16-24 `cp.async` (`LDGSTS`) instructions at `num_stages` 2-3 with only 64-96 registers, while the SIMT kernels emit zero. Turing has no `cp.async`, so the padded kernel had no good way to hide memory latency there.
- The crossover moves from `G = 11` to `G = 3-4`. On RTX PRO 5000 at `B=32`, SIMT FP16 and padded tensor cores are essentially tied at `G = 3` (881 vs 927 us) and `G = 4` (933 vs 927 us), and SIMT loses badly at larger `G`.

### What did carry over

- The 1-warp, no-barrier rule -> On RTX PRO 5000 at `bk=16`, `sp=64`: 18.46 us at `w=1`, 32.79 us at `w=2`, 79.84 us at `w=4`.
- Stage 2 cost grows linearly with split count (about 0.055 us per split), which limits how aggressively I can split at `B=1`.
- L2 caches changed the measurement. On newer GPUs the whole `B=1` KV cache fits in L2 (for example 18.4 us on RTX PRO 5000 when warm), so warm timings hide DRAM. That is why I switched to cold-L2 buffer cycling.

### GDDR parts (L4, RTX PRO 5000)

Even the original kernel is already at the memory bus here. L4: 2,076.1 us at `B=32` (2.04x over FP16). RTX PRO 5000: 457.3 us (1.92x over SIMT FP16, about 98% of 1,199 GB/s). Two caveats: I did not re-run these with `reg_prefetch`, though I don't expect a big change since they are already near the bus. Also, on L4 the kernel ran slightly faster than my load-only control (2,076 vs 2,259 us), so that control is not a perfect floor on that GPU.

---

## 4. The Diagnosis: A Cost Ladder, Then Nsight Compute

Before any optimization, the original INT8 kernel at `B=32` took almost the same time on H100 (348-353 us) and B200 (352-362 us), even though B200 has about twice the memory bandwidth. In bandwidth terms that is only about 1.5 TB/s on both chips (537 MB in about 352 us). A kernel that is truly limited by memory bandwidth would not behave like that.

### The 5-rung ladder (`B=32`, `sp=8`)

I built the kernel up one step at a time, starting from the load-only kernel, to see where the time goes.

| Rung | H100 | B200 |
|---|---|---|
| R1: load only (1-warp CUDA) | 181.21 us | 128.74 us |
| R2: + unpack V | 204.29 us | 147.86 us |
| R3: + `dp4a` for QK | 221.28 us | 285.09 us |
| R4: + online softmax | 305.83 us | 317.93 us |
| R5: full `orig` kernel | 348.26 us | 351.61 us |

The per-step jumps differ a lot between the two chips (for example R3 adds 17 us on H100 and 137 us on B200), and steps overlap, so I don't treat them as clean per-feature costs. R5 is the number I trust. What the ladder does show is that unpacking V adds only 19-23 us (about 9-14% of the gap), so unpacking was not the main bottleneck.

### What Nsight Compute said (full original kernel, `B=32`, `sp=8`)

| Metric | H100 | B200 |
|---|---|---|
| `long_scoreboard` stall (waiting on global memory) | 69.2% | 71.3% |
| `mio_throttle` (shuffle throughput) | 0.61% | 0.91% |
| `math_pipe_throttle` (ALU) | 0.58% | 0.28% |
| warps active | 23.8% | 21.1% |

On the R3 rung, `long_scoreboard` was 88-89%.

So the original kernel was mostly latency-bound: each warp loaded one tile, sat waiting for it, did the math, and only then asked for the next tile. With few warps per SM, the memory system was never kept busy. The low `mio_throttle` number rules out shuffle throughput as the problem, but not shuffle latency.

---

## 5. The Fix: Register Prefetch

### The change

In `dp4a_reg_prefetch_stage1_kernel`, I load KV tile `i+1` into registers before doing the `dp4a`, softmax and P.V work on tile `i`. The kernel still has `BAR.SYNC = 0`.

### Cost and effect (`B=32`, `sp=8`, `orig` to `reg_prefetch`)

| GPU | Registers/thread | Warps active | Issue active | `long_scoreboard` |
|---|---|---|---|---|
| A100 PCIe | 96 to 120 | 27.55% to 18.60% | 41.81% to 53.05% | 63.15% to 35.31% |
| H100 | 96 to 120 | 23.82% to 23.42% | 37.89% to 64.59% | 69.00% to 46.19% |
| B200 | 96 to 122 | 21.13% to 19.49% | 30.53% to 58.09% | 71.41% to 24.73% |

The fix costs about 24-26 extra registers per thread (and lowers occupancy on A100), but stalls on memory drop sharply and the SM spends much more time actually issuing instructions.

### Correctness

Across 4 seeds at `(B=1, sp=64)` and `(B=32, sp=8)`, the Stage 1 accumulators match within 1 FP32 ULP, and the final FP16 outputs are identical or within 1 FP16 ULP. I suspect the tiny difference comes from fast-math reordering floating-point adds when loads move, but I have not confirmed it by recompiling without `--use_fast_math`.

### cp.async

`cp.async` did not beat register prefetch in my implementation. The multi-stage versions took 238-242 us on H100 and 237-242 us on B200, versus 223 us (H100) and 194 us (B200) for register prefetch in the earlier experiment. I have not isolated why.

### Split count

Very low split counts are much slower at `B=32` (`sp=2, 4`: 559 / 326 us on H100, 643 / 339 us on B200, 802 / 508 us on A100). The best choice is `sp=8` on H100 and B200, and `sp=32` on A100.

Why does the best split count differs by GPU (B=32)?
Each thread block is a single warp, and there are 256 (batch x KV head) pairs, so the kernel launches 256 x sp warps. With only sp=2 or 4 (512 or 1,024 warps), each SM gets about 3.5 to 9.5 warps, which is too few to keep memory requests in flight. That is why those settings are slow.

The other limit is registers. At 120-122 registers per thread, an SM can hold 16 of these warps at once, so a whole GPU holds 1,728 (A100), 2,112 (H100) or 2,368 (B200). sp=8 launches 2,048. That fits in a single pass on H100 (97% full) and B200 (86% full), and going higher only adds Stage 2 work. On A100 it does not fit: 320 warps spill into a second, mostly empty pass. sp=32 (8,192 warps, about 4.7 passes) hides that tail, which fits with A100 preferring it (423.9 us).

This also fits A100's drop in warps-active after the fix (27.6% to 18.6%). I have not yet confirmed the pass counts with ncu.

---

## 6. Final Results (Phase 2, Cold-L2)

### Batched serving (`B=32`, `S=8192`)

| GPU | `orig` best (sp) | `reg_prefetch` best (sp) | Gain over `orig` | INT8 load-only | Best FP16 baseline | `reg_prefetch` vs best FP16 | % of load-only floor |
|---|---|---|---|---|---|---|---|
| A100 80GB PCIe | 566.27 us (8) | 423.94 us (32) | 1.34x | 354.30 us | Padded TC, 648.19 us | 1.53x faster | 83.6% |
| H100 80GB HBM3 | 346.11 us (64) | 226.18 us (8) | 1.53x | 185.12 us | FlashInfer TC, 366.24 us | 1.62x faster | 81.8% |
| B200 | 288.13 us (32) | 200.10 us (8) | 1.44x | 90.98 us | SDPA, 160.96 us | 0.80x (1.24x slower) | 45.5% |

Notes:

- Against FlashInfer's best mode, the speedup is 1.62x on both A100 (SIMT mode, 685.1 us) and H100 (TC mode, 366.24 us). On A100 the best FP16 baseline overall is Padded TC, so the headline there is 1.53x.
- H100 SDPA is noisy: median 418.2 us, p10-p90 of 353.5-419.7 us. FlashInfer TC and Padded TC (about 366 us) are more stable baselines.
- INT8 halves the bytes of FP16, so 2x is the theoretical ceiling for the speedup. At 1.62x, H100 reaches about 81% of that.
- FlashInfer at `B=32` reads a paged cache (`page_size=16`) while my kernel reads a contiguous one, so this comparison is not perfectly like for like (see Sections 11 and 12).

### Single request (`B=1`, `S=8192`, cold-L2)

`reg_prefetch` is 1.31x-1.49x faster than `orig` (59.62 to 40.05 us on A100, 38.81 to 29.35 us on H100, 46.07 to 35.07 us on B200). But it loses to FlashInfer and SDPA on all three HBM GPUs:

| GPU | `reg_prefetch` | FlashInfer | SDPA |
|---|---|---|---|
| A100 PCIe | 40.05 us | 33.18 us | 37.89 us |
| H100 | 29.35 us | 21.70 us | 19.51 us |
| B200 | 35.07 us | 21.64 us | 12.21 us |

![Phase 2 B=32 Headline](../results/plots/final_b32_cross_arch.png)
![Diagnosis Ladder & NCU](../results/plots/final_diagnosis_ladder_ncu.png)
![B=1 Decomposition & Splits](../results/plots/final_b1_and_splits.png)

---

## 7. Where It Loses, and Why

### At `B=1` on every HBM GPU

The cache is small (16 MiB), so fixed costs dominate. At `sp=64`, Stage 2 plus the gap between the two kernel launches takes 9.5-12.6 us, which is 27-36% of the total (10.70 us on A100, 9.48 us on H100, 12.60 us on B200). Stage 1 is another 10-14 us above the load-only kernel. Running inside CUDA graphs in a full model would probably hide part of the launch gap, but that is a guess I haven't measured.

### On B200 at `B=32`

Here `reg_prefetch` reaches only 45.5% of the load-only floor, with 58% issue-active and 24.7% `long_scoreboard`. SDPA and FlashInfer TC move FP16 at about 6.7 TB/s effective (1.074 GB in 160.96 us). That is above my measured 5.95 TB/s, and I think the most likely reason is that my bandwidth calibration (a 1 GB `torch.sum` reduction) under-saturates B200's HBM3e bus, which has a peak of about 8 TB/s, compared with fused attention kernels. Some L2 reuse between graph replays could also contribute, but with a 126.5 MB L2 that is at most about 12% of the 1.07 GB. I haven't separated the two explanations. The consequence is that any B200 "percent of bus" figure is relative to a conservative calibration, while the percentages of the load-only floor, which come from a real kernel, don't depend on it.

Since 58% issue-active is not a saturated pipeline, and the ladder showed unpacking is small, the B200 gap is no longer simply "waiting on memory". I don't know the exact cause yet. My main hypothesis is that INT8 tensor-core MMA instead of scalar CUDA-core accumulation would help, but that is untested.

### FP16 SIMT with prefetch (`B=32`)

696.32 us on A100 (about 7% behind Padded TC at 648.19 us), 407.52 us on H100 (FlashInfer TC is 366.24 us), and 347.36 us on B200 (SDPA is 160.96 us). Overall: FP16 SIMT wins clearly on Turing and on low-`G`, bandwidth-bound parts, comes close on A100, and trails tensor-core attention on H100 and B200.

---

## 8. Quality Check (Wikitext-2)

Setup: `Llama-3.2-3B-Instruct`, 64 test windows (131k tokens, context 2048), FP16 baseline perplexity 10.8738. Static key scales were calibrated on 4 validation windows.

| Variant | Perplexity change vs FP16 |
|---|---|
| No Hadamard, static K + per-token V | +0.0007 (+/- 0.0019 SE, indistinguishable from FP16) |
| Randomized Hadamard, static K + per-token V | +0.0120 (+/- 0.0021 SE) |
| Hadamard with dynamic INT8 Q | +0.0094 (a paired-SE script gave +0.0127 +/- 0.0023) |

A separate check of the `dp4a` INT8 output against an FP16 reference on synthetic tensors gives `rel_l2` of about 1.3e-2. That is INT8 quantization error, and is unrelated to the `orig` vs `reg_prefetch` comparison above.

The scope is one 3B model, one dataset, short context. I did not run a long-context or needle-in-a-haystack test.

---

## 9. Projected End-to-End Impact (Turing Only)

This section is a projection from kernel microbenchmarks, not an end-to-end measurement.

On the RTX 2080 Ti, vLLM 0.31.0 with W4A16 Marlin at `B=1`, `S=8192` takes 16.50 ms per token. Of that, vLLM's attention kernel takes 12.08 ms (73.2% of the step time). Swapping in my kernel would cost 66.78 us x 28 = 1.87 ms (FP16 SIMT) or 62.56 us x 28 = 1.75 ms (INT8). That projects about 10.2-10.3 ms saved per token, roughly 62% lower step time.

Almost all of that (about 62 points) comes from the FP16 SIMT kernel fixing the slow padded `tl.dot` baseline. INT8 adds less than one extra percentage point at `B=1`, while halving the KV memory footprint.

---

## 10. Initial Hypotheses Revised by Data

1. **"HBM parts are hardware-limited for INT8."** *Falsified by `ncu` + prefetch.* On A100 and H100, the original kernel only reached ~50–58% of the bus because of `long_scoreboard` latency stalls; register prefetch raises utilization to **82–84% of the INT8 load-only floor**.
2. **"FP16 SIMT is redundant on `sm_80+`."** *Overstated; refined.* It wins clearly on Turing and low-`G` bandwidth-bound GPUs, comes within ~7% of Padded TC on A100 at `B=32`, and trails tensor-core attention on H100 and B200.
3. **"There is no INT8 speedup on H100."** *Holds at `B=1`, falsified at `B=32`.* Cold `B=1` still trails FP16 baselines (`29.4 vs. 19.5 us` SDPA), but in batched serving (`B=32`) `reg_prefetch` beats FlashInfer TC by **1.62x**.
4. **Pre-registered decision rules (written before the final sweep):**
   - *Rule 1: prefetch yields at least 1.3x over `orig` on H100 and B200.* **Passed** (1.53x and 1.44x best-vs-best).
   - *Rule 2: if INT8 loses to cold SDPA at `B=1` on H100, restrict latency claims to batched serving.* **Triggered** (`29.35 vs. 19.51 us`) — restricted HBM latency claims to `B=32`.
   - *Rule 3: if FP16 SIMT with prefetch does not beat SDPA on HBM, revise the "redundant" claim.* **Triggered** — replaced with the architecture-dependent summary above.

---

## 11. Related Work

My work sits between two literatures: decode-attention GPU kernels and serving engines, and KV-cache quantization. The question I asked is how fast decode attention runs on an 8-bit KV cache across GPU generations, and what limits it.

### Decode attention kernels and engines

- FlashDecoding (Dao et al., 2023) popularized splitting the KV sequence across thread blocks so that small-batch decode can fill the whole GPU. FlashDecoding++ (Hong et al., MLSys 2024) added asynchronous softmax and a flat-GEMM optimization aimed at the wasted padding when the query dimension is tiny. My Stage 1 / Stage 2 structure follows the same split-KV idea, and my `B=1` breakdown measures how much the Stage 2 reduction still costs on HBM GPUs (9.5-12.6 us). My Turing finding about padding in `tl.dot` is the same underlying problem that flat GEMM tries to solve.
- FlashInfer (Ye et al., MLSys 2025) is a serving-oriented attention engine with paged (block-sparse) KV formats, load-balanced scheduling and CUDA-Graph-friendly kernels, with both SIMT and tensor-core paths. It is my main FP16 baseline. My `reg_prefetch` kernel is 1.62x faster than FlashInfer's best mode at `B=32` on A100 and H100, and slower at `B=1` on all three HBM GPUs and at `B=32` on B200 (169.4 vs 200.1 us in tensor-core mode). One caveat: FlashInfer reads a paged cache and my kernel reads a contiguous one, so part of the gap could be the cost of paging, and my number may drop once I add a paged adapter.
- PyTorch SDPA (`enable_gqa=True`) dispatches between FlashAttention, cuDNN and memory-efficient kernels. My expanded-heads control shows it does not materialize 3x the KV, but it still trails FlashInfer and Padded TC on A100 (1,004.5 us vs 685.1 us for FlashInfer SIMT) and has a wide spread on H100 (353-420 us). That is why I use FlashInfer and Padded TC as the main baselines.

### Quantized attention and KV compression

- SageAttention (Zhang et al., ICLR 2025) and SageAttention2 (ICML 2025) speed up attention by running the Q.K product in INT8 (INT4 in the second paper) on tensor cores, and use low-precision floating point for P.V. They mainly target compute-bound cases such as prefill and long sequences. GQA decode with `G = 3` is memory-bound and uses only a few rows of a tensor-core tile, so I went after memory latency on CUDA cores (`__dp4a` plus prefetch) and not tensor-core throughput. On B200 I fall short and the cause is not isolated. INT8 tensor-core MMA is my main hypothesis for what to try next.
- KIVI (Liu et al., ICML 2024) showed that keys have outlier channels and values do not, so keys should be quantized per channel and values per token, at 2 bits. My INT8 layout uses the same split (`s_k` per channel, `s_v_tok` per token) and at 8 bits it is nearly lossless on Llama-3.2-3B (+0.0007 perplexity).
- QuaRot (Ashkboos et al., NeurIPS 2024) uses Hadamard rotations to remove outliers so 4-bit inference works. I tried a randomized Hadamard on INT8 keys (+0.0120 perplexity) and found that on Llama-3.2-3B at 8 bits, unrotated static keys were slightly better (+0.0007) and avoid the rotation cost. At 4 bits and below I would expect rotation to matter much more.
- TurboQuant (Zandieh et al., arXiv:2504.19874, ICLR 2026) is a calibration-free online vector quantizer. It applies a random rotation, then scalar quantization, then a 1-bit QJL sketch of the residual so inner products stay unbiased. The paper reports quality neutrality at about 3.5 bits per channel on KV cache.

### How the quantization work connects to mine

I measured how fast one bit width (INT8) actually runs and what hardware limits appear. A lower-bit cache cuts memory traffic further, which would make the memory-latency problem I diagnosed matter even more, but it also adds bit-unpacking work. At 8 bits, unpacking was only 9-14% of the gap. I would not assume that holds at 4 bits or below, and it needs re-testing. Quality results at 2-4 bits do not transfer to my 8-bit results or the other way around. I did not benchmark KIVI, QuaRot, TurboQuant, SageAttention or FP8 KV kernels directly.

---

## 12. Limitations

- No FP8 KV baseline. FP8 moves the same number of bytes as INT8, so I expect it to match INT8 where decode is DRAM-bound, but I did not test it.
- Quality was tested on one model and one dataset (Llama-3.2-3B, Wikitext-2, context 2048).
- My kernel uses a contiguous `[B, S, H_KV, D]` layout. FlashInfer at `B=32` uses a paged layout, so the comparison is not like for like. There is also no paged KV and no vLLM integration for my HBM results.
- Cold-L2 is emulated by cycling buffers, and GPU clocks were unlocked.
- My read-bandwidth calibration (`torch.sum`) appears to under-saturate B200's bus, so B200 "percent of bus" numbers are relative to a conservative reference.
- The B200 `B=32` shortfall (45.5% of the load-only floor) is not explained beyond the counters I measured.
- The GDDR runs (L4, RTX PRO 5000) were not re-run with `reg_prefetch`.
- The ladder was run on `orig`, not on `reg_prefetch`. I haven't repeated it after the fix.

---

## 13. Future Work

### Making the kernel work in a real serving system

- Paged KV-cache adapter. Make the kernel read vLLM's paged block layout instead of a contiguous cache. This adds a block-table lookup before each tile load, and that dependent load may interact with register prefetch. I don't know yet how much of the gain survives, so this is the first thing to test. It would also give a like-for-like comparison with FlashInfer. Quantize-on-write (measured as negligible on Turing) would go in the same change.
- End-to-end serving study. Run the kernel inside vLLM with chunked prefill and mixed prefill+decode batches, so any speedup is a measured full-system number and not a kernel microbenchmark. Prefill adds compute that dilutes attention gains, so I expect the full-system speedup to be smaller than the kernel-level one.
- Fused Stage 2. Merge the reduction into the main kernel (last-block-reduces, or a tree reduction) to remove the 9.5-12.6 us `B=1` gap. Inside CUDA graphs, part of that may already disappear, so it is worth measuring first.

### Understanding the remaining gap

- Re-run the ladder and Nsight on `reg_prefetch`, especially on B200, to find what limits it now.
- INT8 tensor-core MMA instead of scalar CUDA-core accumulation, aimed at B200.
- A direct bandwidth check on B200 (a plain read kernel and `dram__bytes_read` on SDPA) to settle the 6.7 vs 5.95 TB/s question.

### Broader coverage

- FP8 KV head-to-head comparison.
- Other models and shapes: `G` in {4, 8}, `D = 64`, and quality checks on more models and longer contexts, including needle-in-a-haystack.
- Lower-bit KV (INT4 and below, in the spirit of KIVI, QuaRot and TurboQuant) using the same prefetch structure, to see how unpacking cost scales.

---

## 14. Reproducibility

- Turing kernels, SASS and crossover: `python bench/sweeps/full_sweep_eval2.py`, `python bench/eval/verify_for_crossover.py` -> `results/csv/eval2_{ablation_matrix,full_2d_grid}.csv`
- Turing write+read bandwidth check (Hadamard, 437.7 GB/s): `python bench/benchmarks/bench_nohad_write_and_read.py` -> `results/csv/quantize_on_write.csv`
- Turing no-Hadamard `dp4a` timing (1,159.7 us, 464 GB/s): `python bench/benchmarks/bench_dp4a_nohad.py`
- Quality (Wikitext-2): `python bench/eval/eval_wikitext2_full_ppl.py`, `python bench/eval/check_wikitext2_se.py` -> `results/csv/wikitext2_full_ppl.csv`
- Bit-exactness: `modal run bench/eval/check_bit_exactness.py --gpu B200`
- Phase 2 cross-arch suite and `ncu`: `modal run bench/modal_final_phase2.py --gpu {A100,H100,B200}` -> `results/cross_arch/{a100_sm80,h100_sm90,b200_sm100}/final_phase2_*.{csv,_ncu.txt}`
- Plots: `python bench/analysis/plots/plot_final_cross_arch.py` -> `results/plots/final_*.png`

### References

- Dao, T., Haziza, D., Massa, F., Sizov, G. "Flash-Decoding for Long-Context Inference." Stanford CRFM blog, 2023.
- Hong, K. et al. "FlashDecoding++: Faster Large Language Model Inference with Asynchronization, Flat GEMM Optimization, and Heuristics." MLSys 2024.
- Ye, Z. et al. "FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving." MLSys 2025, arXiv:2501.01005.
- Zhang, J. et al. "SageAttention: Accurate 8-Bit Attention for Plug-and-Play Inference Acceleration." ICLR 2025, arXiv:2410.02367.
- Zhang, J. et al. "SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization." ICML 2025.
- Liu, Z. et al. "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache." ICML 2024.
- Ashkboos, S. et al. "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs." NeurIPS 2024.
- Zandieh, A., Daliri, M., Hadian, M., Mirrokni, V. "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate." arXiv:2504.19874, ICLR 2026.