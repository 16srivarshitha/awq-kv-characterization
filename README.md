# Unpadded SIMT and INT8/INT4 Decode Attention Across GPU Architectures

Full report: [docs/final_report.md](docs/final_report.md)  
Setup: [SETUP.md](SETUP.md)

In grouped-query attention (GQA) decode, Llama-3.2-3B has `G=3` query heads per KV head, `D=128`, and 28 layers. Standard tensor-core kernels pad those 3 rows into 16-row tiles (`tl.dot`), wasting 81.2% of tile rows. This repository studies when unpadded SIMT kernels (`__dp4a` on CUDA cores) beat tensor-core FP16 across GPU generations (`sm_75` to `sm_100`), when they hit hardware limits, how tensor-core INT8, FP8, and INT4 compare, and how the paged kernel performs end-to-end inside `vLLM 0.31.0`.

## Summary of findings

1. **Batched serving (`B=32`, `S=8192`):**
   - On **A100** and **H100**, register-prefetched INT8 SIMT beats FP16 baselines by **1.53x** (A100 PCIe) and **1.62x** (H100), reaching 82–84% of the INT8 load floor.
   - On **B200**, INT8 SIMT loses to cuDNN FP16 SDPA (`199.2 us` vs `160.5 us`). `ncu` profiling isolated the cause: SIMT executes 125.0M instructions (0.231 inst/byte, 64.7M scalar FP32 ops) versus SDPA's 24.5M instructions (0.0228 inst/byte).
   - Switching to Tensor Cores for INT8 (Triton `tl.dot`, INT8 QK + FP16/INT8 PV) resolves the B200 gap: it reaches **137.25–141.50 us**, beating cuDNN FP16 SDPA (1.13x–1.17x) and reaching 194.08 us on H100 (95.4% of the INT8 load floor, 87.1% DRAM SOL).
2. **Single-token decode (`B=1`, cold-L2):**
   - Fusing Stage 2 into Stage 1 via atomic last-warp reduction drops `B=1` latency to **35.61 us on A100** (beating FlashInfer's 39.94 us and SDPA's 36.25 us) and **24.34 us on H100**. Optimal split count moves from `sp=64` to `sp=128`.
   - Fused Stage 2 wins for `B <= 4` on B200 and `B <= 8` on H100 before crossing over to unfused.
   - Triton INT8 `tl.dot` reaches **16.28 us** on B200 and **16.94 us** on H100, proving that high instruction count is a major component of the `B=1` latency gap on fast HBM GPUs.
3. **Like-for-like paged KV (`page_size=16`, shuffled block table):**
   - Testing against FlashInfer with identical paged layout and variable sequence lengths (`2048..8192`): paged `dp4a` is **1.24x–1.42x faster** than FlashInfer FP16 on H100 and A100.
   - Paged Triton INT8 reaches **167.3 us** on H100 and **130.8 us** on B200, beating both FlashInfer FP16 and FlashInfer FP8 TC.
   - At `B=32, S=8192` on H100 with `page_size=16`, `dp4a_paged` takes **228.06 us** (`+1.88 us` / `0.8%` over contiguous `226.18 us`, plus `5.65 us` for `quantize_and_write_paged_kv`), beating `FlashInfer FP16` (`362.38 us`, **1.59x**), stock `vLLM unified_attention FP16` (`447.89 us`, **1.96x**), and stock `vLLM unified_attention INT8_PER_TOKEN_HEAD` (`482.25 us`, **2.11x**).
4. **End-to-end `vLLM 0.31.0` integration (`Llama-3.2-3B-Instruct`, H100):**
   - Implemented `DP4APagedAttentionBackend` (`src/vllm_dp4a_backend.py`) using a unified per-block INT8 layout (`[K_i8 | V_i8 | sv_f32]`, `33,280 B/block`, 16-byte aligned for `uint4`), quantize-on-write via `do_kv_cache_update`, `dp4a_paged` for `max_query_len == 1`, and `(Q * s_k)` + `unified_attention(INT8_PER_TOKEN_HEAD)` for prefill and mixed batches.
   - At `B=32, S=8192` (CUDA graphs on, prefix caching off), stock `FLASH_ATTN` spends fraction `f=0.762` of each decode step in attention (Amdahl prediction `1.394x`), and `DP4A_PAGED_ATTN` achieves **1.399x** end-to-end decode speedup (`12.96 -> 9.27 ms/tok`, **2,468 -> 3,452 tok/s**). It achieves **1.679x** over `TRITON_ATTN` FP16 (`15.56 ms/tok`) and **3.272x** over stock `TRITON_ATTN int8_per_token_head` (`30.33 ms/tok`).
   - **Trade-offs observed:** At `B=1, S=8192`, `DP4A_PAGED_ATTN` (`4.03 ms/tok`) beats both `TRITON_ATTN` baselines (`4.16 / 5.03 ms`) but trails `FLASH_ATTN` (`3.44 ms/tok`). On an under-saturated chunked-prefill Poisson serving workload (`3 req/s`, prompts `512–6144`, concurrency `B ~ 3`), all backends saturate at the ~615 tok/s arrival rate, and `DP4A_PAGED_ATTN` beats stock `TRITON_ATTN int8_per_token_head` (`TPOT p50: 5.77 vs 8.29 ms`) while trailing `FLASH_ATTN` (`3.99 ms`) due to low `B` and slower INT8 prefill (`8.78 s` vs `3.27 s` at `B=32, S=8192`).
   - Through the live vLLM backend with calibrated `s_k`, Wikitext-2 perplexity (`64 x 2048` and `4 x 256` prefix-cached decode) matches FP16 (`10.8407` vs `10.8735` FP16; decode `15.1787` vs `15.1855`).
5. **FP8 KV comparison:**
   - FlashInfer FP8 TC reaches 196.58 us on H100 and 153.70 us on B200. Triton INT8 `tl.dot` matches or slightly beats it (194.08 us and 137.25 us).
   - FP8 sits within 1–12% of INT8 across all chips, showing that memory traffic reduction (1 B/element) is the primary driver rather than the number format itself.
6. **INT4 KV limits:**
   - Halving DRAM traffic from INT8 (541 MB -> 273 MB) exposes the SIMT compute ceiling: `long_scoreboard` stalls drop from 49% to 16% on H100 while math pipe stalls jump 4x (3% to 12%), yielding only 1.11x–1.12x speedup on H100/B200.
   - On Wikitext-2, unrotated static K degrades at 4 bits (+0.48 to +2.07 PPL). Group-32 asymmetric K (+0.1254 PPL) or per-token K with randomized Hadamard (+0.2307 PPL) recovers quality, but adds scale overhead to an already compute-bound SIMT pipeline.

## Benchmark summary (`S=8192`, cold-L2)

### Batched serving (`B=32`)

| GPU | Best FP16 baseline | INT8 SIMT (`dp4a`) | Triton INT8 `tl.dot` | FlashInfer FP8 TC | INT8 load floor |
|---|---|---|---|---|---|
| A100-SXM4-40GB | FlashInfer SIMT: 798.7 us | 503.8 us (1.59x) | **425.9 us** (1.88x) | n/a | 354.3 us |
| H100 80GB HBM3 | FlashInfer TC: 366.2 us | 225.4 us (1.62x) | **194.1 us** (1.89x) | 196.6 us | 185.1 us |
| NVIDIA B200 | SDPA: 160.5 us | 173.6 us (`half2`) | **137.3 us** (1.17x) | 153.7 us | 91.0 us |
| NVIDIA L4 | FP16 SIMT: 4,239.6 us | **2,076.1 us** (2.04x) | 2,296.8 us (FP8) | 2,347.0 us | at bus |

### Single request (`B=1`, cold-L2)

| GPU | Best FP16 baseline | Unfused `dp4a` | Fused `dp4a` (Stage 1+2) | Triton INT8 `tl.dot` |
|---|---|---|---|---|
| A100-SXM4-40GB | SDPA: 36.25 us | 46.88 us | 35.61 us (1.02x vs SDPA) | **29.92 us** |
| H100 80GB HBM3 | SDPA: 19.39 us | 29.22 us | 24.34 us (1.20x vs unfused) | **16.94 us** |
| NVIDIA B200 | SDPA: 12.16 us | 35.83 us | 28.81 us (1.24x vs unfused) | **16.28 us** |

### End-to-end `vLLM 0.31.0` (`Llama-3.2-3B-Instruct`, FP16 weights, H100 80GB HBM3)

| Backend (`kv_cache_dtype`) | `B=32` `f` (attn+write) | `B=32` TPOT `[p10, p90]` | `B=32` tok/s (Speedup) | `B=1` TPOT (`tok/s`) | Serve `3 req/s` TTFT / TPOT p50 | Wikitext-2 PPL (`64x2048` / `dec`) |
|---|---|---|---|---|---|---|
| `FLASH_ATTN` (`auto`, FP16) | `0.762` | `12.96 ms` `[12.64, 13.06]` | `2,468` (1.40x gap) | **`3.44 ms`** (`290.4`) | **`34.0 / 3.99 ms`** | `10.8735` / `15.1855` |
| `TRITON_ATTN` (`auto`, FP16) | `0.811` | `15.56 ms` `[15.53, 15.62]` | `2,057` (1.68x gap) | `4.16 ms` (`240.6`) | `55.7 / 4.86 ms` | `10.8736` / n/a |
| `TRITON_ATTN` (`int8_per_token_head`) | `0.898` | `30.33 ms` `[30.25, 30.36]` | `1,055` (3.27x gap) | `5.03 ms` (`198.8`) | `134.0 / 8.29 ms` | `10.8749` / n/a |
| **`DP4A_PAGED_ATTN`** (`int8_per_token_head` + `s_k`) | `0.679` | **`9.27 ms`** `[9.14, 9.44]` | **`3,452`** (baseline) | `4.03 ms` (`247.9`) | `75.1 / 5.77 ms` | **`10.8407`** / **`15.1787`** |

### Quality validation (Wikitext-2, `Llama-3.2-3B-Instruct`, 64 windows)

| Format | Quantization scheme | PPL | Delta vs FP16 |
|---|---|---|---|
| FP16 | Baseline | 10.8737 | +0.0000 |
| INT8 | Static per-channel K, per-token V (no Hadamard) | 10.8744 | +0.0007 +/- 0.0019 |
| INT8 | `dp4a` Q8 + static K + per-token V (Hadamard) | 10.8832 | +0.0094 +/- 0.0023 |
| INT8 | FP16 accumulator simulation (`half2` diet) | 10.8772 | +0.0035 +/- 0.0021 |
| FP8 | `e4m3fn` static per-channel K, per-token V | 10.8688 | -0.0049 +/- 0.0046 |
| FP8 | `e4m3fn` Q + static K + per-token V (tensor core) | 10.9017 | +0.0280 +/- 0.0056 |
| INT4 | Group-32 asymmetric K, per-token V (no Hadamard) | 10.9991 | +0.1254 +/- 0.0179 |
| INT4 | Per-token asymmetric K and V (Hadamard) | 11.1043 | +0.2307 +/- 0.0183 |
| INT4 | Static per-channel K, per-token V (no Hadamard) | 11.3521 | +0.4784 +/- 0.0255 |

## Repository structure

- `src/`:
  - `vllm_dp4a_backend.py`: `vLLM 0.31.0` `DP4APagedAttentionBackend` / `DP4APagedAttentionImpl` (quantize-on-write, `dp4a_paged` decode, `unified_attention` INT8 prefill fallback, calibrated `s_k` loader).
- `src/cuda/`: Hand-written CUDA kernels:
  - `dp4a_pipelined.cu`: 1-warp SIMT `dp4a_reg_prefetch_stage1_kernel` and fused `dp4a_reg_prefetch_fused_kernel`.
  - `dp4a_paged.cu` & `dp4a_paged_bind.cpp`: Paged decode (`page_size=16`, hoisted block prefetch, `__launch_bounds__(32, 16)`, FP16/BF16 support) and `quantize_and_write_paged_kv_kernel`, with PyTorch C++ bindings.
  - `dp4a_opt2.cu`: Instruction-reduced SIMT kernels (`half2` accumulators, `exp2f`, warp-uniform rescale skip).
  - `int4_dp4a_kernels.cu` & `int4_ladder_kernels.cu`: INT4 `uint2` kernels and 5-rung diagnostic ladder.
- `bench/benchmarks/`: Standalone Modal benchmark runners:
  - `modal_paged_like_for_like.py`: Paged decode comparison against FlashInfer.
  - `modal_paged_microbench.py`: Ragged parity (`rel_l2`), CUDA graph safety, and paged (`page_size=16`) decode vs FlashInfer and vLLM `unified_attention` (`NONE` / `INT8_PER_TOKEN_HEAD`).
  - `modal_vllm_e2e_study.py`: `vLLM 0.31.0` `s_k` calibration, decode `f` profiling, `B=1`/`B=32` fixed-batch latency, Poisson chunked-prefill serving, and Wikitext-2 PPL through the live backend.
  - `modal_b200_int8_tc_tune.py`: Triton INT8 `tl.dot` probe and split sweep.
  - `modal_fp8_baseline.py`: FlashInfer FP8 and Triton FP8 baselines.
  - `modal_fused_b1.py` & `modal_b1_triton_and_batch_crossover.py`: Fused Stage 2 and batch crossovers.
  - `modal_int4_phase3.py`: INT4 vs INT8 ladder, split sweep, and `ncu` profiling.
- `bench/eval/`: Wikitext-2 perplexity evaluation scripts (`modal_wikitext2_int4.py`, `modal_wikitext2_fp8.py`, `modal_real_kv_half2_check.py`).
- `results/`: Archived CSVs and NCU logs organized under `results/cross_arch/{a100_sm80,h100_sm90,b200_sm100,l4_sm89}/`.

## Reproducing the main results

```bash
# 1. like-for-like paged kv comparison vs flashinfer
modal run bench/benchmarks/modal_paged_like_for_like.py --gpu H100
modal run bench/benchmarks/modal_paged_like_for_like.py --gpu B200

# 2. vllm 0.31.0 paged microbenchmark & end-to-end study (requires HF access for Llama-3.2-3B-Instruct)
modal run bench/benchmarks/modal_paged_microbench.py --gpu H100
modal run bench/benchmarks/modal_vllm_e2e_study.py --step calibrate --gpu H100
modal run bench/benchmarks/modal_vllm_e2e_study.py --step all --gpu H100

# 3. triton int8 tl.dot sweep on b200
modal run bench/benchmarks/modal_b200_int8_tc_tune.py --gpu B200

# 4. fused stage 2 b=1 and batch crossover
modal run bench/benchmarks/modal_b1_triton_and_batch_crossover.py --gpu B200

# 5. int4 phase 3 ladder and ncu profile
modal run bench/sweeps/modal/modal_int4_phase3.py --gpu H100

# 6. fp8 baseline comparison
modal run bench/benchmarks/modal_fp8_baseline.py --gpu H100

# 7. wikitext-2 perplexity runs
HF_TOKEN=hf_... modal run bench/eval/modal_wikitext2_int4.py
HF_TOKEN=hf_... modal run bench/eval/modal_wikitext2_fp8.py
```
