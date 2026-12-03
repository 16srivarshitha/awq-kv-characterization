# Unpadded SIMT and INT8 (`__dp4a`) Decode Attention for GQA Across GPU Architectures

Full report: [docs/final_report.md](docs/final_report.md)  
Stage 1 (vLLM/AWQ roofline): [docs/results_full.md](docs/results_full.md)  
Stage 2 (Turing SASS and compiler logs): [docs/stage2_findings.md](docs/stage2_findings.md)  
Setup: [SETUP.md](SETUP.md)

In grouped-query attention (GQA) decode, Llama-3.2-3B has `G=3` query heads per KV head, `D=128` and 28 layers. Tensor-core kernels such as Triton's `tl.dot` pad those 3 rows into a 16-row tile, so 81.2% of the tile rows are padding. This project builds unpadded 1-warp SIMT kernels (FP16 and INT8 with `__dp4a`) and measures when, and why, they beat tensor-core FP16 across six NVIDIA GPU models (`sm_75` to `sm_120`).

The starting point was Stage 1: on an RTX 2080 Ti, AWQ W4A16 gave only 1.39x decode speedup at context 8192 (the roofline predicted 2.30x), because attention took 12.08 ms of a 16.50 ms token and ran at 11-13% of the memory bus.

## Short answer

In batched serving (`B=32`, `S=8192`), my register-prefetched INT8 `__dp4a` kernel is 1.53x faster than the best FP16 baseline on A100 (80GB PCIe) and 1.62x faster on H100, reaching 82-84% of the INT8 load-only floor. It loses on B200 (0.80x) and at `B=1` with a cold L2 cache on all three HBM GPUs. On the RTX 2080 Ti it is 7.97x faster than padded `tl.dot`, but that is the rescue of a slow baseline: against my own FP16 SIMT kernel the INT8 gain is 1.07x.

![Phase 2 B=32 Headline](results/plots/final_b32_cross_arch.png)
![Diagnosis Ladder and NCU](results/plots/final_diagnosis_ladder_ncu.png)

## Results (`S=8192`, cold-L2)

| GPU | Arch | Scenario | INT8 kernel (best) | Best FP16 baseline | INT8 vs best FP16 | Fraction of floor |
|---|---|---|---|---|---|---|
| RTX 2080 Ti | `sm_75` | `B=1` | 62.56 us (Triton Pack32) | FP16 SIMT 66.78 us (padded `tl.dot`: 498.60 us) | 1.07x (7.97x vs padded) | 63.9% of load-only |
| L4 | `sm_89` | `B=32` | 2,076.1 us (`orig`) | FP16 SIMT 4,239.6 us | 2.04x | at the bus |
| RTX PRO 5000 | `sm_120` | `B=32` | 457.3 us (`orig`) | FP16 SIMT 877.8 us | 1.92x | about 98% of bus |
| A100 80GB PCIe | `sm_80` | `B=32` | 423.94 us (`sp=32`) | Padded TC 648.19 us (FlashInfer SIMT 685.1 us) | 1.53x (1.62x vs FlashInfer) | 83.6% of load-only |
| H100 80GB HBM3 | `sm_90` | `B=32` | 226.18 us (`sp=8`) | FlashInfer TC 366.24 us (SDPA 418.2 us) | 1.62x | 81.8% of load-only |
| NVIDIA B200 | `sm_100` | `B=32` | 200.10 us (`sp=8`) | SDPA 160.96 us (FlashInfer TC 169.4 us) | 0.80x (1.24x slower) | 45.5% of load-only |
| A100 / H100 / B200 | `sm_80/90/100` | `B=1` | 40.05 / 29.35 / 35.07 us | FlashInfer or SDPA: 33.18 / 19.51 / 12.21 us | 0.83x / 0.66x / 0.35x | n/a |

Notes:

- The L4 and RTX PRO 5000 rows use the original kernel (not re-run with prefetch). Their floor is the measured DRAM bus, not the load-only kernel. FlashInfer was not benchmarked on those two GPUs, and does not support `sm_75`.
- FlashInfer at `B=32` reads a paged cache (`page_size=16`) while my kernel reads a contiguous one, so that comparison is not strictly like for like.
- All times are medians of CUDA-graph replays. GPU clocks were not locked.

## What I found

- Latency diagnosis. A 5-rung cost ladder and Nsight Compute showed the original CUDA kernel was waiting on global memory (`long_scoreboard` 69-71%), which capped both H100 and B200 at about 1.5 TB/s. INT8 unpacking was not the main cost.
- The fix. Loading tile `i+1` into registers before computing tile `i` improved latency 1.34x-1.53x over the original kernel on A100, H100 and B200. It beat my `cp.async` version.
- Quality. No-Hadamard INT8 (static per-channel K, per-token V) is +0.0007 perplexity on Wikitext-2 (131k tokens, Llama-3.2-3B), indistinguishable from FP16.
- Where it loses. At `B=1`, Stage 2 plus the launch gap takes 27-36% of the time. On B200 at `B=32` the kernel is at 58% issue-active and the cause is not isolated yet.
- Corrections to my own earlier conclusions are in [Section 10 of the report](docs/final_report.md#10-what-i-got-wrong-along-the-way).

## Limitations and status

| Item | State |
|---|---|
| Stage 1: calibration, vLLM FP16 vs W4A16 grid, Nsight Systems, roofline | Done |
| Stage 2: Turing compiler and spill analysis, unpadded SIMT and INT8 Triton kernels, 2D sweep | Done |
| Cross-arch suite: A100, H100, B200 cold-L2 sweep, ladder, Nsight Compute, register prefetch | Done |
| Quality check: Wikitext-2 perplexity (one model, context 2048) | Done |
| Paged KV-cache adapter for vLLM's block layout | Not started |
| End-to-end vLLM integration and serving study (chunked prefill, mixed batches) | Not started |
| FP8 KV baseline, fused Stage 2, INT8 tensor-core MMA, ladder re-run on `reg_prefetch` | Not started |

The end-to-end Turing numbers in the report are projections from kernel microbenchmarks, not measurements inside vLLM. Nsight Compute was blocked on the Turing cluster, so Turing register and spill data come from `ptxas -v`; the `ncu` results come from Modal runs on A100, H100 and B200.

## Repository layout

| Path | Contents |
|---|---|
| `src/`, `src/cuda/` | 1-warp SIMT FP16 (`simt_attn.py`), packed-INT32 INT8 (`scale_free_int8_attn.py`), CUDA `__dp4a` and `uint4` kernels (`dp4a_kernels.cu`, `dp4a_pipelined.cu`, `ladder_kernels.cu`), load-only and outlier probes (`kv_loadonly.py`, `real_kv_quant.py`) |
| `baseline/reference_impl/` | HF-eager (`bench_decode.py`), vLLM (`bench_vllm.py`) and padded `tl.dot` baseline (`kv_attn_padded.py`) |
| `bench/` | Calibration and quantization (`core/`), `nsys` and `ptxas` diagnostics (`profiling/`), microbenchmarks (`benchmarks/`), sweeps (`sweeps/`, `modal_final_phase2.py`), quality and parity checks (`eval/`), plotting (`analysis/plots/`) |
| `bench/artifacts/` | Archived Stage 1 `nsys` CSVs, 2080 Ti calibration JSONs, vLLM logs, Stage 1 plots |
| `results/` | Turing CSVs (`csv/`), all plots (`plots/`), per-GPU cross-arch CSVs and `ncu` logs (`cross_arch/`) |
| `docs/` | Final report, Stage 1 report, Stage 2 Turing findings |

## Reproducing the results

```bash
# Turing sweeps, SASS and crossover, Wikitext-2 perplexity
python bench/sweeps/full_sweep_eval2.py
python bench/eval/verify_for_crossover.py
python bench/eval/eval_wikitext2_full_ppl.py

# Bit-exactness of reg_prefetch vs orig
modal run bench/eval/check_bit_exactness.py --gpu B200

# Cross-architecture cold-L2 suite and Nsight Compute (Modal)
modal run bench/modal_final_phase2.py --gpu A100
modal run bench/modal_final_phase2.py --gpu H100
modal run bench/modal_final_phase2.py --gpu B200

# Regenerate the summary plots
python bench/analysis/plots/plot_final_cross_arch.py
```

Setup details are in [SETUP.md](SETUP.md).