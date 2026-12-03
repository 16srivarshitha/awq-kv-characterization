# Setup & Reproduction

Covers **(1) Stage 1** (`vLLM 0.31.0` FP16 vs. AWQ W4A16 on RTX 2080 Ti), **(2) Stage 2** (local Triton/CUDA kernels & Wikitext-2 perplexity), and **(3) Phase 2** (cross-architecture cold-L2 & `ncu` runs on Modal).

Tested on RTX 2080 Ti (`sm_75`, Python 3.12, `vLLM 0.31.0`, `torch 2.13.0+cu129`, NVIDIA driver 570 / CUDA 12.8) and Modal cloud containers (`nvidia/cuda:12.8.1-devel-ubuntu22.04`, driver 620.70.06, CUDA 13.2 runtime). Exact local package pins are in `requirements/`.


---

## 0. Prerequisites
- A Hugging Face account with access to `meta-llama/Llama-3.2-3B-Instruct` (gated; request on the model page) and a read token (`hf auth login`).
- [uv](https://docs.astral.sh/uv/) installed (`pip install uv`).
- This repo cloned to `~/awq-kv-characterization`.
- For Stage 2 CUDA JIT & SASS tools locally: CUDA Toolkit (`nvcc`, `ptxas`, `cuobjdump`, `CUDA_HOME=/usr/local/cuda`) and `ninja`.

---

## 1. Stage 1: vLLM Environment (RTX 2080 Ti Cluster)

```bash
uv venv ~/vllm312 --python 3.12 --seed --managed-python
source ~/vllm312/bin/activate
export VLLM_VERSION=0.31.0 CUDA_VERSION=129
uv pip install "https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu${CUDA_VERSION}-cp38-abi3-manylinux_2_28_x86_64.whl" \
    --index-strategy unsafe-best-match --extra-index-url "https://download.pytorch.org/whl/cu${CUDA_VERSION}"
uv pip install --reinstall --no-deps torchcodec --index-url "https://download.pytorch.org/whl/cu${CUDA_VERSION}"
hf auth login
```

Verify on a GPU node:
```bash
python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Quantization Environment (`llm-compressor`, kept separate from vLLM)

```bash
uv venv ~/llmc --python 3.12 --seed --managed-python
source ~/llmc/bin/activate
uv pip install llmcompressor zstandard --torch-backend=cu129
```

Quantize `Llama-3.2-3B-Instruct` (`AWQ W4A16_ASYM`, group size 128, `lm_head` in FP16, 128 × 512 calibration samples from `mit-han-lab/pile-val-backup` → `~/models/llama32-3b-w4a16-g128`, ~2.2 GB):
```bash
source ~/llmc/bin/activate && cd ~/awq-kv-characterization
python bench/core/quantize_w4a16.py 2>&1 | tee ~/quantize.log   # ends with QUANT_OK
```

## 3. Running Stage 1 Benchmarks & Analysis

*(Note: Stage 1 harnesses in `baseline/reference_impl/` and `bench/core/` import `common` and `bench_decode` directly, so set `PYTHONPATH` as shown below.)*

```bash
source ~/vllm312/bin/activate && cd ~/awq-kv-characterization
export PYTHONPATH=".:baseline/reference_impl:bench/core"

python baseline/reference_impl/bench_vllm.py \
    --model ~/models/llama32-3b-w4a16-g128 \
    --plan_model meta-llama/Llama-3.2-3B-Instruct \
    --model_tag gqa3b_w4a16 --batch 1 16 --ctx 128 2048 --repeats 1 \
    --outdir results_vllm_test
```

The startup log should say `Using MarlinLinearKernel for CompressedTensorsWNA16`. For the full FP16 + W4A16 grid in one session, run `scripts/grid_vllm.sh`.

Stage 1 analysis and Nsight Systems:
```bash
cd ~/awq-kv-characterization/bench/artifacts
python ../analysis/analyze_roofline.py results_vllm --out plots   # numpy + matplotlib only
python ../analysis/arithmetic_intensity.py --out plots
```
Nsight Systems requires `--cuda-graph-trace=node` (otherwise CUDA graphs hide kernels); see `bench/profiling/nsys_cell.py`. On shared cluster nodes, Nsight Compute (`ncu`) may be blocked by counter permissions (`ERR_NVGPUCTRPERM`).

---

## 4. Stage 2: Local Triton/CUDA Kernels & Wikitext-2 Perplexity

From the repo root (with PyTorch + Triton + `datasets` + `transformers` + `ninja` + `matplotlib` installed):
```bash
cd ~/awq-kv-characterization
export CUDA_HOME=/usr/local/cuda

# Turing ablation matrix + 42-cell 2D sweep -> results/csv/
python bench/sweeps/full_sweep_eval2.py

# SASS BAR.SYNC inspection & GQA group-size crossover
python bench/eval/verify_for_crossover.py

# Quantize-on-write + no-Hadamard benchmark -> results/csv/quantize_on_write.csv
python bench/benchmarks/bench_nohad_write_and_read.py

# Wikitext-2 perplexity (64 windows, ctx=2048) -> results/csv/wikitext2_full_ppl.csv
python bench/eval/eval_wikitext2_full_ppl.py
python bench/eval/check_wikitext2_se.py
```

---

## 5. Phase 2: Cross-Architecture Runs on Modal (A100, H100, B200, L4)

No local GPU or local CUDA/vLLM build is needed for Modal runs—Modal builds and caches the cloud container (`nvidia/cuda:12.8.1-devel-ubuntu22.04` + PyTorch, Triton, `ninja`, `flashinfer-python`, and `cuda-nsight-compute-12-8`) remotely.

```bash
pip install modal
modal setup   # one-time auth

cd ~/awq-kv-characterization
modal run bench/modal_final_phase2.py --gpu A100
modal run bench/modal_final_phase2.py --gpu H100
modal run bench/modal_final_phase2.py --gpu B200

# Regenerate Phase 2 summary plots -> results/plots/final_*.png
python bench/analysis/plots/plot_final_cross_arch.py
```

---

## 6. Failures We Hit

| Symptom | Fix |
|---|---|
| `torch ...+cpu` after install | Installer found no GPU. Use an explicit CUDA backend (`cu129`), not `auto`. |
| `libcudart.so.13` / `libnvrtc.so.13` not found | PyPI builds target CUDA 13, while driver 570 supports CUDA 12.8. Use the `+cu129` vLLM wheel and `torchcodec` reinstall above. |
| `uv`: `flashinfer-python ... packaging>=24.2` unsatisfiable | Add `--index-strategy unsafe-best-match`. |
| `Compression type zstd not supported` | `uv pip install zstandard` in `~/llmc`. |
| Odd `ValueError` importing `transformers` | Don't name a script after an installed package (`kernels.py` shadowed HF's `kernels`; renamed to `bench/core/kernel_names.py`). |
| 401 gated repo | Run `hf auth login` and accept the Llama license on Hugging Face. |
| First measurement spikes | Triton JIT of `kernel_unified_attention`; warm up and discard (handled in harness). |
| `ncu` fails in Modal containers (`error code 9: Failed to lock GPU clock frequencies`) | Pass `--clock-control none` to `ncu` (and document unlocked clocks). |
| `B=1` timings artificially fast on `H100` / `B200` / `RTX PRO 5000` | Large L2 caches (`50–126.5 MB`) fit the `16–32 MB` `B=1` KV cache. Cycle `n_bufs` distinct buffers totaling `> 2.2 × L2_MB` inside the CUDA graph. |

---

## 7. Benchmark Settings Kept Fixed
* **Stage 1 vLLM:** `dtype=half`, prefix caching off for grid benchmarks (on only in `bench/profiling/nsys_cell.py` to isolate decode), chunked prefill at vLLM default (on), CUDA graphs on, FP16 KV cache, `0.85` GPU memory utilization.
* **Phase 2 Modal:** CUDA graph replay, median `[p10, p90]` over `60` iterations (`20` eager + `15` graph warmup), cold-L2 buffer cycling at `B=1`, best-of-sweep `splits` per kernel.