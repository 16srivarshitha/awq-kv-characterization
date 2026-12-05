import os
import modal

app = modal.App("vllm-031-dp4a-e2e-study")
vol = modal.Volume.from_name("dp4a-vllm-vol", create_if_missing=True)

def _hf_secrets():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        p = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(p):
            with open(p) as f:
                tok = f.read().strip()
    return [modal.Secret.from_dict({"HF_TOKEN": tok, "HUGGING_FACE_HUB_TOKEN": tok})] if tok else []

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("uv", "ninja", "datasets", "transformers")
    .run_commands(
        "uv pip install --system "
        "\"https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl\" "
        "--index-strategy unsafe-best-match "
        "--extra-index-url https://download.pytorch.org/whl/cu129",
        "uv pip install --system --reinstall --no-deps torchcodec "
        "--index-url https://download.pytorch.org/whl/cu129",
    )
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)

MODEL = "meta-llama/Llama-3.2-3B-Instruct"
SK_PATH = "/vol/llama32_3b_sk.pt"


@app.function(image=image, volumes={"/vol": vol}, secrets=_hf_secrets(), timeout=1800)
def run_calibrate():
    """Calibrate per-layer static post-RoPE per-channel K scales s_k [28, 8, 128] on Wikitext-2 train."""
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to(device)
    model.eval()

    n_layers = model.config.num_hidden_layers
    n_kv = model.config.num_key_value_heads
    hs = model.config.head_dim
    max_k = torch.zeros((n_layers, n_kv, hs), dtype=torch.float32, device=device)

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join([x for x in ds["text"] if len(x) > 0][:500])
    ids = tok(text, return_tensors="pt").input_ids[0]

    with torch.no_grad():
        for i in range(0, min(len(ids) - 512, 32 * 512), 512):
            batch = ids[i:i + 512].unsqueeze(0).to(device)
            out = model(batch, use_cache=True)
            pkv = out.past_key_values
            for li in range(n_layers):
                if hasattr(pkv, "layers"):
                    k_post = pkv.layers[li].keys
                elif hasattr(pkv, "key_cache"):
                    k_post = pkv.key_cache[li]
                else:
                    k_post = pkv[li][0]
                k_abs = k_post.squeeze(0).abs().float().amax(dim=1)  # [n_kv, hs]
                max_k[li] = torch.maximum(max_k[li], k_abs)

    s_k = (max_k / 127.0).clamp(min=1e-6).cpu()
    torch.save(s_k, SK_PATH)
    vol.commit()
    print(f"Saved calibrated post-RoPE s_k {tuple(s_k.shape)} to {SK_PATH} (min={s_k.min():.5f}, max={s_k.max():.5f})")


WORKER_SCRIPT = r"""
import asyncio, json, math, os, statistics, sys, time
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
sys.path.insert(0, "/root/repo")

mode = sys.argv[1]
backend = sys.argv[2]      # FLASH_ATTN | TRITON_ATTN | DP4A_PAGED_ATTN
kv_dtype = sys.argv[3]     # auto | int8_per_token_head

if backend == "DP4A_PAGED_ATTN":
    import src.vllm_dp4a_backend  # overrides TRITON_ATTN
    attn_backend_arg = "TRITON_ATTN"
else:
    attn_backend_arg = backend

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, AsyncLLMEngine, AsyncEngineArgs

MODEL = "meta-llama/Llama-3.2-3B-Instruct"

def make_llm(max_model_len=8704, enable_prefix_caching=False, max_num_seqs=64):
    return LLM(
        model=MODEL,
        dtype="half",
        kv_cache_dtype=kv_dtype,
        attention_config={"backend": attn_backend_arg},
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=enable_prefix_caching,
        enable_chunked_prefill=True,
        gpu_memory_utilization=0.90,
        enforce_eager=False,
    )

def make_fixed_prompts(B, S):
    # Deterministic non-EOS token IDs (vocab tokens 100..1100) so sequences never hit EOS
    return [{"prompt_token_ids": [100 + ((b * 37 + i) % 1000) for i in range(S)]} for b in range(B)]

if mode == "profile":
    B, S = 32, 8192
    llm = make_llm(max_model_len=8704, enable_prefix_caching=False, max_num_seqs=64)
    prompts = make_fixed_prompts(B, S)
    # Warmup CUDA graphs
    llm.generate(prompts, SamplingParams(max_tokens=4, ignore_eos=True, temperature=0.0), use_tqdm=False)

    def run_profiled(max_toks):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            t0 = time.perf_counter()
            llm.generate(prompts, SamplingParams(max_tokens=max_toks, ignore_eos=True, temperature=0.0), use_tqdm=False)
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
        cats = {"attn": 0.0, "kv_write": 0.0, "gemm": 0.0, "other": 0.0}
        for ev in prof.key_averages():
            dt_ms = getattr(ev, "device_time_total", 0.0) / 1000.0
            if dt_ms <= 0:
                continue
            n = ev.key.lower()
            if any(k in n for k in ("dp4a_paged", "q_prescale_paged", "unified_attention", "reduce_segments", "flash", "fmha", "paged_attention")):
                cats["attn"] += dt_ms
            elif any(k in n for k in ("quantize_and_write", "reshape_and_cache")):
                cats["kv_write"] += dt_ms
            elif any(k in n for k in ("gemm", "cutlass", "nvjet", "cublas", "splitk")):
                cats["gemm"] += dt_ms
            else:
                cats["other"] += dt_ms
        return wall_ms, cats

    w16, c16 = run_profiled(16)
    w144, c144 = run_profiled(144)
    d_wall = w144 - w16
    d_cats = {k: c144[k] - c16[k] for k in c144}
    total_cuda = sum(d_cats.values())
    f_attn = (d_cats["attn"] + d_cats["kv_write"]) / max(total_cuda, 1e-9)
    print(f"RESULT_JSON:{json.dumps({'backend': backend, 'kv_dtype': kv_dtype, 'step_wall_ms': d_wall / 128.0, 'step_cuda_ms': total_cuda / 128.0, 'f_attn_plus_write': f_attn, 'cats_ms_per_step': {k: v / 128.0 for k, v in d_cats.items()}})}")

elif mode == "fixed":
    llm = make_llm(max_model_len=8704, enable_prefix_caching=False, max_num_seqs=64)
    results = {}
    for B in (1, 32):
        S = 8192
        prompts = make_fixed_prompts(B, S)
        # Warmup CUDA graph sizes & JIT
        llm.generate(prompts, SamplingParams(max_tokens=8, ignore_eos=True, temperature=0.0), use_tqdm=False)
        tpots_ms = []
        ttfts_ms = []
        for _ in range(5):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.generate(prompts, SamplingParams(max_tokens=16, ignore_eos=True, temperature=0.0), use_tqdm=False)
            torch.cuda.synchronize()
            t16 = (time.perf_counter() - t0) * 1000.0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            llm.generate(prompts, SamplingParams(max_tokens=144, ignore_eos=True, temperature=0.0), use_tqdm=False)
            torch.cuda.synchronize()
            t144 = (time.perf_counter() - t0) * 1000.0

            tpot = (t144 - t16) / 128.0
            tpots_ms.append(tpot)
            ttfts_ms.append(t16 - 15.0 * tpot)

        tpots_ms.sort()
        med_tpot = statistics.median(tpots_ms)
        p10, p90 = tpots_ms[0], tpots_ms[-1]
        tok_s = B * 1000.0 / med_tpot
        results[f"B{B}"] = {
            "tpot_med_ms": med_tpot, "tpot_p10_ms": p10, "tpot_p90_ms": p90,
            "decode_tok_s": tok_s, "ttft_est_ms": statistics.median(ttfts_ms),
        }
    print(f"RESULT_JSON:{json.dumps({'backend': backend, 'kv_dtype': kv_dtype, 'results': results})}")

elif mode == "serve":
    async def run_serve():
        args = AsyncEngineArgs(
            model=MODEL, dtype="half", kv_cache_dtype=kv_dtype,
            attention_config={"backend": attn_backend_arg},
            max_model_len=8704, max_num_seqs=64,
            enable_prefix_caching=False, enable_chunked_prefill=True,
            gpu_memory_utilization=0.90, enforce_eager=False,
        )
        engine = AsyncLLMEngine.from_engine_args(args)
        # Warmup
        async for _ in engine.generate({"prompt_token_ids": [100] * 512}, SamplingParams(max_tokens=4, ignore_eos=True), request_id="warm"):
            pass

        import random
        rng = random.Random(42)
        reqs = []
        for idx in range(40):
            p_len = rng.choice([512, 1024, 2048, 4096, 6144])
            o_len = rng.choice([128, 192, 256])
            prompt = {"prompt_token_ids": [100 + ((idx * 19 + j) % 1000) for j in range(p_len)]}
            reqs.append((idx, prompt, o_len, rng.expovariate(3.0)))  # ~3 req/s Poisson arrivals

        ttfts, tpots, gen_counts = [], [], []
        async def handle_req(idx, prompt, o_len):
            t_arr = time.perf_counter()
            t_first = None
            n_out = 0
            sp = SamplingParams(max_tokens=o_len, ignore_eos=True, temperature=0.0)
            async for out in engine.generate(prompt, sp, request_id=f"req-{idx}"):
                if t_first is None and out.outputs and len(out.outputs[0].token_ids) > 0:
                    t_first = time.perf_counter()
                if out.finished:
                    n_out = len(out.outputs[0].token_ids)
            t_end = time.perf_counter()
            if t_first is not None and n_out > 1:
                ttfts.append((t_first - t_arr) * 1000.0)
                tpots.append((t_end - t_first) * 1000.0 / (n_out - 1))
                gen_counts.append(n_out)

        t_start = time.perf_counter()
        tasks = []
        for idx, prompt, o_len, delay in reqs:
            await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(handle_req(idx, prompt, o_len)))
        await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t_start

        ttfts.sort(); tpots.sort()
        def pct(xs, p): return xs[min(len(xs) - 1, int(p * len(xs)))]
        res = {
            "backend": backend, "kv_dtype": kv_dtype,
            "total_gen_tok_s": sum(gen_counts) / wall_s,
            "ttft_p50_ms": pct(ttfts, 0.50), "ttft_p90_ms": pct(ttfts, 0.90), "ttft_p99_ms": pct(ttfts, 0.99),
            "tpot_p50_ms": pct(tpots, 0.50), "tpot_p90_ms": pct(tpots, 0.90), "tpot_p99_ms": pct(tpots, 0.99),
        }
        print(f"RESULT_JSON:{json.dumps(res)}")

    asyncio.run(run_serve())

elif mode == "ppl":
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0].tolist()
    windows = [ids[i:i + 2048] for i in range(0, min(len(ids) - 2048, 64 * 2048), 2048)]

    llm = make_llm(max_model_len=2560, enable_prefix_caching=False, max_num_seqs=16)
    prompts = [{"prompt_token_ids": w} for w in windows]
    outs = llm.generate(prompts, SamplingParams(prompt_logprobs=1, max_tokens=1, temperature=0.0), use_tqdm=False)

    nll_sum, n_tok = 0.0, 0
    for w, o in zip(windows, outs):
        for pos in range(1, len(w)):
            lp_dict = o.prompt_logprobs[pos]
            tid = w[pos]
            nll_sum -= lp_dict[tid].logprob
            n_tok += 1
    ppl_prefill = math.exp(nll_sum / n_tok)

    # Also verify dp4a_paged decode path token-by-token on 4 windows x 256 tokens via prefix caching
    ppl_decode = None
    if backend == "DP4A_PAGED_ATTN" or backend == "FLASH_ATTN":
        del llm
        import gc; gc.collect(); torch.cuda.empty_cache()
        llm_pc = make_llm(max_model_len=1024, enable_prefix_caching=True, max_num_seqs=8)
        nll_d, n_d = 0.0, 0
        for w in windows[:4]:
            # Seed first 256 tokens, then extend 1 token at a time (hits max_q=1 decode kernel!)
            for pos in range(256, 512):
                o = llm_pc.generate([{"prompt_token_ids": w[:pos + 1]}], SamplingParams(prompt_logprobs=1, max_tokens=1, temperature=0.0), use_tqdm=False)[0]
                nll_d -= o.prompt_logprobs[pos][w[pos]].logprob
                n_d += 1
        ppl_decode = math.exp(nll_d / n_d)

    print(f"RESULT_JSON:{json.dumps({'backend': backend, 'kv_dtype': kv_dtype, 'n_tokens': n_tok, 'ppl_64x2048': ppl_prefill, 'ppl_decode_4x256': ppl_decode})}")
"""


def _run_worker(step: str, backend: str, kv_dtype: str):
    import json, subprocess, sys
    env = os.environ.copy()
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["PYTHONPATH"] = "/root/repo"
    if backend == "DP4A_PAGED_ATTN":
        env["DP4A_SK_PATH"] = SK_PATH
        os.makedirs("/tmp/dp4a_site", exist_ok=True)
        with open("/tmp/dp4a_site/sitecustomize.py", "w") as f:
            f.write("import sys\nsys.path.insert(0, '/root/repo')\nimport src.vllm_dp4a_backend\n")
        env["PYTHONPATH"] = "/tmp/dp4a_site:/root/repo"
    proc = subprocess.run(
        [sys.executable, "-c", WORKER_SCRIPT, step, backend, kv_dtype],
        env=env, text=True, capture_output=True,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise RuntimeError(f"Worker failed: {step} {backend} {kv_dtype}")
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    print(proc.stdout)
    raise RuntimeError("No RESULT_JSON found")


@app.function(image=image, volumes={"/vol": vol}, secrets=_hf_secrets(), timeout=3600)
def run_study(step: str = "all"):
    configs = [
        ("FLASH_ATTN", "auto"),
        ("TRITON_ATTN", "auto"),
        ("TRITON_ATTN", "int8_per_token_head"),
        ("DP4A_PAGED_ATTN", "int8_per_token_head"),
    ]
    steps = ["profile", "fixed", "serve", "ppl"] if step == "all" else [step]

    for st in steps:
        print(f"\n==================== STEP: {st} ====================")
        rows = []
        for bk, kd in configs:
            print(f"--> Running {bk} (kv_cache_dtype={kd})...")
            res = _run_worker(st, bk, kd)
            rows.append(res)
            print("   ", res)

        if st == "profile":
            # Amdahl predictions using Step 1 paged s_fi=1.59, s_tri_f16=1.96, s_tri_i8=2.11
            f_fa = rows[0]["f_attn_plus_write"]
            f_tf16 = rows[1]["f_attn_plus_write"]
            f_ti8 = rows[2]["f_attn_plus_write"]
            print("\n  Amdahl predictions (1 / (1 - f + f/s)) using Step 1 paged ratios:")
            print(f"    vs FLASH_ATTN (f={f_fa:.3f}, s=1.59):     pred={1 / (1 - f_fa + f_fa / 1.59):.3f}x")
            print(f"    vs TRITON FP16 (f={f_tf16:.3f}, s=1.96):  pred={1 / (1 - f_tf16 + f_tf16 / 1.96):.3f}x")
            print(f"    vs TRITON INT8 (f={f_ti8:.3f}, s=2.11):   pred={1 / (1 - f_ti8 + f_ti8 / 2.11):.3f}x")

        if st == "fixed":
            fa_32 = rows[0]["results"]["B32"]["tpot_med_ms"]
            dp_32 = rows[3]["results"]["B32"]["tpot_med_ms"]
            tf16_32 = rows[1]["results"]["B32"]["tpot_med_ms"]
            ti8_32 = rows[2]["results"]["B32"]["tpot_med_ms"]
            print("\n  B=32 End-to-End Speedups:")
            print(f"    DP4A vs FLASH_ATTN     : {fa_32 / dp_32:.3f}x  ({fa_32:.2f} -> {dp_32:.2f} ms/tok)")
            print(f"    DP4A vs TRITON FP16    : {tf16_32 / dp_32:.3f}x  ({tf16_32:.2f} -> {dp_32:.2f} ms/tok)")
            print(f"    DP4A vs TRITON INT8    : {ti8_32 / dp_32:.3f}x  ({ti8_32:.2f} -> {dp_32:.2f} ms/tok)")


@app.local_entrypoint()
def main(step: str = "all", gpu: str = "H100"):
    if step in ("calibrate", "all"):
        run_calibrate.with_options(gpu=gpu).remote()
    if step != "calibrate":
        run_study.with_options(gpu=gpu).remote(step=step)