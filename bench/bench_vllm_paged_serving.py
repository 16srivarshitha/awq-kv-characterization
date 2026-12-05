import argparse
import os
import sys
import time
import torch

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)

# Register our custom backend before vLLM initializes
import src.vllm_dp4a_backend
from vllm import LLM, SamplingParams


def run_serving_bench(model_path: str, batch_sizes: list[int], ctx_len: int, gen_tokens: int):
    print("=" * 80)
    print(f"End-to-End vLLM Serving Benchmark with DP4A Paged Attention Backend")
    print(f"Model: {model_path} | Context: {ctx_len} | Output Tokens: {gen_tokens}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    # Initialize vLLM engine
    llm = LLM(
        model=model_path,
        dtype="half",
        max_model_len=ctx_len + gen_tokens + 64,
        gpu_memory_utilization=0.85,
        enable_chunked_prefill=True,
        max_num_seqs=max(batch_sizes),
        enforce_eager=False,  # Evaluates with CUDA Graph execution
    )

    sampling_params = SamplingParams(
        max_tokens=gen_tokens,
        min_tokens=gen_tokens,
        temperature=0.0,
        ignore_eos=True,
    )

    for b in batch_sizes:
        # Generate synthetic prompt token IDs
        prompts = [
            {"prompt_token_ids": [(i * 7919 + j) % 28000 + 100 for j in range(ctx_len)]}
            for i in range(b)
        ]

        # Warmup (triggers JIT compilation and CUDA graph capture)
        for _ in range(2):
            llm.generate(prompts[:min(b, 2)], SamplingParams(max_tokens=2, min_tokens=2, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()

        # Measure 1: TTFT (Pre-fill step)
        t0 = time.perf_counter()
        llm.generate(prompts, SamplingParams(max_tokens=1, min_tokens=1, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()
        ttft_s = time.perf_counter() - t0
        ttft_ms = (ttft_s * 1000.0)

        # Measure 2: Decode tokens (Generation throughput)
        t1 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        torch.cuda.synchronize()
        total_time_s = time.perf_counter() - t1
        
        # Isolate decode TPOT (Time Per Output Token)
        decode_time_s = max(total_time_s - ttft_s, 1e-4)
        tpot_ms = (decode_time_s / (gen_tokens - 1)) * 1000.0 if gen_tokens > 1 else ttft_ms
        total_tokens = b * gen_tokens
        tok_per_sec = total_tokens / total_time_s

        print(f"\n[Batch Size = {b:2d}]")
        print(f"  TTFT (1st token)       : {ttft_ms:7.2f} ms")
        print(f"  TPOT (per decode token): {tpot_ms:7.2f} ms")
        print(f"  Serving Throughput     : {tok_per_sec:7.1f} tokens/sec")
        print(f"  Total Duration         : {total_time_s:7.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--gen", type=int, default=32)
    args = parser.parse_args()

    run_serving_bench(args.model, args.batch, args.ctx, args.gen)