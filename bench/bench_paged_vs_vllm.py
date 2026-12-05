import modal

app = modal.App("paged-serving-benchmark")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("uv", "ninja")
    .run_commands(
        "uv pip install --system "
        "\"https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl\" "
        "--index-strategy unsafe-best-match "
        "--extra-index-url https://download.pytorch.org/whl/cu129",
        "uv pip install --system --reinstall --no-deps torchcodec "
        "--index-url https://download.pytorch.org/whl/cu129",
        "uv pip install --system -q --only-binary=:all: flashinfer-python || true",
    )
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=600)
def run_paged_bench():
    import math, os, subprocess, sys, time, torch
    from torch.utils.cpp_extension import load
    import triton
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    import flashinfer

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext = load(
        name=f"dp4a_paged_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_paged.cu", "/root/repo/src/cuda/dp4a_paged_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    dev = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"\n=== Paged-KV Serving Benchmark on {gpu_name} (sm_{major}{minor}) ===")

    def measure_graph(fn, iters=80, warmup=25):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(warmup): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
        torch.cuda.current_stream().wait_stream(st)
        for _ in range(15): g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters): g.replay()
        e1.record()
        torch.cuda.synchronize()
        return (e0.elapsed_time(e1) / float(iters)) * 1000.0

    h_q, h_kv, d, block_size = 24, 8, 128, 16
    sm_scale = 1.0 / math.sqrt(d)

    print(f"{'batch':<6} {'kernel':<26} | {'latency (us)':<12} | {'speedup vs vLLM':<16}")
    print("-" * 68)

    for b in [1, 4, 16, 32]:
        s = 8192
        max_blocks = (s + block_size - 1) // block_size
        num_blocks = b * max_blocks + 64

        seq_lens = torch.full((b,), s, device=dev, dtype=torch.int32)
        q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
        s_k = (torch.rand((h_kv, d), device=dev, dtype=torch.float32) * 0.04 + 0.01).contiguous()

        # Non-contiguous, shuffled physical block table
        perm = torch.randperm(num_blocks, device=dev, dtype=torch.int32)
        block_tables = perm[: b * max_blocks].view(b, max_blocks).contiguous()

        # Allocate Paged Caches
        # 1. INT8 Paged Cache for our kernel
        kv_cache_int8 = torch.randint(-128, 127, (num_blocks, 2, block_size, h_kv, d), device=dev, dtype=torch.int8)
        k_c_i8, v_c_i8 = kv_cache_int8[:, 0].contiguous(), kv_cache_int8[:, 1].contiguous()
        sv_cache = torch.ones((num_blocks, block_size, h_kv), device=dev, dtype=torch.float16)

        # 2. FP16 Paged Cache for vLLM & FlashInfer: [num_blocks, block_size, h_kv, d]
        k_c_fp16 = torch.randn((num_blocks, block_size, h_kv, d), device=dev, dtype=torch.float16)
        v_c_fp16 = torch.randn((num_blocks, block_size, h_kv, d), device=dev, dtype=torch.float16)

        # Workspace buffers for dp4a
        sp = 64 if b == 1 else (16 if b <= 8 else 8)
        qi8 = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8)
        qsc = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)
        mo = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
        ml = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
        ms = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
        out_dp4a = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)
        out_vllm = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)
        out_fi = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)

        # 1. Our Paged dp4a kernel
        def run_dp4a():
            ext.paged_dp4a_attn(q, s_k, k_c_i8, v_c_i8, sv_cache, block_tables, seq_lens, qi8, qsc, mo, ml, ms, out_dp4a, sp, sm_scale)
        lat_dp4a = measure_graph(run_dp4a)

        # 2. vLLM native unified_attention (decode mode)
        cu_seqlens_q = torch.arange(0, b + 1, device=dev, dtype=torch.int32)
        def run_vllm():
            unified_attention(
                q=q,
                k=k_c_fp16,
                v=v_c_fp16,
                out=out_vllm,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=1,
                seqused_k=seq_lens,
                max_seqlen_k=s,
                softmax_scale=sm_scale,
                causal=True,
                window_size=(-1, -1),
                block_table=block_tables,
                softcap=0.0,
                q_descale=None,
                k_descale=None,
                v_descale=None,
            )
        lat_vllm = measure_graph(run_vllm)

        # 3. FlashInfer Paged Decode
        if b == 1:
            q_single = q[0]
            lat_fi = measure_graph(lambda: flashinfer.single_decode_with_kv_cache(
                q_single, k_c_fp16[block_tables[0, :max_blocks]], v_c_fp16[block_tables[0, :max_blocks]], kv_layout="NHD"))
        else:
            paged_kv_fi = torch.stack([k_c_fp16, v_c_fp16], dim=1).contiguous()
            kv_indptr = torch.arange(0, b + 1, device=dev, dtype=torch.int32) * max_blocks
            kv_indices = block_tables.view(-1).contiguous()
            kv_last_page = torch.full((b,), block_size, device=dev, dtype=torch.int32)
            fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
            wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(fi_ws, "NHD", use_cuda_graph=True, use_tensor_cores=True)
            wrapper.plan(kv_indptr, kv_indices, kv_last_page, h_q, h_kv, d, block_size, pos_encoding_mode="NONE", q_data_type=torch.float16, kv_data_type=torch.float16)
            lat_fi = measure_graph(lambda: wrapper.run(q, paged_kv_fi))
            lat_fi = measure_graph(lambda: wrapper.run(q, paged_kv_fi))

        print(f"b={b:<4} vllm_unified_attn (FP16)  | {lat_vllm:8.2f} us   | 1.00x")
        print(f"b={b:<4} flashinfer_paged (FP16)    | {lat_fi:8.2f} us   | {lat_vllm / lat_fi:.2f}x")
        print(f"b={b:<4} dp4a_paged (INT8)          | {lat_dp4a:8.2f} us   | {lat_vllm / lat_dp4a:.2f}x (vs FI: {lat_fi / lat_dp4a:.2f}x)")
        print("-" * 68)


@app.local_entrypoint()
def main(gpu: str = "H100"):
    run_paged_bench.with_options(gpu=gpu).remote()