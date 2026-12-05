import modal

app = modal.App("vllm-031-paged-inspect")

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
    )
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=300)
def inspect_and_test():
    import inspect
    from vllm.v1.attention.ops import triton_unified_attention
    from vllm.v1.worker import gpu_model_runner

    print("=== triton_unified_attention lines 495..605 ===")
    u_lines = inspect.getsource(triton_unified_attention).splitlines()
    print("\n".join(f"{i+1}: {u_lines[i]}" for i in range(494, min(605, len(u_lines)))))

    print("\n=== gpu_model_runner kv_cache allocation ===")
    g_src = inspect.getsource(gpu_model_runner)
    for i, line in enumerate(g_src.splitlines(), 1):
        if any(k in line for k in ("state_content_bytes", "get_kv_cache_shape", "kv_cache_raw", "kv_cache_dtype", "page_size_bytes")):
            print(f"{i}: {line}")

@app.local_entrypoint()
def main(gpu: str = "H100"):
    inspect_and_test.with_options(gpu=gpu).remote()