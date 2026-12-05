import os
import modal

app = modal.App("dp4a-sass-diag")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "ninja")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="B200", timeout=300)
def dump_sass():
    import re, subprocess
    from collections import Counter
    import torch
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext = load(
        name=f"dp4a_sass_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    sass = subprocess.run(
        ["cuobjdump", "-sass", ext.__file__],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ).stdout

    # isolate dp4a_reg_prefetch_stage1_kernel sass
    m = re.search(r"(Function\s*:\s*.*dp4a_reg_prefetch_stage1_kernel.*?)(?=Function\s*:|\Z)", sass, re.S)
    fn_sass = m.group(1) if m else sass

    op_counts = Counter()
    lines = fn_sass.splitlines()
    for ln in lines:
        # match sass opcode after /*hex*/ and optional @pred
        om = re.search(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?\w+\s+)?([A-Z0-9_.]+)", ln)
        if om:
            op = om.group(1).split(".")[0]
            op_counts[op] += 1

    print(f"sass for dp4a_reg_prefetch_stage1_kernel on sm_{major}{minor} ({len(lines)} lines):")
    print("top opcodes across whole kernel:")
    for op, cnt in op_counts.most_common(25):
        print(f"  {op:<12}: {cnt}")
    print("\nfull kernel sass:")
    print(fn_sass)
    return fn_sass


@app.local_entrypoint()
def main():
    fn_sass = dump_sass.remote()
    out = "results/cross_arch/b200_sm100/dp4a_reg_prefetch_sass.txt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(fn_sass)
    print(f"saved {out}")