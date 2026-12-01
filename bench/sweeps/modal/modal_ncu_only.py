import os
import modal

app = modal.App("ncu-stall-check")

# identical image definition reuses cached modal layers immediately
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=300)
def run_ncu():
    import shutil, subprocess, sys
    import torch

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    helper_py = "/tmp/run_r3_r5_ncu.py"
    with open(helper_py, "w") as hf:
        hf.write(f"""
import torch
from torch.utils.cpp_extension import load

ext_l = load(
    name="ladder_ncu_sm{major}{minor}",
    sources=["/root/repo/src/cuda/ladder_kernels.cu", "/root/repo/src/cuda/ladder_bind.cpp"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"],
    verbose=False,
)
ext_f = load(
    name="dp4a_ncu_sm{major}{minor}",
    sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"],
    verbose=False,
)

for b, sp in [(32, 8), (1, 64)]:
    s, h_q, h_kv, d = 8192, 24, 8, 128
    q = torch.randn((b, h_kv, 3, d), device="cuda", dtype=torch.float16)
    sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
    ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
    qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
    qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
    mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
    ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
    ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
    fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

    ext_l.run_ladder_rung(3, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
    ext_f.launch_dp4a_gqa_attn(q, sk, ki8, vi8, sv, qi8, qsc, mo, ml, ms, fo, sp)
    torch.cuda.synchronize()
""")

    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    metrics = ",".join([
        "sm__issue_active.avg.pct_of_peak_sustained_active",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
        "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
        "smsp__warp_issue_stalled_wait_per_warp_active.pct",
        "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
        "dram__bytes_read.sum.pct_of_peak_sustained_elapsed",
    ])
    cmd = [
        ncu_bin, "--clock-control", "none", "--target-processes", "all",
        "-k", "regex:(ladder_r3_dp4a_qk|dp4a_split_kv_stage1_kernel)",
        "--metrics", metrics,
        sys.executable, helper_py,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    log = res.stdout + "\n" + res.stderr
    print(f"ncu report for {props.name} (sm_{major}{minor}):")
    print(log)
    return {"tag": f"sm{major}{minor}", "log": log}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_ncu.with_options(gpu=gpu).remote()
    os.makedirs("results/cross_arch", exist_ok=True)
    p = f"results/cross_arch/ncu_{gpu.lower()}_{res['tag']}.txt"
    with open(p, "w") as f:
        f.write(res["log"])
    print(f"saved {p}")
