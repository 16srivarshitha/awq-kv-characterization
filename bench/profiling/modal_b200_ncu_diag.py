import os
import modal

app = modal.App("b200-ncu-sdpa-diag")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "ninja", "numpy")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="B200", timeout=600)
def run_b200_diag():
    import sys, shutil, subprocess
    import torch

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    # pre-compile extension before ncu attaches
    from torch.utils.cpp_extension import load
    load(
        name=f"dp4a_b200diag_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    hp = "/tmp/run_b200_sdpa_vs_dp4a.py"
    with open(hp, "w") as f:
        f.write(f"""
import ctypes
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from torch.nn.attention import SDPBackend, sdpa_kernel

ext_p = load(
    name="dp4a_b200diag_sm{major}{minor}",
    sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"],
    verbose=False,
)

b, s, h_q, h_kv, d, sp = 32, 8192, 24, 8, 128, 8
qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)

q_sdpa = torch.randn((b, h_q, 1, d), device="cuda", dtype=torch.float16)
ks = torch.randn((b, h_kv, s, d), device="cuda", dtype=torch.float16)
vs = torch.randn((b, h_kv, s, d), device="cuda", dtype=torch.float16)

# check which sdpa backends support gqa decode here
ok = []
for bname, bk in [
    ("flash", SDPBackend.FLASH_ATTENTION),
    ("cudnn", SDPBackend.CUDNN_ATTENTION),
    ("efficient", SDPBackend.EFFICIENT_ATTENTION),
    ("math", SDPBackend.MATH),
]:
    try:
        with sdpa_kernel([bk]):
            F.scaled_dot_product_attention(q_sdpa, ks, vs, enable_gqa=True)
        ok.append(bname)
    except Exception:
        pass
print(f"sdpa supported backends: {{ok}}")

# warmup outside profiler window so lazy init kernels are excluded
for _ in range(3):
    ext_p.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
    F.scaled_dot_product_attention(q_sdpa, ks, vs, enable_gqa=True)
torch.cuda.synchronize()

# flush l2 with dummy write so both kernels see cold dram
l2_flush = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device="cuda")
l2_flush.zero_()
torch.cuda.synchronize()

cudart = ctypes.CDLL("libcudart.so")
cudart.cudaProfilerStart()
ext_p.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
l2_flush.zero_()
F.scaled_dot_product_attention(q_sdpa, ks, vs, enable_gqa=True)
torch.cuda.synchronize()
cudart.cudaProfilerStop()
""")

    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    if not os.path.exists(ncu_bin):
        return {"tag": f"sm{major}{minor}", "log": "ncu binary not found"}

    # pass 1: standard sections for pipes, sol, stalls, dram/l2, and instruction counts
    cmd_sec = [
        ncu_bin,
        "--clock-control", "none",
        "--profile-from-start", "off",
        "--target-processes", "all",
        "--section", "SpeedOfLight",
        "--section", "ComputeWorkloadAnalysis",
        "--section", "MemoryWorkloadAnalysis",
        "--section", "InstructionStats",
        "--section", "SchedulerStats",
        "--section", "WarpStateStats",
        sys.executable, hp,
    ]
    res_sec = subprocess.run(cmd_sec, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    # pass 2: focused raw metrics for side-by-side instruction/byte math
    raw_metrics = ",".join([
        "gpu__time_duration.sum",
        "smsp__inst_executed.sum",
        "dram__bytes_read.sum",
        "lts__t_sector_hit_rate.pct",
        "launch__registers_per_thread",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "sm__issue_active.avg.pct_of_peak_sustained_active",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
        "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
        "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
        "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    ])
    cmd_raw = [
        ncu_bin,
        "--clock-control", "none",
        "--profile-from-start", "off",
        "--target-processes", "all",
        "--metrics", raw_metrics,
        sys.executable, hp,
    ]
    res_raw = subprocess.run(cmd_raw, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    full_log = f"[ncu sections on {props.name} sm_{major}{minor}]\n{res_sec.stdout}\n\n[ncu raw metrics]\n{res_raw.stdout}"
    print(full_log)
    return {"tag": f"sm{major}{minor}", "log": full_log}


@app.local_entrypoint()
def main():
    res = run_b200_diag.remote()
    out_dir = os.path.join("results", "cross_arch", f"b200_{res['tag']}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"b200_sdpa_vs_dp4a_ncu.txt")
    with open(out_path, "w") as f:
        f.write(res["log"])
    print(f"saved {out_path}")