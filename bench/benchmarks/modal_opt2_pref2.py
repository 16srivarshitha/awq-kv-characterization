import os
import modal

app = modal.App("dp4a-opt2-pref2")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="B200", timeout=600)
def run_pref2():
    import sys, io, csv, math, shutil, subprocess
    import torch
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    from src.simt_attn import _simt_split_kv_stage2_kernel

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_opt2 = load(
        name=f"dp4a_pref2_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_opt2.cu", "/root/repo/src/cuda/dp4a_opt2_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    print(f"\n2-tile-ahead prefetch check on {props.name} (sm_{major}{minor})")

    # 1. parity check pref1 vs pref2 (b=2, sp=8 and sp=32)
    for sp_chk in [8, 32]:
        torch.manual_seed(42)
        qi8 = torch.randint(-128, 127, (2, 8, 3, 128), device="cuda", dtype=torch.int8)
        qsc = torch.ones((2, 8, 3), device="cuda", dtype=torch.float32) * 0.01
        ki8 = torch.randint(-128, 127, (2, 8192, 8, 128), device="cuda", dtype=torch.int8)
        vi8 = torch.randint(-128, 127, (2, 8192, 8, 128), device="cuda", dtype=torch.int8)
        sv = torch.ones((2, 8192, 8), device="cuda", dtype=torch.float16) * 0.03
        mo = torch.empty((2, 8, sp_chk, 3, 128), device="cuda", dtype=torch.float32)
        ml = torch.empty((2, 8, sp_chk, 3), device="cuda", dtype=torch.float32)
        ms = torch.empty((2, 8, sp_chk, 3), device="cuda", dtype=torch.float32)
        o1 = torch.empty((2, 24, 128), device="cuda", dtype=torch.float16)
        o2 = torch.empty((2, 24, 128), device="cuda", dtype=torch.float16)
        ext_opt2.launch_dp4a_opt2_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp_chk)
        _simt_split_kv_stage2_kernel[(2 * 24,)](
            mo, ml, ms, o1, mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3), o1.stride(0), o1.stride(1), o1.stride(2),
            NUM_SPLITS=sp_chk, BLOCK_D=128, num_warps=2,
        )
        ext_opt2.launch_dp4a_opt2_stage1(3, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp_chk)
        _simt_split_kv_stage2_kernel[(2 * 24,)](
            mo, ml, ms, o2, mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3), o2.stride(0), o2.stride(1), o2.stride(2),
            NUM_SPLITS=sp_chk, BLOCK_D=128, num_warps=2,
        )
        torch.cuda.synchronize()
        print(f"  parity pref1 vs pref2 (sp={sp_chk}): max_diff={(o2 - o1).abs().max().item():.3e}")

    def measure_stats(fn, n_bufs=1, iters=60, warmup=20):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(warmup): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
        torch.cuda.current_stream().wait_stream(st)
        for _ in range(15): g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        lats = []
        for _ in range(iters):
            e0.record(); g.replay(); e1.record()
            torch.cuda.synchronize()
            lats.append((e0.elapsed_time(e1) / float(n_bufs)) * 1000.0)
        del g
        t = torch.tensor(lats)
        return t.median().item(), torch.quantile(t, 0.10).item(), torch.quantile(t, 0.90).item()

    h_q, h_kv, d, s = 24, 8, 128, 8192
    csv_rows = []
    print(f"\n{'batch':<5} {'sp':<4} {'kernel':<14} | {'s1+s2 med':<10} {'p10':<8} {'p90':<8} | {'s1 alone'}")

    for b, sp_list in [(32, [8, 16, 24, 32, 48]), (1, [64, 128])]:
        one_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if one_mb > max(l2_mb, 64.0) * 2.1 else min(24, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_mb)))
        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
        ki8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        vi8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        for sp in sp_list:
            mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
            ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)

            for mode, kname in [(1, "half2_pref1"), (3, "half2_pref2")]:
                def run_s1(mode=mode, sp=sp):
                    for i in range(n_bufs):
                        ext_opt2.launch_dp4a_opt2_stage1(mode, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp)
                def run_12(mode=mode, sp=sp):
                    for i in range(n_bufs):
                        ext_opt2.launch_dp4a_opt2_stage1(mode, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp)
                        _simt_split_kv_stage2_kernel[(b * h_q,)](
                            mo, ml, ms, fo,
                            mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                            fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                        )
                med12, p10, p90 = measure_stats(run_12, n_bufs)
                med_s1, _, _ = measure_stats(run_s1, n_bufs)
                print(f"b={b:<2}   sp={sp:<3}  {kname:<14} | {med12:<10.2f} {p10:<8.2f} {p90:<8.2f} | {med_s1:.2f}")
                csv_rows.append([props.name, b, sp, kname, round(med12, 2), round(p10, 2), round(p90, 2), round(med_s1, 2)])

        del ki8_l, vi8_l, sv_l
        torch.cuda.empty_cache()

    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        hp = "/tmp/run_pref2_ncu.py"
        with open(hp, "w") as f:
            f.write(f"""
import ctypes, torch
from torch.utils.cpp_extension import load
ext_o = load(name="dp4a_pref2_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_opt2.cu", "/root/repo/src/cuda/dp4a_opt2_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
b, s, h_kv, d, sp = 32, 8192, 8, 128, 32
qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ext_o.launch_dp4a_opt2_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
ext_o.launch_dp4a_opt2_stage1(3, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
torch.cuda.synchronize()
l2 = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device="cuda")
cudart = ctypes.CDLL("libcudart.so")
l2.zero_(); torch.cuda.synchronize()
cudart.cudaProfilerStart()
ext_o.launch_dp4a_opt2_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp); l2.zero_()
ext_o.launch_dp4a_opt2_stage1(3, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp); torch.cuda.synchronize()
cudart.cudaProfilerStop()
""")
        metrics = ",".join([
            "gpu__time_duration.sum",
            "launch__registers_per_thread",
            "dram__bytes_read.sum",
            "smsp__inst_executed.sum",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "sm__issue_active.avg.pct_of_peak_sustained_active",
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_wait_per_warp_active.pct",
            "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
        ])
        nres = subprocess.run(
            [ncu_bin, "--clock-control", "none", "--profile-from-start", "off", "--target-processes", "all",
             "-k", "regex:dp4a_opt2_half2.*stage1_kernel",
             "--metrics", metrics, sys.executable, hp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ncu_log = nres.stdout
        print("\nncu pref1 vs pref2 at b=32, sp=32:")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "batch", "splits", "kernel", "s1_s2_med_us", "p10_us", "p90_us", "s1_only_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main():
    res = run_pref2.remote()
    out_dir = os.path.join("results", "cross_arch", f"b200_{res['tag']}")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"opt2_pref2_b200_{res['tag']}")
    with open(p + ".csv", "w") as f: f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f: f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")