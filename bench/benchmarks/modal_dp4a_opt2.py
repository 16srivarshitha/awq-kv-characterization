import os
import modal

app = modal.App("dp4a-opt2-bench")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


@app.function(image=image, timeout=600)
def run_opt2():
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

    ext_base = load(
        name=f"dp4a_opt2base_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_opt2 = load(
        name=f"dp4a_opt2_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_opt2.cu", "/root/repo/src/cuda/dp4a_opt2_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    print(f"\noption 2 instruction reduction bench on {props.name} (sm_{major}{minor})")

    # 1. parity check (b=2, s=8192, sp=8)
    b_chk, s_chk, h_q, h_kv, d = 2, 8192, 24, 8, 128
    sm_scale = 1.0 / math.sqrt(d)
    torch.manual_seed(42)
    q = torch.randn((b_chk, h_q, d), device="cuda", dtype=torch.float16)
    kf = torch.randn((b_chk, s_chk, h_kv, d), device="cuda", dtype=torch.float16)
    vf = torch.randn((b_chk, s_chk, h_kv, d), device="cuda", dtype=torch.float16)
    sk = (kf.abs().amax(dim=(0, 1)) / 127.0).clamp(min=1e-8).float()
    ki8 = torch.clamp(torch.round(kf / sk.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
    sv = (vf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
    vi8 = torch.clamp(torch.round(vf / sv.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
    qt = q.view(b_chk, h_kv, 3, d).float() * sk.view(1, h_kv, 1, d)
    qsc = (qt.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).float()
    qi8 = torch.clamp(torch.round(qt / qsc.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
    qsc_sm = (qsc * sm_scale).contiguous()

    qe = q.view(b_chk, h_q, 1, d).float()
    ke = kf.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ve = vf.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ref_fp16 = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) * sm_scale, dim=-1), ve).squeeze(2)

    outs = {}
    for label, fn in [
        ("base_reg_pref", lambda m, ml, ms: ext_base.launch_dp4a_pipe_stage1(1, qi8, qsc_sm, ki8, vi8, sv, m, ml, ms, 8)),
        ("opt2_fp32",     lambda m, ml, ms: ext_opt2.launch_dp4a_opt2_stage1(0, qi8, qsc_sm, ki8, vi8, sv, m, ml, ms, 8)),
        ("opt2_half2",    lambda m, ml, ms: ext_opt2.launch_dp4a_opt2_stage1(1, qi8, qsc_sm, ki8, vi8, sv, m, ml, ms, 8)),
    ]:
        mo = torch.empty((b_chk, h_kv, 8, 3, d), device="cuda", dtype=torch.float32)
        ml = torch.empty((b_chk, h_kv, 8, 3), device="cuda", dtype=torch.float32)
        ms = torch.empty((b_chk, h_kv, 8, 3), device="cuda", dtype=torch.float32)
        out = torch.empty((b_chk, h_q, d), device="cuda", dtype=torch.float16)
        fn(mo, ml, ms)
        _simt_split_kv_stage2_kernel[(b_chk * h_q,)](
            mo, ml, ms, out,
            mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
            out.stride(0), out.stride(1), out.stride(2), NUM_SPLITS=8, BLOCK_D=128, num_warps=2,
        )
        torch.cuda.synchronize()
        outs[label] = out
        rel_fp16 = ((out.float() - ref_fp16).norm() / ref_fp16.norm()).item()
        rel_base = ((out.float() - outs["base_reg_pref"].float()).norm() / outs["base_reg_pref"].float().norm()).item()
        print(f"  parity {label:<14} | rel_l2 vs fp16 = {rel_fp16:.3e} | rel_l2 vs base = {rel_base:.3e}")

    del q, kf, vf, ki8, vi8, sv, qt, qsc, qi8, qsc_sm, qe, ke, ve, ref_fp16, outs
    torch.cuda.empty_cache()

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

    s = 8192
    csv_rows = []
    print("\n2. timing (b=32 and cold-l2 b=1):")
    print(f"{'batch':<5} {'sp':<4} {'kernel':<18} | {'s1+s2 med':<10} {'p10':<8} {'p90':<8} | {'s1 alone'}")

    for b, sp_list in [(32, [8, 16, 32]), (1, [64, 128])]:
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

            for kname, launcher in [
                ("base_reg_pref", lambda i, sp=sp: ext_base.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp)),
                ("opt2_fp32",     lambda i, sp=sp: ext_opt2.launch_dp4a_opt2_stage1(0, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp)),
                ("opt2_half2",    lambda i, sp=sp: ext_opt2.launch_dp4a_opt2_stage1(1, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp)),
            ]:
                def run_s1(launcher=launcher):
                    for i in range(n_bufs):
                        launcher(i)
                def run_12(launcher=launcher, sp=sp):
                    for i in range(n_bufs):
                        launcher(i)
                        _simt_split_kv_stage2_kernel[(b * h_q,)](
                            mo, ml, ms, fo,
                            mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                            fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                        )
                med12, p10, p90 = measure_stats(run_12, n_bufs)
                med_s1, _, _ = measure_stats(run_s1, n_bufs)
                print(f"b={b:<2}   sp={sp:<3}  {kname:<18} | {med12:<10.2f} {p10:<8.2f} {p90:<8.2f} | {med_s1:.2f}")
                csv_rows.append([props.name, b, sp, kname, round(med12, 2), round(p10, 2), round(p90, 2), round(med_s1, 2)])

        del ki8_l, vi8_l, sv_l
        torch.cuda.empty_cache()

    # 3. ncu on base vs opt2_fp32 vs opt2_half2 at b=32, sp=8
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        hp = "/tmp/run_opt2_ncu.py"
        with open(hp, "w") as f:
            f.write(f"""
import ctypes, torch
from torch.utils.cpp_extension import load
ext_b = load(name="dp4a_opt2base_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
ext_o = load(name="dp4a_opt2_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_opt2.cu", "/root/repo/src/cuda/dp4a_opt2_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
b, s, h_kv, d, sp = 32, 8192, 8, 128, 8
qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ext_b.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
ext_o.launch_dp4a_opt2_stage1(0, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
ext_o.launch_dp4a_opt2_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
torch.cuda.synchronize()
l2 = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device="cuda")
cudart = ctypes.CDLL("libcudart.so")
l2.zero_(); torch.cuda.synchronize()
cudart.cudaProfilerStart()
ext_b.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp); l2.zero_()
ext_o.launch_dp4a_opt2_stage1(0, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp); l2.zero_()
ext_o.launch_dp4a_opt2_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp); torch.cuda.synchronize()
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
             "-k", "regex:(dp4a_reg_prefetch_stage1_kernel|dp4a_opt2_.*_stage1_kernel)",
             "--metrics", metrics, sys.executable, hp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ncu_log = nres.stdout
        print("\nncu comparison (b=32, sp=8):")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "batch", "splits", "kernel", "s1_s2_med_us", "p10_us", "p90_us", "s1_only_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_opt2.with_options(gpu=gpu).remote()
    gpu_dir = f"{gpu.strip().lower().replace(':', '_')}_{res['tag']}"
    out_dir = os.path.join("results", "cross_arch", gpu_dir)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"opt2_{gpu_dir}")
    with open(p + ".csv", "w") as f:
        f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f:
        f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")