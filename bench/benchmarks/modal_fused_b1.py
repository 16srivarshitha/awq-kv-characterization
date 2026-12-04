import os
import modal

app = modal.App("dp4a-fused-b1")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


@app.function(image=image, timeout=600)
def run_fused_bench():
    import sys, io, csv, math, shutil, subprocess
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    from src.simt_attn import _simt_split_kv_stage2_kernel

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_orig = load(
        name=f"dp4a_orig_f_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_pipe = load(
        name=f"dp4a_pipe_f_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    has_fi = False
    try:
        import flashinfer
        has_fi = True
    except ImportError:
        pass

    print(f"\nfused stage 1+2 verification and cold-l2 b=1 sweep on {gpu_name} (sm_{major}{minor}, l2={l2_mb:.1f} MB)")

    h_q, h_kv, d, s = 24, 8, 128, 8192

    # 1. parity check (fused vs unfused + mutating cuda graph replay check)
    print("\n1. parity check (fused vs unfused):")
    for b, sp in [(1, 32), (1, 64), (1, 128), (1, 256), (32, 8)]:
        torch.manual_seed(42 + sp)
        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.rand((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.02 + 0.005
        ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
        vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
        sv = torch.rand((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.05 + 0.01

        mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
        ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        cnt = torch.zeros((b, h_kv), device="cuda", dtype=torch.int32)
        out_u = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)
        out_f = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        ext_pipe.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
        _simt_split_kv_stage2_kernel[(b * h_q,)](
            mo, ml, ms, out_u,
            mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
            out_u.stride(0), out_u.stride(1), out_u.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
        )
        ext_pipe.launch_dp4a_fused(qi8, qsc, ki8, vi8, sv, mo, ml, ms, cnt, out_f, sp)
        torch.cuda.synchronize()
        diff = (out_f - out_u).abs().max().item()
        cnt_max = cnt.abs().max().item()
        print(f"  b={b:<2} sp={sp:<3} | max_diff={diff:.3e} | counter_after={cnt_max}")

    # mutating cuda graph replay check at b=1, sp=128
    qi8_g = torch.randint(-128, 127, (1, h_kv, 3, d), device="cuda", dtype=torch.int8)
    qsc_g = torch.ones((1, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
    ki8_g = torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8)
    vi8_g = torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8)
    sv_g = torch.ones((1, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
    mo_g = torch.empty((1, h_kv, 128, 3, d), device="cuda", dtype=torch.float32)
    ml_g = torch.empty((1, h_kv, 128, 3), device="cuda", dtype=torch.float32)
    ms_g = torch.empty((1, h_kv, 128, 3), device="cuda", dtype=torch.float32)
    cnt_g = torch.zeros((1, h_kv), device="cuda", dtype=torch.int32)
    out_g = torch.empty((1, h_q, d), device="cuda", dtype=torch.float16)

    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            ext_pipe.launch_dp4a_fused(qi8_g, qsc_g, ki8_g, vi8_g, sv_g, mo_g, ml_g, ms_g, cnt_g, out_g, 128)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ext_pipe.launch_dp4a_fused(qi8_g, qsc_g, ki8_g, vi8_g, sv_g, mo_g, ml_g, ms_g, cnt_g, out_g, 128)
    torch.cuda.current_stream().wait_stream(st)
    for r in range(20):
        torch.manual_seed(1000 + r)
        qi8_g.copy_(torch.randint(-128, 127, (1, h_kv, 3, d), device="cuda", dtype=torch.int8))
        g.replay()
    torch.cuda.synchronize()
    del g

    out_ref = torch.empty_like(out_g)
    ext_pipe.launch_dp4a_pipe_stage1(1, qi8_g, qsc_g, ki8_g, vi8_g, sv_g, mo_g, ml_g, ms_g, 128)
    _simt_split_kv_stage2_kernel[(h_q,)](
        mo_g, ml_g, ms_g, out_ref,
        mo_g.stride(0), mo_g.stride(1), mo_g.stride(2), mo_g.stride(3), mo_g.stride(4),
        ml_g.stride(0), ml_g.stride(1), ml_g.stride(2), ml_g.stride(3),
        out_ref.stride(0), out_ref.stride(1), out_ref.stride(2), NUM_SPLITS=128, BLOCK_D=128, num_warps=2,
    )
    torch.cuda.synchronize()
    print(f"  mutating graph replay #20 diff={((out_g - out_ref).abs().max().item()):.3e} | counter_after={cnt_g.abs().max().item()}\n")
    del qi8_g, qsc_g, ki8_g, vi8_g, sv_g, mo_g, ml_g, ms_g, cnt_g, out_g, out_ref

    # 2. timing helper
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

    csv_rows = []
    print("2. cold-l2 b=1 sweep + b=32 sp=8 check:")
    print(f"{'batch':<5} {'sp':<4} {'kernel':<24} | {'median (us)':<12} | {'p10 (us)':<10} | {'p90 (us)':<10}")

    for b, sp_list in [(1, [32, 64, 128, 256, 512]), (32, [8, 32])]:
        one_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if b == 32 else min(24, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_mb)))

        q_fp16 = torch.randn((b, h_q, d), device="cuda", dtype=torch.float16)
        q_simt = q_fp16.view(b, h_kv, 3, d).contiguous()
        sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
        ki8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        vi8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
        cnt = torch.zeros((b, h_kv), device="cuda", dtype=torch.int32)
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        for sp in sp_list:
            mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
            ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)

            def run_unfused(sp=sp, mo=mo, ml=ml, ms=ms):
                for i in range(n_bufs):
                    ext_pipe.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp)
                    _simt_split_kv_stage2_kernel[(b * h_q,)](
                        mo, ml, ms, fo,
                        mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                        ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                        fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                    )

            def run_fused(sp=sp, mo=mo, ml=ml, ms=ms):
                for i in range(n_bufs):
                    ext_pipe.launch_dp4a_fused(qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, cnt, fo, sp)

            def run_fused_e2e(sp=sp, mo=mo, ml=ml, ms=ms):
                for i in range(n_bufs):
                    ext_orig.launch_dp4a_variant(0, q_simt, sk, ki8_l[i], vi8_l[i], sv_l[i], qi8, qsc, mo, ml, ms, fo, 0 if False else sp)

            for tag, fn in [("unfused_reg_pref", run_unfused), ("fused_reg_pref", run_fused)]:
                med, p10, p90 = measure_stats(fn, n_bufs)
                print(f"b={b:<2}   sp={sp:<3}  {tag:<24} | {med:<12.2f} | {p10:<10.2f} | {p90:<10.2f}")
                csv_rows.append([gpu_name, b, sp, tag, round(med, 2), round(p10, 2), round(p90, 2)])

        del ki8_l, vi8_l, sv_l
        torch.cuda.empty_cache()

        if b == 1:
            n_fp16 = min(20, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / 32.0)))
            kf_l = [torch.randn((1, s, h_kv, d), device="cuda", dtype=torch.float16) for _ in range(n_fp16)]
            vf_l = [torch.randn((1, s, h_kv, d), device="cuda", dtype=torch.float16) for _ in range(n_fp16)]
            ks_l = [x.transpose(1, 2).contiguous() for x in kf_l]
            vs_l = [x.transpose(1, 2).contiguous() for x in vf_l]
            q_sdpa = q_fp16.view(1, h_q, 1, d)
            med_sd, p10_sd, p90_sd = measure_stats(lambda: [F.scaled_dot_product_attention(q_sdpa, ks_l[i], vs_l[i], enable_gqa=True) for i in range(n_fp16)], n_fp16)
            print(f"b=1    sp=0    {'pytorch_sdpa_fp16':<24} | {med_sd:<12.2f} | {p10_sd:<10.2f} | {p90_sd:<10.2f}")
            csv_rows.append([gpu_name, 1, 0, "pytorch_sdpa_fp16", round(med_sd, 2), round(p10_sd, 2), round(p90_sd, 2)])
            if has_fi:
                q_fi = q_fp16[0]
                med_fi, p10_fi, p90_fi = measure_stats(lambda: [flashinfer.single_decode_with_kv_cache(q_fi, kf_l[i][0], vf_l[i][0], kv_layout="NHD") for i in range(n_fp16)], n_fp16)
                print(f"b=1    sp=0    {'flashinfer_fp16':<24} | {med_fi:<12.2f} | {p10_fi:<10.2f} | {p90_fi:<10.2f}")
                csv_rows.append([gpu_name, 1, 0, "flashinfer_fp16", round(med_fi, 2), round(p10_fi, 2), round(p90_fi, 2)])
            del kf_l, vf_l, ks_l, vs_l
            torch.cuda.empty_cache()

    # 3. ncu check on fused kernel register count and occupancy
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        hp = "/tmp/run_fused_ncu.py"
        with open(hp, "w") as f:
            f.write(f"""
import torch
from torch.utils.cpp_extension import load
ext_p = load(name="dp4a_pipe_f_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
b, s, h_kv, d, sp = 1, 8192, 8, 128, 64
qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
cnt = torch.zeros((b, h_kv), device="cuda", dtype=torch.int32)
fo = torch.empty((b, 24, d), device="cuda", dtype=torch.float16)
ext_p.launch_dp4a_fused(qi8, qsc, ki8, vi8, sv, mo, ml, ms, cnt, fo, sp)
torch.cuda.synchronize()
""")
        metrics = "launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__issue_active.avg.pct_of_peak_sustained_active"
        nres = subprocess.run([ncu_bin, "--clock-control", "none", "--target-processes", "all", "-k", "regex:dp4a_reg_prefetch_fused_kernel", "--metrics", metrics, sys.executable, hp], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ncu_log = nres.stdout
        print("\nncu on fused kernel (b=1, sp=64):")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "batch", "splits", "kernel", "median_us", "p10_us", "p90_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main(gpu: str = "A100"):
    res = run_fused_bench.with_options(gpu=gpu).remote()
    gpu_dir = f"{gpu.strip().lower().replace(':', '_')}_{res['tag']}"
    out_dir = os.path.join("results", "cross_arch", gpu_dir)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"fused_b1_{gpu_dir}")
    with open(p + ".csv", "w") as f:
        f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f:
        f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")