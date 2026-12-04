import os
import modal

app = modal.App("int4-phase3-suite")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=600)
def run_int4_phase3():
    import sys, io, csv, math, shutil, subprocess
    import torch
    import triton
    import triton.language as tl
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    os.chdir("/root/repo")

    from src.simt_attn import _simt_split_kv_stage2_kernel

    @triton.jit
    def _packed_loadonly_kernel(
        K_i32_ptr, V_i32_ptr, Out_ptr,
        stride_kb, stride_ks, stride_khkv, stride_kd,
        stride_vb, stride_vs, stride_vhkv, stride_vd,
        seq_len, NUM_SPLITS: tl.constexpr, SPLIT_TOKENS: tl.constexpr,
        BLOCK_K: tl.constexpr, BLOCK_D32: tl.constexpr,
    ):
        pid = tl.program_id(0)
        split_idx = pid % NUM_SPLITS
        rem = pid // NUM_SPLITS
        h_kv = rem % 8
        b = rem // 8
        tok_start = split_idx * SPLIT_TOKENS
        tok_end = tl.minimum(tok_start + SPLIT_TOKENS, seq_len)
        d32 = tl.arange(0, BLOCK_D32)
        acc = tl.zeros([BLOCK_D32], dtype=tl.int32)
        for t_base in range(tok_start, tok_end, BLOCK_K):
            tok_idx = t_base + tl.arange(0, BLOCK_K)
            mask = tok_idx < tok_end
            kc = tl.load(K_i32_ptr + b * stride_kb + tok_idx[:, None] * stride_ks + h_kv * stride_khkv + d32[None, :] * stride_kd, mask=mask[:, None], other=0)
            vc = tl.load(V_i32_ptr + b * stride_vb + tok_idx[:, None] * stride_vs + h_kv * stride_vhkv + d32[None, :] * stride_vd, mask=mask[:, None], other=0)
            acc += tl.sum(kc ^ vc, axis=0)
        tl.store(Out_ptr + pid, tl.sum(acc, axis=0))

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)

    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_i4 = load(
        name=f"int4_p3_sm{major}{minor}",
        sources=["/root/repo/src/cuda/int4_dp4a_kernels.cu", "/root/repo/src/cuda/int4_dp4a_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_i4_lad = load(
        name=f"int4_lad_sm{major}{minor}",
        sources=["/root/repo/src/cuda/int4_ladder_kernels.cu", "/root/repo/src/cuda/int4_ladder_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_i8_pipe = load(
        name=f"dp4a_p3i8_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    print(f"\nint4 phase 3 suite on {gpu_name} (sm_{major}{minor}) | l2={l2_mb:.1f} MB")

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

    # 1. split sweep: int4 orig vs int4 reg_prefetch vs int4 reg_prefetch asym_v vs int8 reg_prefetch
    print("\n1. split sweep (int4 vs int8 reg_prefetch, cold-l2):")
    print(f"{'batch':<5} {'splits':<6} {'kernel':<20} | {'median (us)':<12} | {'p10 (us)':<10} | {'p90 (us)':<10}")

    for b, sp_list in [(32, [2, 4, 8, 16, 32, 64]), (1, [32, 64, 128, 256])]:
        one_i4_mb = 2 * b * s * h_kv * 64 / (1024 * 1024)
        n_bufs_i4 = 1 if one_i4_mb > max(l2_mb, 64.0) * 2.1 else min(48, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_i4_mb)))
        one_i8_mb = 2 * b * s * h_kv * 128 / (1024 * 1024)
        n_bufs_i8 = 1 if one_i8_mb > max(l2_mb, 64.0) * 2.1 else min(24, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_i8_mb)))

        torch.manual_seed(42)
        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
        qb = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.1

        ki4_l = [torch.randint(0, 255, (b, s, h_kv, 64), device="cuda", dtype=torch.uint8) for _ in range(n_bufs_i4)]
        vi4_l = [torch.randint(0, 255, (b, s, h_kv, 64), device="cuda", dtype=torch.uint8) for _ in range(n_bufs_i4)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs_i4)]
        vo_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * (-0.2) for _ in range(n_bufs_i4)]
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        for sp in sp_list:
            mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
            ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)

            for var, vo_flag, kname in [
                (0, False, "int4_orig"),
                (1, False, "int4_reg_prefetch"),
                (1, True,  "int4_reg_pref_asymv"),
            ]:
                def run_i4(var=var, vo_flag=vo_flag, sp=sp, mo=mo, ml=ml, ms=ms):
                    for i in range(n_bufs_i4):
                        ext_i4.launch_int4_dp4a_stage1(
                            var, qi8, qsc, qb, ki4_l[i], vi4_l[i], sv_l[i],
                            vo_l[i] if vo_flag else None, mo, ml, ms, sp
                        )
                        _simt_split_kv_stage2_kernel[(b * h_q,)](
                            mo, ml, ms, fo,
                            mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                            fo.stride(0), fo.stride(1), fo.stride(2),
                            NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                        )
                med, p10, p90 = measure_stats(run_i4, n_bufs_i4)
                print(f"b={b:<2}   sp={sp:<3}   {kname:<20} | {med:<12.2f} | {p10:<10.2f} | {p90:<10.2f}")
                csv_rows.append([gpu_name, b, sp, kname, round(med, 2), round(p10, 2), round(p90, 2)])

        # int4 load-only floor
        sp_lo = 64 if b == 1 else 8
        st_lo = math.ceil(s / sp_lo)
        ki32_l = [x.view(torch.int32) for x in ki4_l]
        vi32_l = [x.view(torch.int32) for x in vi4_l]
        dummy_out = torch.empty((b * h_kv * sp_lo,), device="cuda", dtype=torch.int32)
        med_ld, p10_ld, p90_ld = measure_stats(lambda: [_packed_loadonly_kernel[(b * h_kv * sp_lo,)](
            ki32_l[i], vi32_l[i], dummy_out,
            ki32_l[i].stride(0), ki32_l[i].stride(1), ki32_l[i].stride(2), ki32_l[i].stride(3),
            vi32_l[i].stride(0), vi32_l[i].stride(1), vi32_l[i].stride(2), vi32_l[i].stride(3),
            s, NUM_SPLITS=sp_lo, SPLIT_TOKENS=st_lo, BLOCK_K=16, BLOCK_D32=16) for i in range(n_bufs_i4)], n_bufs_i4)
        print(f"b={b:<2}   sp={sp_lo:<3}   {'int4_loadonly':<20} | {med_ld:<12.2f} | {p10_ld:<10.2f} | {p90_ld:<10.2f}")
        csv_rows.append([gpu_name, b, sp_lo, "int4_loadonly", round(med_ld, 2), round(p10_ld, 2), round(p90_ld, 2)])

        del ki4_l, vi4_l, sv_l, vo_l, ki32_l, vi32_l, dummy_out
        torch.cuda.empty_cache()

        # side-by-side int8 reg_prefetch reference at key splits
        ki8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs_i8)]
        vi8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs_i8)]
        sv8_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs_i8)]
        for sp in ([8, 32] if b == 32 else [64]):
            mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
            ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            def run_i8(sp=sp, mo=mo, ml=ml, ms=ms):
                for i in range(n_bufs_i8):
                    ext_i8_pipe.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8_l[i], vi8_l[i], sv8_l[i], mo, ml, ms, sp)
                    _simt_split_kv_stage2_kernel[(b * h_q,)](
                        mo, ml, ms, fo,
                        mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                        ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                        fo.stride(0), fo.stride(1), fo.stride(2),
                        NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                    )
            med, p10, p90 = measure_stats(run_i8, n_bufs_i8)
            print(f"b={b:<2}   sp={sp:<3}   {'int8_reg_prefetch':<20} | {med:<12.2f} | {p10:<10.2f} | {p90:<10.2f}")
            csv_rows.append([gpu_name, b, sp, "int8_reg_prefetch", round(med, 2), round(p10, 2), round(p90, 2)])
        del ki8_l, vi8_l, sv8_l
        torch.cuda.empty_cache()

    # 2. 5-rung int4 diagnostic ladder (stage 1 only)
    print("\n2. 5-rung int4 diagnostic ladder:")
    for b, sp in [(32, 8), (1, 64)]:
        one_i4_mb = 2 * b * s * h_kv * 64 / (1024 * 1024)
        n_bufs = 1 if one_i4_mb > max(l2_mb, 64.0) * 2.1 else min(48, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_i4_mb)))
        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
        qb = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.1
        ki4_l = [torch.randint(0, 255, (b, s, h_kv, 64), device="cuda", dtype=torch.uint8) for _ in range(n_bufs)]
        vi4_l = [torch.randint(0, 255, (b, s, h_kv, 64), device="cuda", dtype=torch.uint8) for _ in range(n_bufs)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
        mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
        ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)

        for r_id, r_name in [(1, "r1_int4_load_only"), (2, "r2_int4_unpack_v"), (3, "r3_int4_dp4a_qk"), (4, "r4_int4_softmax")]:
            med, p10, p90 = measure_stats(lambda rid=r_id: [ext_i4_lad.run_int4_ladder_rung(
                rid, qi8, qsc, qb, ki4_l[i], vi4_l[i], sv_l[i], mo, ml, ms, sp) for i in range(n_bufs)], n_bufs)
            print(f"  b={b:<2} sp={sp:<2} {r_name:<24} : {med:7.2f} us (p10={p10:.2f}, p90={p90:.2f})")
            csv_rows.append([gpu_name, b, sp, r_name, round(med, 2), round(p10, 2), round(p90, 2)])

        for var, r_name in [(0, "r5_int4_orig_s1"), (1, "r5_int4_reg_pref_s1")]:
            med, p10, p90 = measure_stats(lambda var=var: [ext_i4.launch_int4_dp4a_stage1(
                var, qi8, qsc, qb, ki4_l[i], vi4_l[i], sv_l[i], None, mo, ml, ms, sp) for i in range(n_bufs)], n_bufs)
            print(f"  b={b:<2} sp={sp:<2} {r_name:<24} : {med:7.2f} us (p10={p10:.2f}, p90={p90:.2f})")
            csv_rows.append([gpu_name, b, sp, r_name, round(med, 2), round(p10, 2), round(p90, 2)])

        del ki4_l, vi4_l, sv_l
        torch.cuda.empty_cache()

    # 3. ncu metrics on int4 orig vs int4 reg_prefetch vs int8 reg_prefetch at b=32, sp=8
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        hp = "/tmp/run_p3_ncu.py"
        with open(hp, "w") as hf:
            hf.write(f"""
import torch
from torch.utils.cpp_extension import load
ext_i4 = load(name="int4_p3_sm{major}{minor}", sources=["/root/repo/src/cuda/int4_dp4a_kernels.cu", "/root/repo/src/cuda/int4_dp4a_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
ext_i8 = load(name="dp4a_p3i8_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
b, s, h_kv, d, sp = 32, 8192, 8, 128, 8
qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
qb = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.1
ki4 = torch.randint(0, 255, (b, s, h_kv, 64), device="cuda", dtype=torch.uint8)
vi4 = torch.randint(0, 255, (b, s, h_kv, 64), device="cuda", dtype=torch.uint8)
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ext_i4.launch_int4_dp4a_stage1(0, qi8, qsc, qb, ki4, vi4, sv, None, mo, ml, ms, sp)
ext_i4.launch_int4_dp4a_stage1(1, qi8, qsc, qb, ki4, vi4, sv, None, mo, ml, ms, sp)
ext_i8.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
torch.cuda.synchronize()
""")
        metrics = ",".join([
            "launch__registers_per_thread",
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "sm__issue_active.avg.pct_of_peak_sustained_active",
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
            "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct",
            "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct",
            "dram__bytes_read.sum",
        ])
        nres = subprocess.run(
            [ncu_bin, "--clock-control", "none", "--target-processes", "all",
             "-k", "regex:(int4_dp4a_stage1_orig_kernel|int4_dp4a_stage1_reg_prefetch_kernel|dp4a_reg_prefetch_stage1_kernel)",
             "--metrics", metrics, sys.executable, hp],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        ncu_log = nres.stdout
        print("\nncu metrics (int4 orig vs int4 reg_prefetch vs int8 reg_prefetch at b=32, sp=8):")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "batch", "splits", "kernel", "median_us", "p10_us", "p90_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main(gpu: str = "H100"):
    res = run_int4_phase3.with_options(gpu=gpu).remote()
    gpu_dir = f"{gpu.strip().lower().replace(':', '_')}_{res['tag']}"
    out_dir = os.path.join("results", "cross_arch", gpu_dir)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"int4_phase3_{gpu_dir}")
    with open(p + ".csv", "w") as f:
        f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f:
        f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")