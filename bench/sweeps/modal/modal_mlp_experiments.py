import os
import modal

app = modal.App("dp4a-mlp-experiments")

# identical image definition reuses cached modal image with zero rebuild
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=450)
def run_mlp():
    import sys, re, csv, io, glob, math, shutil, subprocess
    import torch
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    os.chdir("/root/repo")
    from src.simt_attn import _simt_split_kv_stage2_kernel

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"
    print(f"gpu: {props.name} | sm_{major}{minor} | sms={props.multi_processor_count} | l2={l2_mb:.1f} mb")

    ext_orig = load(
        name=f"dp4a_orig_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_pipe = load(
        name=f"dp4a_pipe_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    # sass check for bar.sync and ldgsts on new kernels
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    for so in glob.glob("/root/.cache/torch_extensions/**/dp4a_pipe_*.so", recursive=True):
        out = subprocess.run([cuobjdump, "-sass", so], stdout=subprocess.PIPE, text=True).stdout
        for blk in re.split(r"Function\s*:\s*", out)[1:]:
            fn = blk.splitlines()[0].strip()
            if "dp4a_" in fn:
                ldgsts = len(re.findall(r"\bLDGSTS\b", blk))
                bar = len(re.findall(r"\bBAR\.SYNC\b", blk))
                idp = len(re.findall(r"\bIDP\b", blk))
                print(f"  sass {fn[:40]:<40} | idp={idp:<2} ldgsts={ldgsts:<2} bar={bar}")

    def measure_unrolled(fn, n_bufs, iters=60):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3): fn()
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
        us = (e0.elapsed_time(e1) / (iters * float(n_bufs))) * 1000.0
        del g
        return us

    rows = []
    s, h_q, h_kv, d = 8192, 24, 8, 128

    # 1. zero-code-change split sweep on r5 at b=32 and cold b=1
    print("\nexp 1: split sweep on r5 (dp4a_orig, zero code change):")
    for b, sp_list in [(32, [8, 16, 32, 64]), (1, [64, 128, 256])]:
        one_i8_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if one_i8_mb > max(l2_mb, 64.0) * 2.0 else min(12, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_i8_mb)))
        q = torch.randn((b, h_kv, 3, d), device="cuda", dtype=torch.float16)
        sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
        ki8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        vi8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
        qi8_b = torch.empty((b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc_b = torch.empty((b, h_kv, 3), device="cuda", dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        for sp in sp_list:
            mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
            ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            us = measure_unrolled(lambda sp=sp, mo=mo, ml=ml, ms=ms: [ext_orig.launch_dp4a_gqa_attn(
                q, sk, ki8_l[i], vi8_l[i], sv_l[i], qi8_b, qsc_b, mo, ml, ms, fo, sp) for i in range(n_bufs)], n_bufs, 80 if b == 1 else 30)
            print(f"  b={b:<2} sp={sp:<3} (ctas={b*h_kv*sp:<5}) | full_us={us:7.2f}")
            rows.append(["split_sweep_r5", b, sp, b * h_kv * sp, round(us, 2)])
        del ki8_l, vi8_l, sv_l
        torch.cuda.empty_cache()

    # 2 & 3. parity + latency of reg_prefetch and 1-warp cp.async (3 & 4 stages)
    print("\nexp 2 & 3: reg_prefetch vs 1-warp cp.async (zero bar.sync):")
    for b, sp in [(1, 64), (32, 8)]:
        one_i8_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if one_i8_mb > max(l2_mb, 64.0) * 2.0 else min(12, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_i8_mb)))
        torch.manual_seed(42)
        q = torch.randn((b, h_q, d), device="cuda", dtype=torch.float16)
        q_simt = q.view(b, h_kv, 3, d).contiguous()
        kf_0 = torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16)
        vf_0 = torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16)
        sk = (kf_0.abs().amax(dim=(0, 1)) / 127.0).float().contiguous()
        ki8_0 = torch.clamp(torch.round(kf_0 / sk.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
        sv_0 = (vf_0.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
        vi8_0 = torch.clamp(torch.round(vf_0 / sv_0.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()

        q_tilde = q_simt.float() * sk.view(1, h_kv, 1, d)
        sq = (q_tilde.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).float().contiguous()
        qi8 = torch.clamp(torch.round(q_tilde / sq), -128, 127).to(torch.int8).contiguous()
        qsc = (sq.squeeze(-1) * (1.0 / math.sqrt(d))).contiguous()

        ki8_l = [ki8_0] + [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs - 1)]
        vi8_l = [vi8_0] + [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs - 1)]
        sv_l = [sv_0] + [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs - 1)]

        mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
        ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        ref = None
        if b == 1:
            qe = q.view(b, h_q, 1, d)
            ke = kf_0.repeat_interleave(3, dim=2).transpose(1, 2)
            ve = vf_0.repeat_interleave(3, dim=2).transpose(1, 2)
            ref = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) / math.sqrt(d), dim=-1), ve).squeeze(2)

        def run_stage2():
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo, ml, ms, fo,
                mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)

        lat_orig = measure_unrolled(lambda: [ext_orig.launch_dp4a_gqa_attn(
            q_simt, sk, ki8_l[i], vi8_l[i], sv_l[i], qi8, qsc, mo, ml, ms, fo, sp) for i in range(n_bufs)], n_bufs, 80 if b == 1 else 30)
        print(f"  b={b:<2} sp={sp:<2} | orig_dp4a (full)   : {lat_orig:7.2f} us")
        rows.append(["pipelined", b, sp, "orig_dp4a", round(lat_orig, 2)])

        for mode, mname in [(1, "reg_prefetch"), (3, "cp_async_3stg"), (4, "cp_async_4stg")]:
            ext_pipe.launch_dp4a_pipe_stage1(mode, qi8, qsc, ki8_l[0], vi8_l[0], sv_l[0], mo, ml, ms, sp)
            run_stage2()
            torch.cuda.synchronize()
            err_s = f" (rel_l2={((ref - fo).norm() / ref.norm()).item():.2e})" if ref is not None else ""
            lat_p = measure_unrolled(lambda mode=mode: [(
                ext_pipe.launch_dp4a_pipe_stage1(mode, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp),
                run_stage2()
            ) for i in range(n_bufs)], n_bufs, 80 if b == 1 else 30)
            print(f"  b={b:<2} sp={sp:<2} | {mname:<18} : {lat_p:7.2f} us{err_s}")
            rows.append(["pipelined", b, sp, mname, round(lat_p, 2)])
        del kf_0, vf_0, ki8_l, vi8_l, sv_l
        torch.cuda.empty_cache()

    # ncu check on cp_async_4stg at b=32, sp=8
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    if os.path.exists(ncu_bin):
        hp = "/tmp/run_cp_ncu.py"
        with open(hp, "w") as hf:
            hf.write(f"""
import torch
from torch.utils.cpp_extension import load
ext = load(name="dp4a_pipe_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
b, s, h_kv, d, sp = 32, 8192, 8, 128, 8
qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ext.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
ext.launch_dp4a_pipe_stage1(4, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
torch.cuda.synchronize()
""")
        metrics = "sm__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,dram__bytes_read.sum.pct_of_peak_sustained_elapsed"
        nres = subprocess.run([ncu_bin, "--clock-control", "none", "--target-processes", "all", "-k", "regex:(dp4a_reg_prefetch|dp4a_cp_async)", "--metrics", metrics, sys.executable, hp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print("\nncu comparison (reg_prefetch vs cp_async_4stg at b=32, sp=8):")
        print(nres.stdout)

    out_io = io.StringIO()
    csv.writer(out_io).writerows([["exp", "batch", "splits", "variant", "us"]] + rows)
    return {"tag": f"sm{major}{minor}", "csv": out_io.getvalue()}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_mlp.with_options(gpu=gpu).remote()
    os.makedirs("results/cross_arch", exist_ok=True)
    p = f"results/cross_arch/mlp_exp_{gpu.lower()}_{res['tag']}.csv"
    with open(p, "w") as f: f.write(res["csv"])
    print(f"saved {p}")
