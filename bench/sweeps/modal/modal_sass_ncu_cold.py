import os
import modal

app = modal.App("sass-ncu-cold-diag")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=600)
def run_diag():
    import sys, re, csv, io, glob, math, shutil, subprocess
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    os.chdir("/root/repo")

    from src.simt_attn import _simt_split_kv_stage1_kernel, _simt_split_kv_stage2_kernel
    from src.scale_free_int8_attn import _int32_packed_fused_sk_vtok_stage1_kernel
    from bench.profiling.step0_timing_diag import _padded_tensorcore_stage1_kernel, _padded_stage2_kernel

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)

    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    target_sm = f"sm_{major}{minor}"
    arch_flag = f"-arch={target_sm}" if target_sm in nvcc_codes else "-arch=sm_90"
    print(f"gpu: {gpu_name} | device_cap=sm_{major}{minor} | l2={l2_mb:.1f} mb | nvcc_flag={arch_flag}")

    ext_ladder = load(
        name=f"ladder_diag_sm{major}{minor}",
        sources=["/root/repo/src/cuda/ladder_kernels.cu", "/root/repo/src/cuda/ladder_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_full = load(
        name=f"dp4a_diag_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    # 1. disassemble compiled .so files and count sass instructions per rung
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    so_files = glob.glob("/root/.cache/torch_extensions/**/ladder_diag_*.so", recursive=True) + \
               glob.glob("/root/.cache/torch_extensions/**/dp4a_diag_*.so", recursive=True)

    sass_rows = []
    r3_sass_snippet = ""
    target_funcs = [
        "ladder_r1_load_only",
        "ladder_r2_load_unpack",
        "ladder_r3_dp4a_qk",
        "ladder_r4_softmax",
        "dp4a_split_kv_stage1_kernel",
    ]

    for so_path in so_files:
        out = subprocess.run([cuobjdump, "-sass", so_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout
        # capture actual cubin arch header emitted
        arch_hdrs = re.findall(r"code for (sm_\d+)", out)
        print(f"\ndisassembling {os.path.basename(so_path)} | embedded archs: {sorted(set(arch_hdrs))}")

        # split sass by function blocks
        blocks = re.split(r"Function\s*:\s*", out)
        for blk in blocks[1:]:
            fname = blk.splitlines()[0].strip()
            matched = next((tf for tf in target_funcs if tf in fname), None)
            if not matched:
                continue
            idp = len(re.findall(r"\bIDP(?:\.4A)?\b", blk))
            shfl = len(re.findall(r"\bSHFL\b", blk))
            ex2 = len(re.findall(r"\bMUFU\.EX2\b", blk))
            fp_alu = len(re.findall(r"\b(?:FFMA|FADD|FMUL)\b", blk))
            int_alu = len(re.findall(r"\b(?:IMAD|IADD3|PRMT|LOP3|ISETP|SHF)\b", blk))
            ldg = len(re.findall(r"\bLDG\b", blk))
            bar = len(re.findall(r"\bBAR\.SYNC\b", blk))
            sass_rows.append([gpu_name, f"sm_{major}{minor}", matched, idp, shfl, ex2, fp_alu, int_alu, ldg, bar])
            print(f"  {matched:<28} | idp={idp:<3} shfl={shfl:<3} ex2={ex2:<3} fp={fp_alu:<3} int={int_alu:<3} ldg={ldg:<3} bar={bar:<2}")
            if matched == "ladder_r3_dp4a_qk":
                lines = [ln for ln in blk.splitlines() if "/*" in ln]
                r3_sass_snippet = "\n".join(lines[:55])

    print("\nr3_dp4a_qk sass snippet (first 55 instructions):")
    print(r3_sass_snippet)

    # 2. try nsight compute (ncu) on r5 (dp4a_split_kv_stage1_kernel)
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        helper_py = "/tmp/run_r5_once.py"
        with open(helper_py, "w") as hf:
            hf.write(f"""
import os, torch
from torch.utils.cpp_extension import load
ext = load(
    name="dp4a_diag_sm{major}{minor}",
    sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"],
    verbose=False,
)
b, s, h_q, h_kv, d, sp = 32, 8192, 24, 8, 128, 8
q = torch.randn((b, h_kv, 3, d), device="cuda", dtype=torch.float16)
sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
qi8 = torch.empty((b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.empty((b, h_kv, 3), device="cuda", dtype=torch.float32)
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)
ext.launch_dp4a_gqa_attn(q, sk, ki8, vi8, sv, qi8, qsc, mo, ml, ms, fo, sp)
torch.cuda.synchronize()
""")
        ncu_cmd = [
            ncu_bin, "--clock-control", "none", "--target-processes", "all",
            "-k", "dp4a_split_kv_stage1_kernel", "-c", "1",
            "--section", "LaunchStats", "--section", "SchedulerStats", "--section", "WarpStateStats",
            "--metrics", "sm__issue_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct",
            sys.executable, helper_py,
        ]
        ncu_res = subprocess.run(ncu_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        ncu_log = ncu_res.stdout + "\n" + ncu_res.stderr
        print("\nncu output (b=32, sp=8, r5):")
        print(ncu_log[:4000])
    else:
        print(f"\nncu binary not available ({ncu_bin})")

    # 3. cold-l2 fp16 baselines (including flashinfer) vs int8 at b=1 and b=4
    has_fi = False
    try:
        import flashinfer
        has_fi = True
    except ImportError:
        pass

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

    cold_rows = []
    for b in [1, 4]:
        s, h_q, h_kv, d = 8192, 24, 8, 128
        sm_scale = 1.0 / math.sqrt(d)
        one_fp16_mb = 2 * b * s * h_kv * d * 2 / (1024 * 1024)
        n_bufs = min(12, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_fp16_mb)))
        sp = 64 if b == 1 else 16
        st_tok = math.ceil(s / sp)

        torch.manual_seed(7)
        q = torch.randn((b, h_q, d), device="cuda", dtype=torch.float16)
        q_simt = q.view(b, h_kv, 3, d).contiguous()
        q_pad = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.float16); q_pad[:, :, :3, :] = q_simt
        q_sdpa = q.view(b, h_q, 1, d)
        q_i8_b = torch.empty((b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        q_sc_b = torch.empty((b, h_kv, 3), device="cuda", dtype=torch.float32)

        kf_l = [torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16) for _ in range(n_bufs)]
        vf_l = [torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16) for _ in range(n_bufs)]
        ks_l = [x.transpose(1, 2).contiguous() for x in kf_l]
        vs_l = [x.transpose(1, 2).contiguous() for x in vf_l]

        ki8_l, vi8_l, ki32_l, vi32_l, sv_l, sk_l = [], [], [], [], [], []
        for i in range(n_bufs):
            sk = (kf_l[i].abs().amax(dim=(0, 1)) / 127.0).float().contiguous()
            ki8 = torch.clamp(torch.round(kf_l[i] / sk.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
            sv = (vf_l[i].abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
            vi8 = torch.clamp(torch.round(vf_l[i] / sv.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
            ki8_l.append(ki8); vi8_l.append(vi8); ki32_l.append(ki8.view(torch.int32)); vi32_l.append(vi8.view(torch.int32))
            sv_l.append(sv); sk_l.append(sk)

        mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
        ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
        mo3 = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
        ml3 = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        ms3 = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        print(f"\ncold-l2 unified baselines on {gpu_name} (b={b}, sp={sp}, n_bufs={n_bufs}, total={n_bufs*one_fp16_mb:.0f} mb):")
        if has_fi and b == 1:
            try:
                q_fi = q[0]
                l_fi = measure_unrolled(lambda: [flashinfer.single_decode_with_kv_cache(q_fi, kf_l[i][0], vf_l[i][0], kv_layout="NHD") for i in range(n_bufs)], n_bufs)
                print(f"  flashinfer_fp16   : {l_fi:6.2f} us")
                cold_rows.append([gpu_name, b, sp, n_bufs, "flashinfer_fp16", round(l_fi, 2)])
            except Exception as e:
                print(f"  flashinfer_fp16   : failed ({e})")

        l_sdpa = measure_unrolled(lambda: [F.scaled_dot_product_attention(q_sdpa, ks_l[i], vs_l[i], enable_gqa=True) for i in range(n_bufs)], n_bufs)
        l_tc = measure_unrolled(lambda: [(
            _padded_tensorcore_stage1_kernel[(b * h_kv * sp,)](
                q_pad, kf_l[i], vf_l[i], mo16, ml16, q_pad.stride(0), q_pad.stride(1), q_pad.stride(2), q_pad.stride(3),
                kf_l[i].stride(0), kf_l[i].stride(1), kf_l[i].stride(2), kf_l[i].stride(3), vf_l[i].stride(0), vf_l[i].stride(1), vf_l[i].stride(2), vf_l[i].stride(3),
                mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4), ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_G=16, BLOCK_K=32, BLOCK_D=128, num_warps=4, num_stages=2),
            _padded_stage2_kernel[(b * h_q,)](
                mo16, ml16, fo, mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        ) for i in range(n_bufs)], n_bufs)
        l_simt = measure_unrolled(lambda: [(
            _simt_split_kv_stage1_kernel[(b * h_kv * sp,)](
                q_simt, kf_l[i], vf_l[i], mo3, ml3, ms3, q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                kf_l[i].stride(0), kf_l[i].stride(1), kf_l[i].stride(2), kf_l[i].stride(3), vf_l[i].stride(0), vf_l[i].stride(1), vf_l[i].stride(2), vf_l[i].stride(3),
                mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4), ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3),
                s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_K=16, BLOCK_D=128, num_warps=1, num_stages=1),
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo3, ml3, ms3, fo, mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        ) for i in range(n_bufs)], n_bufs)
        l_ti8 = measure_unrolled(lambda: [(
            _int32_packed_fused_sk_vtok_stage1_kernel[(b * h_kv * sp,)](
                q_simt, sk_l[i], ki32_l[i], vi32_l[i], sv_l[i], mo3, ml3, ms3, q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                sk_l[i].stride(0), sk_l[i].stride(1), ki32_l[i].stride(0), ki32_l[i].stride(1), ki32_l[i].stride(2), ki32_l[i].stride(3),
                vi32_l[i].stride(0), vi32_l[i].stride(1), vi32_l[i].stride(2), vi32_l[i].stride(3), sv_l[i].stride(0), sv_l[i].stride(1), sv_l[i].stride(2),
                mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4), ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3),
                s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_K=16, BLOCK_D32=32, num_warps=1, num_stages=1),
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo3, ml3, ms3, fo, mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        ) for i in range(n_bufs)], n_bufs)
        l_dp4a = measure_unrolled(lambda: [ext_full.launch_dp4a_gqa_attn(
            q_simt, sk_l[i], ki8_l[i], vi8_l[i], sv_l[i], q_i8_b, q_sc_b, mo3, ml3, ms3, fo, sp) for i in range(n_bufs)], n_bufs)

        for kn, lv in [("pytorch_sdpa_fp16", l_sdpa), ("padded_tc_fp16", l_tc), ("triton_simt_fp16", l_simt), ("triton_nohad_int8", l_ti8), ("cuda_dp4a_uint4", l_dp4a)]:
            print(f"  {kn:<18}: {lv:6.2f} us")
            cold_rows.append([gpu_name, b, sp, n_bufs, kn, round(lv, 2)])
        del kf_l, vf_l, ks_l, vs_l, ki8_l, vi8_l, ki32_l, vi32_l
        torch.cuda.empty_cache()

    s_io = io.StringIO()
    csv.writer(s_io).writerows([["gpu", "sm_arch", "rung", "idp", "shfl", "mufu_ex2", "fp_alu", "int_alu", "ldg", "bar_sync"]] + sass_rows)
    c_io = io.StringIO()
    csv.writer(c_io).writerows([["gpu", "batch", "splits", "n_bufs", "kernel", "cold_us"]] + cold_rows)
    return {"tag": f"sm{major}{minor}", "sass_csv": s_io.getvalue(), "cold_csv": c_io.getvalue(), "ncu_log": ncu_log, "r3_sass": r3_sass_snippet}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_diag.with_options(gpu=gpu).remote()
    os.makedirs("results/cross_arch", exist_ok=True)
    p = f"results/cross_arch/diag_{gpu.lower()}_{res['tag']}"
    with open(p + "_sass.csv", "w") as f: f.write(res["sass_csv"])
    with open(p + "_cold_baselines.csv", "w") as f: f.write(res["cold_csv"])
    with open(p + "_ncu.txt", "w") as f: f.write(res["ncu_log"])
    with open(p + "_r3_sass.txt", "w") as f: f.write(res["r3_sass"])
    print(f"saved {p}_*")
