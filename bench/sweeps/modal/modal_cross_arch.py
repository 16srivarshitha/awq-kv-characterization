import os
import modal

app = modal.App("gqa-decode-cross-arch")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "triton", "ninja", "matplotlib", "numpy")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=600)
def run_on_gpu():
    import sys, io, re, csv, math, shutil, tempfile, subprocess
    import torch
    import triton
    import triton.language as tl
    import torch.nn.functional as F
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    os.chdir("/root/repo")

    from src.simt_attn import _simt_split_kv_stage1_kernel, _simt_split_kv_stage2_kernel
    from src.scale_free_int8_attn import _int32_packed_fused_sk_vtok_stage1_kernel
    from bench.benchmarks.bench_nohad_write_and_read import _fp16_kv_write_kernel, _quantize_kv_write_kernel, measure_graph
    from bench.profiling.step0_timing_diag import _padded_tensorcore_stage1_kernel, _padded_stage2_kernel

    @triton.jit
    def _int8_loadonly_kernel(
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

    def measure_unrolled_cold(fn_unrolled, n_bufs, iters=60):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                fn_unrolled()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn_unrolled()
        torch.cuda.current_stream().wait_stream(st)
        for _ in range(15):
            g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        lat = (e0.elapsed_time(e1) / (iters * float(n_bufs))) * 1000.0
        del g
        return lat

    def get_cubin_stats(cobj):
        regs = getattr(cobj, "n_regs", -1)
        cubin = cobj.asm.get("cubin", None) if hasattr(cobj, "asm") else None
        if not cubin:
            return regs, 0, 0
        cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
        with tempfile.NamedTemporaryFile("wb", suffix=".cubin", delete=False) as fp:
            fp.write(cubin)
            cp = fp.name
        try:
            r = subprocess.run([cuobjdump, "-sass", cp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            sass = r.stdout
            ldgsts = len(re.findall(r"\bLDGSTS\b|CP\.ASYNC|UTMALDG", sass))
            bars = len(re.findall(r"\bBAR\.SYNC\b", sass))
            return regs, ldgsts, bars
        finally:
            if os.path.exists(cp):
                os.remove(cp)

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)
    raw_tag = gpu_name.lower().replace("nvidia", "").replace("geforce", "").replace("tesla", "").strip()
    gpu_tag = "_".join(raw_tag.split())[:24] + f"_sm{major}{minor}"

    # 1 gb read bandwidth calibration
    buf = torch.empty((256 * 1024 * 1024,), device="cuda", dtype=torch.float32)
    dst = torch.empty((1,), device="cuda", dtype=torch.float32)
    for _ in range(5):
        torch.sum(buf, dim=0, keepdim=True, out=dst)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        torch.sum(buf, dim=0, keepdim=True, out=dst)
    e1.record()
    torch.cuda.synchronize()
    calib_bw_gbs = (buf.numel() * 4 / ((e0.elapsed_time(e1) / 20.0) * 1e-3)) / 1e9
    del buf, dst
    torch.cuda.empty_cache()

    print(f"gpu: {gpu_name} | sm_{major}{minor} | sms: {props.multi_processor_count} | l2: {l2_mb:.1f} mb | bw: {calib_bw_gbs:.1f} gb/s")

    has_flashinfer = False
    try:
        import flashinfer
        has_flashinfer = True
    except ImportError:
        pass
    print(f"flashinfer available: {has_flashinfer}")

    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout
    target_sm = f"sm_{major}{minor}"
    if target_sm in nvcc_codes:
        arch_flag = f"-arch={target_sm}"
    else:
        arch_flag = "-arch=sm_90"
        for cand in ["sm_120", "sm_100", "sm_90", "sm_89", "sm_86", "sm_80", "sm_75"]:
            if cand in nvcc_codes:
                comp = cand.replace("sm_", "compute_")
                arch_flag = f"-gencode=arch={comp},code=[{cand},{comp}]"
                break
    print(f"compiling dp4a kernels with {arch_flag}...")

    dp4a_ext = load(
        name=f"dp4a_gqa_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    def bench_cold_small(b, s):
        dev = "cuda:0"
        h_q, h_kv, d = 24, 8, 128
        sm_scale = 1.0 / math.sqrt(d)
        one_fp16_mb = 2 * b * s * h_kv * d * 2 / (1024 * 1024)
        # cycle enough buffers to exceed 2x l2 cache
        n_bufs = max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_fp16_mb))
        n_bufs = min(n_bufs, 16)

        torch.manual_seed(7)
        q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
        q_simt = q.view(b, h_kv, 3, d).contiguous()
        q_pad = torch.zeros((b, h_kv, 16, d), device=dev, dtype=torch.float16)
        q_pad[:, :, :3, :] = q_simt
        q_sdpa = q.view(b, h_q, 1, d)
        q_i8_b = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8)
        q_sc_b = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)

        kf_l = [torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16) for _ in range(n_bufs)]
        vf_l = [torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16) for _ in range(n_bufs)]
        ks_l = [x.transpose(1, 2).contiguous() for x in kf_l]
        vs_l = [x.transpose(1, 2).contiguous() for x in vf_l]

        ki8_l, vi8_l, ki32_l, vi32_l, sv_l, sk_l = [], [], [], [], [], []
        for i in range(n_bufs):
            sk = (kf_l[i].abs().amax(dim=(0, 1)) / 127.0).float().contiguous()
            ki8 = torch.clamp(torch.round(kf_l[i] / sk.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
            sv = (vf_l[i].abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
            vi8 = torch.clamp(torch.round(vf_l[i] / sv.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
            ki8_l.append(ki8); vi8_l.append(vi8)
            ki32_l.append(ki8.view(torch.int32)); vi32_l.append(vi8.view(torch.int32))
            sv_l.append(sv); sk_l.append(sk)

        sp = 64 if b == 1 else 16
        st = math.ceil(s / sp)
        mo16 = torch.empty((b, h_kv, sp, 16, d), device=dev, dtype=torch.float32)
        ml16 = torch.empty((b, h_kv, sp, 16), device=dev, dtype=torch.float32)
        mo3 = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32)
        ml3 = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
        ms3 = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)
        dummy_out = torch.empty((b * h_kv * 64,), device=dev, dtype=torch.int32)

        l_i8_load = measure_unrolled_cold(lambda: [_int8_loadonly_kernel[(b * h_kv * sp,)](
            ki32_l[i], vi32_l[i], dummy_out, ki32_l[i].stride(0), ki32_l[i].stride(1), ki32_l[i].stride(2), ki32_l[i].stride(3),
            vi32_l[i].stride(0), vi32_l[i].stride(1), vi32_l[i].stride(2), vi32_l[i].stride(3),
            s, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_K=16, BLOCK_D32=32, num_warps=1) for i in range(n_bufs)], n_bufs)

        l_sdpa = measure_unrolled_cold(lambda: [F.scaled_dot_product_attention(q_sdpa, ks_l[i], vs_l[i], enable_gqa=True) for i in range(n_bufs)], n_bufs)

        def u_tc():
            for i in range(n_bufs):
                _padded_tensorcore_stage1_kernel[(b * h_kv * sp,)](
                    q_pad, kf_l[i], vf_l[i], mo16, ml16,
                    q_pad.stride(0), q_pad.stride(1), q_pad.stride(2), q_pad.stride(3),
                    kf_l[i].stride(0), kf_l[i].stride(1), kf_l[i].stride(2), kf_l[i].stride(3),
                    vf_l[i].stride(0), vf_l[i].stride(1), vf_l[i].stride(2), vf_l[i].stride(3),
                    mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                    s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_G=16, BLOCK_K=32, BLOCK_D=128, num_warps=4, num_stages=2)
                _padded_stage2_kernel[(b * h_q,)](
                    mo16, ml16, fo, mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        l_tc = measure_unrolled_cold(u_tc, n_bufs)

        def u_simt():
            for i in range(n_bufs):
                _simt_split_kv_stage1_kernel[(b * h_kv * sp,)](
                    q_simt, kf_l[i], vf_l[i], mo3, ml3, ms3,
                    q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                    kf_l[i].stride(0), kf_l[i].stride(1), kf_l[i].stride(2), kf_l[i].stride(3),
                    vf_l[i].stride(0), vf_l[i].stride(1), vf_l[i].stride(2), vf_l[i].stride(3),
                    mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                    ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3),
                    s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_K=16, BLOCK_D=128, num_warps=1, num_stages=1)
                _simt_split_kv_stage2_kernel[(b * h_q,)](
                    mo3, ml3, ms3, fo, mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                    ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        l_simt = measure_unrolled_cold(u_simt, n_bufs)

        def u_ti8():
            for i in range(n_bufs):
                _int32_packed_fused_sk_vtok_stage1_kernel[(b * h_kv * sp,)](
                    q_simt, sk_l[i], ki32_l[i], vi32_l[i], sv_l[i], mo3, ml3, ms3,
                    q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                    sk_l[i].stride(0), sk_l[i].stride(1),
                    ki32_l[i].stride(0), ki32_l[i].stride(1), ki32_l[i].stride(2), ki32_l[i].stride(3),
                    vi32_l[i].stride(0), vi32_l[i].stride(1), vi32_l[i].stride(2), vi32_l[i].stride(3),
                    sv_l[i].stride(0), sv_l[i].stride(1), sv_l[i].stride(2),
                    mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                    ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3),
                    s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_K=16, BLOCK_D32=32, num_warps=1, num_stages=1)
                _simt_split_kv_stage2_kernel[(b * h_q,)](
                    mo3, ml3, ms3, fo, mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                    ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        l_ti8 = measure_unrolled_cold(u_ti8, n_bufs)

        l_dp4a = measure_unrolled_cold(lambda: [dp4a_ext.launch_dp4a_gqa_attn(
            q_simt, sk_l[i], ki8_l[i], vi8_l[i], sv_l[i], q_i8_b, q_sc_b, mo3, ml3, ms3, fo, sp) for i in range(n_bufs)], n_bufs)

        print(f"\ncold-l2 results on {gpu_name} (b={b}, s={s}, n_bufs={n_bufs}, total={n_bufs*one_fp16_mb:.0f} mb):")
        print(f"  int8_loadonly     : {l_i8_load:7.2f} us")
        print(f"  padded_tc_fp16    : {l_tc:7.2f} us (sp={sp})")
        print(f"  pytorch_sdpa_fp16 : {l_sdpa:7.2f} us")
        print(f"  triton_simt_fp16  : {l_simt:7.2f} us (sp={sp})")
        print(f"  triton_nohad_int8 : {l_ti8:7.2f} us (sp={sp})")
        print(f"  cuda_dp4a_uint4   : {l_dp4a:7.2f} us (sp={sp})")

        res_rows = [
            (b, s, "cold_int8_loadonly", 0, l_i8_load, l_i8_load),
            (b, s, "cold_padded_tc_fp16", sp, l_tc, l_tc),
            (b, s, "cold_pytorch_sdpa", 0, l_sdpa, l_sdpa),
            (b, s, "cold_triton_simt_fp16", sp, l_simt, l_simt),
            (b, s, "cold_triton_nohad_int8", sp, l_ti8, l_ti8),
            (b, s, "cold_cuda_dp4a_uint4", sp, l_dp4a, l_dp4a),
        ]
        del kf_l, vf_l, ks_l, vs_l, ki8_l, vi8_l, ki32_l, vi32_l
        torch.cuda.empty_cache()
        return res_rows

    def bench_b32(b=32, s=8192, iters=30):
        dev = "cuda:0"
        h_q, h_kv, d = 24, 8, 128
        sm_scale = 1.0 / math.sqrt(d)
        torch.manual_seed(7)
        q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
        kf = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
        vf = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
        sk = (kf.abs().amax(dim=(0, 1)) / 127.0).float().contiguous()
        ki8 = torch.clamp(torch.round(kf / sk.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
        sv = (vf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
        vi8 = torch.clamp(torch.round(vf / sv.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
        ki32, vi32 = ki8.view(torch.int32), vi8.view(torch.int32)

        q_simt = q.view(b, h_kv, 3, d).contiguous()
        q_pad = torch.zeros((b, h_kv, 16, d), device=dev, dtype=torch.float16)
        q_pad[:, :, :3, :] = q_simt
        q_sdpa = q.view(b, h_q, 1, d)
        ks, vs = kf.transpose(1, 2).contiguous(), vf.transpose(1, 2).contiguous()
        qi8_b = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8)
        qsc_b = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)

        mo16 = torch.empty((b, h_kv, 8, 16, d), device=dev, dtype=torch.float32)
        ml16 = torch.empty((b, h_kv, 8, 16), device=dev, dtype=torch.float32)
        mo3 = torch.empty((b, h_kv, 8, 3, d), device=dev, dtype=torch.float32)
        ml3 = torch.empty((b, h_kv, 8, 3), device=dev, dtype=torch.float32)
        ms3 = torch.empty((b, h_kv, 8, 3), device=dev, dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device=dev, dtype=torch.float16)
        dummy_out = torch.empty((b * h_kv * 64,), device=dev, dtype=torch.int32)

        sp_ld = 8
        l_i8_load = measure_graph(lambda: _int8_loadonly_kernel[(b * h_kv * sp_ld,)](
            ki32, vi32, dummy_out, ki32.stride(0), ki32.stride(1), ki32.stride(2), ki32.stride(3),
            vi32.stride(0), vi32.stride(1), vi32.stride(2), vi32.stride(3),
            s, NUM_SPLITS=sp_ld, SPLIT_TOKENS=math.ceil(s / sp_ld), BLOCK_K=16, BLOCK_D32=32, num_warps=1), iters)
        l_sdpa = measure_graph(lambda: F.scaled_dot_product_attention(q_sdpa, ks, vs, enable_gqa=True), iters)

        rows = [(b, s, "int8_loadonly", 0, l_i8_load, l_i8_load), (b, s, "pytorch_sdpa_fp16", 0, l_sdpa, l_sdpa)]
        for sp in [2, 4, 8]:
            st = math.ceil(s / sp)
            l_tc = measure_graph(lambda sp=sp, st=st: (
                _padded_tensorcore_stage1_kernel[(b * h_kv * sp,)](
                    q_pad, kf, vf, mo16, ml16, q_pad.stride(0), q_pad.stride(1), q_pad.stride(2), q_pad.stride(3),
                    kf.stride(0), kf.stride(1), kf.stride(2), kf.stride(3), vf.stride(0), vf.stride(1), vf.stride(2), vf.stride(3),
                    mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                    s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_G=16, BLOCK_K=32, BLOCK_D=128, num_warps=4, num_stages=2),
                _padded_stage2_kernel[(b * h_q,)](
                    mo16, ml16, fo, mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
            ), iters)
            l_simt = measure_graph(lambda sp=sp, st=st: (
                _simt_split_kv_stage1_kernel[(b * h_kv * sp,)](
                    q_simt, kf, vf, mo3, ml3, ms3, q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                    kf.stride(0), kf.stride(1), kf.stride(2), kf.stride(3), vf.stride(0), vf.stride(1), vf.stride(2), vf.stride(3),
                    mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                    ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3),
                    s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_K=16, BLOCK_D=128, num_warps=1, num_stages=1),
                _simt_split_kv_stage2_kernel[(b * h_q,)](
                    mo3, ml3, ms3, fo, mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                    ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
            ), iters)
            mo_d, ml_d, ms_d = mo3[:, :, :sp, :, :].contiguous(), ml3[:, :, :sp, :].contiguous(), ms3[:, :, :sp, :].contiguous()
            l_dp4a = measure_graph(lambda sp=sp, md=mo_d, ld=ml_d, sd=ms_d: dp4a_ext.launch_dp4a_gqa_attn(
                q_simt, sk, ki8, vi8, sv, qi8_b, qsc_b, md, ld, sd, fo, sp), iters)
            rows.extend([(b, s, "padded_tc_fp16", sp, l_tc, l_tc), (b, s, "triton_simt_fp16", sp, l_simt, l_simt), (b, s, "cuda_dp4a_uint4", sp, l_dp4a, l_dp4a)])

        print(f"\nb=32 dram-bound results on {gpu_name}:")
        for _, _, kn, sp, rl, _ in rows:
            print(f"  {kn:<20} sp={sp:<2} | read={rl:7.2f} us")
        return rows

    all_res = bench_cold_small(1, 8192) + bench_cold_small(4, 8192) + bench_b32(32, 8192)

    # cp.async cubin sass check (padded_tc vs simt vs int8)
    s, h_q, h_kv, d = 8192, 24, 8, 128
    sm_scale = 1.0 / math.sqrt(d)
    q_s = torch.randn((1, h_kv, 3, d), device="cuda", dtype=torch.float16)
    q_p = torch.zeros((1, h_kv, 16, d), device="cuda", dtype=torch.float16); q_p[:, :, :3, :] = q_s
    kf = torch.randn((1, s, h_kv, d), device="cuda", dtype=torch.float16)
    vf = torch.randn((1, s, h_kv, d), device="cuda", dtype=torch.float16)
    sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
    ki32 = torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8).view(torch.int32)
    vi32 = torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8).view(torch.int32)
    svt = torch.ones((1, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
    mo = torch.empty((1, h_kv, 64, 16, d), device="cuda", dtype=torch.float32)
    ml = torch.empty((1, h_kv, 64, 16), device="cuda", dtype=torch.float32)
    ms = torch.empty((1, h_kv, 64, 16), device="cuda", dtype=torch.float32)

    cp_rows = []
    print(f"\ncp.async cubin sass check on {gpu_name}:")
    for mode in ["padded_tc", "fp16_simt", "int8_simt"]:
        for nstg in [1, 2, 3]:
            def run_stg(mode=mode, nstg=nstg):
                if mode == "padded_tc":
                    return _padded_tensorcore_stage1_kernel[(h_kv * 64,)](
                        q_p, kf, vf, mo, ml, q_p.stride(0), q_p.stride(1), q_p.stride(2), q_p.stride(3),
                        kf.stride(0), kf.stride(1), kf.stride(2), kf.stride(3), vf.stride(0), vf.stride(1), vf.stride(2), vf.stride(3),
                        mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4), ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                        s, sm_scale, NUM_SPLITS=64, SPLIT_TOKENS=128, BLOCK_G=16, BLOCK_K=32, BLOCK_D=128, num_warps=4, num_stages=nstg)
                elif mode == "fp16_simt":
                    return _simt_split_kv_stage1_kernel[(h_kv * 64,)](
                        q_s, kf, vf, mo, ml, ms, q_s.stride(0), q_s.stride(1), q_s.stride(2), q_s.stride(3),
                        kf.stride(0), kf.stride(1), kf.stride(2), kf.stride(3), vf.stride(0), vf.stride(1), vf.stride(2), vf.stride(3),
                        mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4), ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                        s, sm_scale, NUM_SPLITS=64, SPLIT_TOKENS=128, BLOCK_K=16, BLOCK_D=128, num_warps=1, num_stages=nstg)
                else:
                    return _int32_packed_fused_sk_vtok_stage1_kernel[(h_kv * 64,)](
                        q_s, sk, ki32, vi32, svt, mo, ml, ms, q_s.stride(0), q_s.stride(1), q_s.stride(2), q_s.stride(3),
                        sk.stride(0), sk.stride(1), ki32.stride(0), ki32.stride(1), ki32.stride(2), ki32.stride(3),
                        vi32.stride(0), vi32.stride(1), vi32.stride(2), vi32.stride(3), svt.stride(0), svt.stride(1), svt.stride(2),
                        mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4), ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
                        s, sm_scale, NUM_SPLITS=64, SPLIT_TOKENS=128, BLOCK_K=16, BLOCK_D32=32, num_warps=1, num_stages=nstg)
            cobj = run_stg()
            torch.cuda.synchronize()
            regs, ldgsts, bars = get_cubin_stats(cobj)
            lat = measure_graph(run_stg, iters=120)
            cp_rows.append([gpu_name, f"sm_{major}{minor}", mode, 64, nstg, regs, ldgsts, bars, round(lat, 2)])
            print(f"  {mode:<10} stages={nstg} | regs={regs:<3} | ldgsts={ldgsts:<3} | bar={bars:<3} | stage1={lat:6.2f} us")

    b_io = io.StringIO()
    csv.writer(b_io).writerows([["gpu", "sm_arch", "sms", "l2_mb", "calib_bw_gbs", "batch", "seq_len", "kernel", "splits", "read_us", "write_read_us"]] + [
        [gpu_name, f"sm_{major}{minor}", props.multi_processor_count, round(l2_mb, 1), round(calib_bw_gbs, 1), b_v, s_v, kn, sp_v, round(r_u, 2), round(wr_u, 2)]
        for b_v, s_v, kn, sp_v, r_u, wr_u in all_res
    ])
    c_io = io.StringIO()
    csv.writer(c_io).writerows([["gpu", "sm_arch", "mode", "splits", "num_stages", "regs", "ldgsts_ops", "bar_ops", "stage1_us"]] + cp_rows)
    return {"gpu_tag": gpu_tag, "bench_csv": b_io.getvalue(), "cp_csv": c_io.getvalue()}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    print(f"launching modal fixed study on {gpu}...")
    res = run_on_gpu.with_options(gpu=gpu).remote()
    out_dir = os.path.join("results", "cross_arch")
    os.makedirs(out_dir, exist_ok=True)
    tag = res["gpu_tag"]
    with open(os.path.join(out_dir, f"{tag}_cold_benchmarks.csv"), "w") as f:
        f.write(res["bench_csv"])
    with open(os.path.join(out_dir, f"{tag}_cp_async_fixed.csv"), "w") as f:
        f.write(res["cp_csv"])
    print(f"saved results under results/cross_arch/{tag}_*")
