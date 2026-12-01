import os
import modal

app = modal.App("final-phase2-suite")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)


@app.function(image=image, timeout=600)
def run_phase2():
    import sys, io, re, csv, math, shutil, subprocess
    import torch
    import triton
    import triton.language as tl
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load
    from torch.nn.attention import SDPBackend, sdpa_kernel

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    os.chdir("/root/repo")

    from src.simt_attn import _simt_split_kv_stage2_kernel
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

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)

    # query clocks and driver
    def query_sys():
        ns = shutil.which("nvidia-smi")
        dver, gclk, mclk = "unknown", "unknown", "unknown"
        if ns:
            try:
                r = subprocess.run([ns, "--query-gpu=driver_version,clocks.current.graphics,clocks.current.memory", "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, text=True, check=True).stdout.strip().split(",")
                dver, gclk, mclk = r[0].strip(), r[1].strip() + "MHz", r[2].strip() + "MHz"
            except Exception: pass
        return dver, gclk, mclk

    driver_ver, gfx_clk, mem_clk = query_sys()
    print(f"\nphase 2 benchmark suite on {gpu_name} (sm_{major}{minor})")
    print(f"driver={driver_ver} | cuda={torch.version.cuda} | clocks={gfx_clk}/{mem_clk} | l2={l2_mb:.1f} MB")

    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_orig = load(
        name=f"dp4a_p2orig_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_pipe = load(
        name=f"dp4a_p2pipe_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    has_fi = False
    try:
        import flashinfer
        has_fi = True
    except ImportError: pass
    print(f"flashinfer: {has_fi}")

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
    sm_scale = 1.0 / math.sqrt(d)
    csv_rows = []

    # 1. split re-sweep (item 4): orig vs reg_prefetch across splits (b=32 & cold b=1)
    print("\n1. split re-sweep: orig_dp4a vs reg_prefetch:")
    print(f"{'batch':<5} {'splits':<6} {'kernel':<16} | {'median (us)':<12} | {'p10 (us)':<10} | {'p90 (us)':<10}")

    for b, sp_list in [(32, [2, 4, 8, 16, 32, 64]), (1, [32, 64, 128, 256])]:
        one_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if b == 32 else min(20, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_mb)))

        torch.manual_seed(42)
        q = torch.randn((b, h_kv, 3, d), device="cuda", dtype=torch.float16)
        sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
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

            med_o, p10_o, p90_o = measure_stats(lambda sp=sp, mo=mo, ml=ml, ms=ms: [ext_orig.launch_dp4a_gqa_attn(
                q, sk, ki8_l[i], vi8_l[i], sv_l[i], qi8, qsc, mo, ml, ms, fo, sp) for i in range(n_bufs)], n_bufs)
            print(f"b={b:<2}   sp={sp:<3}   orig_dp4a        | {med_o:<12.2f} | {p10_o:<10.2f} | {p90_o:<10.2f}")
            csv_rows.append([gpu_name, b, sp, "orig_dp4a", round(med_o, 2), round(p10_o, 2), round(p90_o, 2)])

            def run_pref(sp=sp, mo=mo, ml=ml, ms=ms):
                for i in range(n_bufs):
                    ext_pipe.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8_l[i], vi8_l[i], sv_l[i], mo, ml, ms, sp)
                    _simt_split_kv_stage2_kernel[(b * h_q,)](
                        mo, ml, ms, fo, mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                        ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                        NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)

            med_p, p10_p, p90_p = measure_stats(run_pref, n_bufs)
            print(f"b={b:<2}   sp={sp:<3}   reg_prefetch     | {med_p:<12.2f} | {p10_p:<10.2f} | {p90_p:<10.2f}")
            csv_rows.append([gpu_name, b, sp, "reg_prefetch", round(med_p, 2), round(p10_p, 2), round(p90_p, 2)])

        del ki8_l, vi8_l, sv_l
        torch.cuda.empty_cache()

    # 2. b=1 cold gap decomposition (stage 1 alone vs full kernel for reg_prefetch at sp=64)
    print("\n2. b=1 cold gap decomposition (reg_prefetch at sp=64):")
    n_bufs = min(20, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / 16.0)))
    q_b1 = torch.randn((1, h_kv, 3, d), device="cuda", dtype=torch.float16)
    qi8_b1 = torch.randint(-128, 127, (1, h_kv, 3, d), device="cuda", dtype=torch.int8)
    qsc_b1 = torch.ones((1, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
    ki8_l = [torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
    vi8_l = [torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
    sv_l = [torch.ones((1, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
    mo_b1 = torch.empty((1, h_kv, 64, 3, d), device="cuda", dtype=torch.float32)
    ml_b1 = torch.empty((1, h_kv, 64, 3), device="cuda", dtype=torch.float32)
    ms_b1 = torch.empty((1, h_kv, 64, 3), device="cuda", dtype=torch.float32)
    fo_b1 = torch.empty((1, h_q, d), device="cuda", dtype=torch.float16)

    med_s1, p10_s1, p90_s1 = measure_stats(lambda: [ext_pipe.launch_dp4a_pipe_stage1(
        1, qi8_b1, qsc_b1, ki8_l[i], vi8_l[i], sv_l[i], mo_b1, ml_b1, ms_b1, 64) for i in range(n_bufs)], n_bufs)

    def run_full_b1():
        for i in range(n_bufs):
            ext_pipe.launch_dp4a_pipe_stage1(1, qi8_b1, qsc_b1, ki8_l[i], vi8_l[i], sv_l[i], mo_b1, ml_b1, ms_b1, 64)
            _simt_split_kv_stage2_kernel[(h_q,)](
                mo_b1, ml_b1, ms_b1, fo_b1, mo_b1.stride(0), mo_b1.stride(1), mo_b1.stride(2), mo_b1.stride(3), mo_b1.stride(4),
                ml_b1.stride(0), ml_b1.stride(1), ml_b1.stride(2), ml_b1.stride(3), fo_b1.stride(0), fo_b1.stride(1), fo_b1.stride(2),
                NUM_SPLITS=64, BLOCK_D=128, num_warps=2)

    med_full, p10_full, p90_full = measure_stats(run_full_b1, n_bufs)
    stage2_gap = med_full - med_s1
    print(f"  stage 1 alone (sp=64) : {med_s1:6.2f} us (p10={p10_s1:.2f}, p90={p90_s1:.2f})")
    print(f"  full kernel   (sp=64) : {med_full:6.2f} us (p10={p10_full:.2f}, p90={p90_full:.2f})")
    print(f"  stage 2 + launch gap  : {stage2_gap:6.2f} us")
    csv_rows.append([gpu_name, 1, 64, "reg_pref_stage1_alone", round(med_s1, 2), round(p10_s1, 2), round(p90_s1, 2)])
    csv_rows.append([gpu_name, 1, 64, "reg_pref_full_kernel", round(med_full, 2), round(p10_full, 2), round(p90_full, 2)])

    # 3. int8 load-only baseline & cold fp16 baselines (sdpa, flashinfer, padded tc) at b=1 and b=32
    print("\n3. cold baselines (load-only, sdpa, flashinfer, padded tc, fp16 simt prefetch):")
    for b in [1, 32]:
        one_mb = 2 * b * s * h_kv * d * 2 / (1024 * 1024)
        n_bufs = 1 if b == 32 else min(20, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_mb)))
        sp = 64 if b == 1 else 8
        st = math.ceil(s / sp)

        q_b = torch.randn((b, h_q, d), device="cuda", dtype=torch.float16)
        q_simt = q_b.view(b, h_kv, 3, d).contiguous()
        q_pad = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.float16)
        q_pad[:, :, :3, :] = q_simt
        q_sdpa = q_b.view(b, h_q, 1, d)

        # --- int8 load-only ---
        ki32_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8).view(torch.int32) for _ in range(n_bufs)]
        vi32_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8).view(torch.int32) for _ in range(n_bufs)]
        dummy_out = torch.empty((b * h_kv * sp,), device="cuda", dtype=torch.int32)

        med_ld, p10_ld, p90_ld = measure_stats(lambda: [_int8_loadonly_kernel[(b * h_kv * sp,)](
            ki32_l[i], vi32_l[i], dummy_out, ki32_l[i].stride(0), ki32_l[i].stride(1), ki32_l[i].stride(2), ki32_l[i].stride(3),
            vi32_l[i].stride(0), vi32_l[i].stride(1), vi32_l[i].stride(2), vi32_l[i].stride(3),
            s, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_K=16, BLOCK_D32=32) for i in range(n_bufs)], n_bufs)
        print(f"b={b:<2} int8_loadonly_sp{sp:<2}   | {med_ld:6.2f} us (p10={p10_ld:.2f}, p90={p90_ld:.2f})")
        csv_rows.append([gpu_name, b, sp, "int8_loadonly", round(med_ld, 2), round(p10_ld, 2), round(p90_ld, 2)])
        del ki32_l, vi32_l, dummy_out
        torch.cuda.empty_cache()

        # --- fp16 kv buffers ---
        kf_l = [torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16) for _ in range(n_bufs)]
        vf_l = [torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16) for _ in range(n_bufs)]
        ks_l = [x.transpose(1, 2).contiguous() for x in kf_l]
        vs_l = [x.transpose(1, 2).contiguous() for x in vf_l]

        # --- SDPA GQA backend diagnostic + expanded-KV comparison ---
        ks_exp = [x.repeat_interleave(3, dim=1).contiguous() for x in ks_l]
        vs_exp = [x.repeat_interleave(3, dim=1).contiguous() for x in vs_l]

        if b == 32:
            for lbl, args, kw in [
                ("enable_gqa=True", (q_sdpa, ks_l[0], vs_l[0]), {"enable_gqa": True}),
                ("expanded_heads",  (q_sdpa, ks_exp[0], vs_exp[0]), {}),
            ]:
                ok = []
                for bname, bk in [
                    ("flash", SDPBackend.FLASH_ATTENTION),
                    ("cudnn", SDPBackend.CUDNN_ATTENTION),
                    ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                    ("math", SDPBackend.MATH),
                ]:
                    try:
                        with sdpa_kernel([bk]):
                            F.scaled_dot_product_attention(*args, **kw)
                        ok.append(bname)
                    except Exception:
                        pass
                print(f"  [sdpa b={b} {lbl}] supported backends: {ok}")

        med_sd, p10_sd, p90_sd = measure_stats(
            lambda: [F.scaled_dot_product_attention(q_sdpa, ks_l[i], vs_l[i], enable_gqa=True) for i in range(n_bufs)],
            n_bufs,
        )
        print(f"b={b:<2} pytorch_sdpa_fp16     | {med_sd:6.2f} us (p10={p10_sd:.2f}, p90={p90_sd:.2f})")
        csv_rows.append([gpu_name, b, 0, "pytorch_sdpa_fp16", round(med_sd, 2), round(p10_sd, 2), round(p90_sd, 2)])

        med_sde, p10_sde, p90_sde = measure_stats(
            lambda: [F.scaled_dot_product_attention(q_sdpa, ks_exp[i], vs_exp[i]) for i in range(n_bufs)],
            n_bufs,
        )
        print(f"b={b:<2} pytorch_sdpa_exp_fp16 | {med_sde:6.2f} us (p10={p10_sde:.2f}, p90={p90_sde:.2f})")
        csv_rows.append([gpu_name, b, 0, "pytorch_sdpa_exp_fp16", round(med_sde, 2), round(p10_sde, 2), round(p90_sde, 2)])
        del ks_exp, vs_exp, ks_l, vs_l
        torch.cuda.empty_cache()

        # --- FlashInfer at B=1 and B=32 ---
        if has_fi:
            if b == 1:
                try:
                    q_fi = q_b[0]
                    med_fi, p10_fi, p90_fi = measure_stats(
                        lambda: [flashinfer.single_decode_with_kv_cache(q_fi, kf_l[i][0], vf_l[i][0], kv_layout="NHD") for i in range(n_bufs)],
                        n_bufs,
                    )
                    print(f"b={b:<2} flashinfer_fp16       | {med_fi:6.2f} us (p10={p10_fi:.2f}, p90={p90_fi:.2f})")
                    csv_rows.append([gpu_name, b, 0, "flashinfer_fp16", round(med_fi, 2), round(p10_fi, 2), round(p90_fi, 2)])
                except Exception as exc:
                    print(f"b={b:<2} flashinfer failed: {exc}")
            else:
                page_size = 16
                pages_per_seq = s // page_size
                total_pages = b * pages_per_seq
                paged_kv_l = [
                    torch.stack(
                        [
                            kf_l[i].view(b, pages_per_seq, page_size, h_kv, d),
                            vf_l[i].view(b, pages_per_seq, page_size, h_kv, d),
                        ],
                        dim=2,
                    ).reshape(total_pages, 2, page_size, h_kv, d).contiguous()
                    for i in range(n_bufs)
                ]
                fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
                kv_indptr = torch.arange(0, b + 1, device="cuda", dtype=torch.int32) * pages_per_seq
                kv_indices = torch.arange(0, total_pages, device="cuda", dtype=torch.int32)
                kv_last_page = torch.full((b,), page_size, device="cuda", dtype=torch.int32)

                for use_tc, tag_fi in [(False, "flashinfer_fp16_simt"), (True, "flashinfer_fp16_tc")]:
                    try:
                        fi_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                            fi_ws,
                            "NHD",
                            use_cuda_graph=True,
                            use_tensor_cores=use_tc,
                            paged_kv_indptr_buffer=kv_indptr,
                            paged_kv_indices_buffer=kv_indices,
                            paged_kv_last_page_len_buffer=kv_last_page,
                        )
                        fi_w.plan(
                            kv_indptr, kv_indices, kv_last_page,
                            h_q, h_kv, d, page_size,
                            pos_encoding_mode="NONE",
                            q_data_type=torch.float16,
                            kv_data_type=torch.float16,
                        )
                        med_fi, p10_fi, p90_fi = measure_stats(
                            lambda fi_w=fi_w: [fi_w.run(q_b, paged_kv_l[i]) for i in range(n_bufs)],
                            n_bufs,
                        )
                        print(f"b={b:<2} {tag_fi:<21} | {med_fi:6.2f} us (p10={p10_fi:.2f}, p90={p90_fi:.2f})")
                        csv_rows.append([gpu_name, b, 0, tag_fi, round(med_fi, 2), round(p10_fi, 2), round(p90_fi, 2)])
                    except Exception as exc:
                        print(f"b={b:<2} {tag_fi} failed: {exc}")
                del paged_kv_l, fi_ws
                torch.cuda.empty_cache()

        # --- Padded TC & FP16 SIMT prefetch ---
        mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
        ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
        mo3 = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
        ml3 = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        ms3 = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        def run_tc():
            for i in range(n_bufs):
                _padded_tensorcore_stage1_kernel[(b * h_kv * sp,)](
                    q_pad, kf_l[i], vf_l[i], mo16, ml16, q_pad.stride(0), q_pad.stride(1), q_pad.stride(2), q_pad.stride(3),
                    kf_l[i].stride(0), kf_l[i].stride(1), kf_l[i].stride(2), kf_l[i].stride(3), vf_l[i].stride(0), vf_l[i].stride(1), vf_l[i].stride(2), vf_l[i].stride(3),
                    mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4), ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                    s, sm_scale, NUM_SPLITS=sp, SPLIT_TOKENS=st, BLOCK_G=16, BLOCK_K=32, BLOCK_D=128, num_warps=4, num_stages=2)
                _padded_stage2_kernel[(b * h_q,)](
                    mo16, ml16, fo, mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        med_tc, p10_tc, p90_tc = measure_stats(run_tc, n_bufs)
        print(f"b={b:<2} padded_tc_fp16        | {med_tc:6.2f} us (p10={p10_tc:.2f}, p90={p90_tc:.2f})")
        csv_rows.append([gpu_name, b, sp, "padded_tc_fp16", round(med_tc, 2), round(p10_tc, 2), round(p90_tc, 2)])

        def run_fp16_pref():
            for i in range(n_bufs):
                ext_pipe.launch_fp16_pipe_stage1(q_simt, kf_l[i], vf_l[i], mo3, ml3, ms3, sp, sm_scale)
                _simt_split_kv_stage2_kernel[(b * h_q,)](
                    mo3, ml3, ms3, fo, mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
                    ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2)
        med_fpref, p10_fpref, p90_fpref = measure_stats(run_fp16_pref, n_bufs)
        print(f"b={b:<2} fp16_simt_prefetch    | {med_fpref:6.2f} us (p10={p10_fpref:.2f}, p90={p90_fpref:.2f})")
        csv_rows.append([gpu_name, b, sp, "fp16_simt_prefetch", round(med_fpref, 2), round(p10_fpref, 2), round(p90_fpref, 2)])

        del kf_l, vf_l, q_b, q_simt, q_pad, q_sdpa, mo16, ml16, mo3, ml3, ms3, fo
        torch.cuda.empty_cache()

    # 4. free ncu metrics for orig vs reg_prefetch at b=32, sp=8
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        hp = "/tmp/run_p2_ncu.py"
        with open(hp, "w") as hf:
            hf.write(f"""
import torch
from torch.utils.cpp_extension import load
ext_o = load(name="dp4a_p2orig_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
ext_p = load(name="dp4a_p2pipe_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
b, s, h_kv, d, sp = 32, 8192, 8, 128, 8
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
fo = torch.empty((b, 24, d), device="cuda", dtype=torch.float16)
ext_o.launch_dp4a_gqa_attn(q, sk, ki8, vi8, sv, qi8, qsc, mo, ml, ms, fo, sp)
ext_p.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
torch.cuda.synchronize()
""")
        metrics = "launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__issue_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
        nres = subprocess.run([ncu_bin, "--clock-control", "none", "--target-processes", "all", "-k", "regex:(dp4a_split_kv_stage1_kernel|dp4a_reg_prefetch_stage1_kernel)", "--metrics", metrics, sys.executable, hp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        ncu_log = nres.stdout
        print("\nncu metrics (orig vs reg_prefetch at b=32, sp=8):")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "batch", "splits", "kernel", "median_us", "p10_us", "p90_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_phase2.with_options(gpu=gpu).remote()
    gpu_dir = f"{gpu.strip().lower().replace(':', '_')}_{res['tag']}"  # a100_sm80, h100_sm90, b200_sm100
    out_dir = os.path.join("results", "cross_arch", gpu_dir)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"final_phase2_{gpu_dir}")
    with open(p + ".csv", "w") as f: f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f: f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")
