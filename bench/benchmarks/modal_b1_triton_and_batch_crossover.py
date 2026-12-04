import os
import modal

app = modal.App("b1-triton-and-batch-crossover")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "triton", "ninja", "numpy")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)

TRITON_CODE = '''
import torch
import triton
import triton.language as tl


@triton.jit
def _int8_tc_fp16pv_stage1(
    Q_pad_ptr, Q_scale_pad_ptr,
    K_i8_ptr, V_i8_ptr, Sv_ptr,
    Mid_Out_ptr, Mid_Lse_ptr, Mid_Sum_ptr,
    stride_qb, stride_qhkv, stride_qg, stride_qd,
    stride_qsb, stride_qshkv, stride_qsg,
    stride_kb, stride_ks, stride_khkv, stride_kd,
    stride_vb, stride_vs, stride_vhkv, stride_vd,
    stride_svb, stride_svs, stride_svhkv,
    stride_ob, stride_ohkv, stride_osplit, stride_og, stride_od,
    stride_sb, stride_shkv, stride_ssplit, stride_sg,
    seq_len,
    NUM_SPLITS: tl.constexpr, SPLIT_TOKENS: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    split_idx = pid % NUM_SPLITS
    rem = pid // NUM_SPLITS
    h_kv = rem % 8
    b = rem // 8

    tok_start = split_idx * SPLIT_TOKENS
    tok_end = tl.minimum(tok_start + SPLIT_TOKENS, seq_len)

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, BLOCK_D)

    q_i8 = tl.load(Q_pad_ptr + b * stride_qb + h_kv * stride_qhkv + g_offs[:, None] * stride_qg + d_offs[None, :] * stride_qd)
    qs = tl.load(Q_scale_pad_ptr + b * stride_qsb + h_kv * stride_qshkv + g_offs * stride_qsg)

    m_acc = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_acc = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    for t_base in range(tok_start, tok_end, BLOCK_K):
        tok_idx = t_base + tl.arange(0, BLOCK_K)
        mask = tok_idx < tok_end

        k_i8 = tl.load(K_i8_ptr + b * stride_kb + tok_idx[:, None] * stride_ks + h_kv * stride_khkv + d_offs[None, :] * stride_kd, mask=mask[:, None], other=0)
        qk = tl.dot(q_i8, tl.trans(k_i8), out_dtype=tl.int32).to(tl.float32) * qs[:, None]
        qk = tl.where(mask[None, :], qk, -float("inf"))

        v_i8 = tl.load(V_i8_ptr + b * stride_vb + tok_idx[:, None] * stride_vs + h_kv * stride_vhkv + d_offs[None, :] * stride_vd, mask=mask[:, None], other=0)
        sv = tl.load(Sv_ptr + b * stride_svb + tok_idx * stride_svs + h_kv * stride_svhkv, mask=mask, other=0.0).to(tl.float32)

        chunk_m = tl.max(qk, axis=1)
        new_m = tl.maximum(m_acc, chunk_m)
        alpha = tl.exp(m_acc - new_m)
        p = tl.where(mask[None, :], tl.exp(qk - new_m[:, None]), 0.0)

        l_acc = l_acc * alpha + tl.sum(p, axis=1)
        m_acc = new_m
        acc = acc * alpha[:, None]

        p_scaled = (p * sv[None, :]).to(tl.float16)
        acc = tl.dot(p_scaled, v_i8.to(tl.float16), acc)

    tl.store(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + split_idx * stride_osplit + g_offs[:, None] * stride_og + d_offs[None, :] * stride_od, acc)
    tl.store(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, m_acc)
    tl.store(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, l_acc)


@triton.jit
def _int8_tc_int8pv_stage1(
    Q_pad_ptr, Q_scale_pad_ptr,
    K_i8_ptr, V_i8_ptr, Sv_ptr,
    Mid_Out_ptr, Mid_Lse_ptr, Mid_Sum_ptr,
    stride_qb, stride_qhkv, stride_qg, stride_qd,
    stride_qsb, stride_qshkv, stride_qsg,
    stride_kb, stride_ks, stride_khkv, stride_kd,
    stride_vb, stride_vs, stride_vhkv, stride_vd,
    stride_svb, stride_svs, stride_svhkv,
    stride_ob, stride_ohkv, stride_osplit, stride_og, stride_od,
    stride_sb, stride_shkv, stride_ssplit, stride_sg,
    seq_len,
    NUM_SPLITS: tl.constexpr, SPLIT_TOKENS: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    split_idx = pid % NUM_SPLITS
    rem = pid // NUM_SPLITS
    h_kv = rem % 8
    b = rem // 8

    tok_start = split_idx * SPLIT_TOKENS
    tok_end = tl.minimum(tok_start + SPLIT_TOKENS, seq_len)

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, BLOCK_D)

    q_i8 = tl.load(Q_pad_ptr + b * stride_qb + h_kv * stride_qhkv + g_offs[:, None] * stride_qg + d_offs[None, :] * stride_qd)
    qs = tl.load(Q_scale_pad_ptr + b * stride_qsb + h_kv * stride_qshkv + g_offs * stride_qsg)

    m_acc = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_acc = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    for t_base in range(tok_start, tok_end, BLOCK_K):
        tok_idx = t_base + tl.arange(0, BLOCK_K)
        mask = tok_idx < tok_end

        k_i8 = tl.load(K_i8_ptr + b * stride_kb + tok_idx[:, None] * stride_ks + h_kv * stride_khkv + d_offs[None, :] * stride_kd, mask=mask[:, None], other=0)
        qk = tl.dot(q_i8, tl.trans(k_i8), out_dtype=tl.int32).to(tl.float32) * qs[:, None]
        qk = tl.where(mask[None, :], qk, -float("inf"))

        v_i8 = tl.load(V_i8_ptr + b * stride_vb + tok_idx[:, None] * stride_vs + h_kv * stride_vhkv + d_offs[None, :] * stride_vd, mask=mask[:, None], other=0)
        sv = tl.load(Sv_ptr + b * stride_svb + tok_idx * stride_svs + h_kv * stride_svhkv, mask=mask, other=0.0).to(tl.float32)

        chunk_m = tl.max(qk, axis=1)
        new_m = tl.maximum(m_acc, chunk_m)
        alpha = tl.exp(m_acc - new_m)
        p = tl.where(mask[None, :], tl.exp(qk - new_m[:, None]), 0.0)

        l_acc = l_acc * alpha + tl.sum(p, axis=1)
        m_acc = new_m

        p_sv = p * sv[None, :]
        p_sc = tl.maximum(tl.max(p_sv, axis=1), 1e-12) / 127.0
        p_i8 = tl.minimum(tl.floor(p_sv / p_sc[:, None] + 0.5), 127.0).to(tl.int8)
        pv_i32 = tl.dot(p_i8, v_i8, out_dtype=tl.int32)
        acc = acc * alpha[:, None] + pv_i32.to(tl.float32) * p_sc[:, None]

    tl.store(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + split_idx * stride_osplit + g_offs[:, None] * stride_og + d_offs[None, :] * stride_od, acc)
    tl.store(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, m_acc)
    tl.store(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, l_acc)
'''


@app.function(image=image, timeout=600)
def run_check():
    import sys, io, csv, math, subprocess
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    with open("/tmp/triton_b1_mod.py", "w") as f:
        f.write(TRITON_CODE)
    sys.path.insert(0, "/tmp")

    from src.simt_attn import _simt_split_kv_stage2_kernel
    from triton_b1_mod import _int8_tc_fp16pv_stage1, _int8_tc_int8pv_stage1

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_pipe = load(
        name=f"dp4a_xover_sm{major}{minor}",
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

    print(f"\nb=1 triton tl.dot check & batch crossover on {gpu_name} (sm_{major}{minor}, l2={l2_mb:.1f} MB)")
    print("pre-registered b200 b=1 rule:")
    print("  if triton tl.dot < 28.81 us at b=1 on b200 -> simt instruction count hurts b=1 (option 2 applies to b=1 too)")
    print("  if triton tl.dot >= 28.81 us at b=1 on b200 -> b=1 cost is fixed launch/split/tiny-set latency; tensor cores do not help b=1\n")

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

    # 1. triton tl.dot at cold-l2 b=1
    print("1. cold-l2 b=1 triton tl.dot sweep:")
    print(f"{'pv':<7} {'sp':<4} {'bk':<4} {'nw':<3} {'st':<3} | {'s1+s2 med':<10} {'p10':<8} {'p90':<8} | {'s1 alone'}")

    one_mb_b1 = 2 * 1 * s * h_kv * d / (1024 * 1024)
    n_bufs_b1 = min(24, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_mb_b1)))
    qp = torch.zeros((1, h_kv, 16, d), device="cuda", dtype=torch.int8)
    qsp = torch.ones((1, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
    ki8_b1 = [torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs_b1)]
    vi8_b1 = [torch.randint(-128, 127, (1, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs_b1)]
    sv_b1 = [torch.ones((1, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs_b1)]
    fo_b1 = torch.empty((1, h_q, d), device="cuda", dtype=torch.float16)

    best_triton_b1 = None
    for sp in [32, 64, 128, 256]:
        st_tok = math.ceil(s / sp)
        mo16 = torch.empty((1, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
        ml16 = torch.empty((1, h_kv, sp, 16), device="cuda", dtype=torch.float32)
        ms16 = torch.empty((1, h_kv, sp, 16), device="cuda", dtype=torch.float32)
        bk_list = [32] if sp == 256 else [32, 64]

        for pv_mode, kfn in [("fp16pv", _int8_tc_fp16pv_stage1), ("int8pv", _int8_tc_int8pv_stage1)]:
            for bk in bk_list:
                for nw in [2, 4]:
                    for nst in [1, 2, 3]:
                        def run_s1(kfn=kfn, sp=sp, st_tok=st_tok, bk=bk, nw=nw, nst=nst, mo16=mo16, ml16=ml16, ms16=ms16):
                            for i in range(n_bufs_b1):
                                kfn[(h_kv * sp,)](
                                    qp, qsp, ki8_b1[i], vi8_b1[i], sv_b1[i], mo16, ml16, ms16,
                                    qp.stride(0), qp.stride(1), qp.stride(2), qp.stride(3),
                                    qsp.stride(0), qsp.stride(1), qsp.stride(2),
                                    ki8_b1[i].stride(0), ki8_b1[i].stride(1), ki8_b1[i].stride(2), ki8_b1[i].stride(3),
                                    vi8_b1[i].stride(0), vi8_b1[i].stride(1), vi8_b1[i].stride(2), vi8_b1[i].stride(3),
                                    sv_b1[i].stride(0), sv_b1[i].stride(1), sv_b1[i].stride(2),
                                    mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                                    s, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_G=16, BLOCK_K=bk, BLOCK_D=128, num_warps=nw, num_stages=nst,
                                )
                        def run_12(run_s1=run_s1, sp=sp, mo16=mo16, ml16=ml16, ms16=ms16):
                            for i in range(n_bufs_b1):
                                kfn[(h_kv * sp,)](
                                    qp, qsp, ki8_b1[i], vi8_b1[i], sv_b1[i], mo16, ml16, ms16,
                                    qp.stride(0), qp.stride(1), qp.stride(2), qp.stride(3),
                                    qsp.stride(0), qsp.stride(1), qsp.stride(2),
                                    ki8_b1[i].stride(0), ki8_b1[i].stride(1), ki8_b1[i].stride(2), ki8_b1[i].stride(3),
                                    vi8_b1[i].stride(0), vi8_b1[i].stride(1), vi8_b1[i].stride(2), vi8_b1[i].stride(3),
                                    sv_b1[i].stride(0), sv_b1[i].stride(1), sv_b1[i].stride(2),
                                    mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                                    s, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_G=16, BLOCK_K=bk, BLOCK_D=128, num_warps=nw, num_stages=nst,
                                )
                                _simt_split_kv_stage2_kernel[(h_q,)](
                                    mo16, ml16, ms16, fo_b1,
                                    mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                                    ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                                    fo_b1.stride(0), fo_b1.stride(1), fo_b1.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                                )
                        try:
                            med12, p10, p90 = measure_stats(run_12, n_bufs_b1)
                            med_s1, _, _ = measure_stats(run_s1, n_bufs_b1)
                            print(f"{pv_mode:<7} {sp:<4} {bk:<4} {nw:<3} {nst:<3} | {med12:<10.2f} {p10:<8.2f} {p90:<8.2f} | {med_s1:.2f}")
                            csv_rows.append([gpu_name, 1, sp, f"triton_{pv_mode}_bk{bk}_nw{nw}_st{nst}", round(med12, 2), round(p10, 2), round(p90, 2), round(med_s1, 2)])
                            if best_triton_b1 is None or med12 < best_triton_b1[0]:
                                best_triton_b1 = (med12, p10, p90, pv_mode, sp, bk, nw, nst, med_s1)
                        except Exception:
                            pass

    print(f"\nbest triton b=1: {best_triton_b1[0]:.2f} us [{best_triton_b1[1]:.2f}, {best_triton_b1[2]:.2f}] ({best_triton_b1[3]}, sp={best_triton_b1[4]}, bk={best_triton_b1[5]}, nw={best_triton_b1[6]}, st={best_triton_b1[7]}, s1={best_triton_b1[8]:.2f} us)")
    del ki8_b1, vi8_b1, sv_b1, qp, qsp, fo_b1
    torch.cuda.empty_cache()

    # 2. batch-size crossover: b in [1, 2, 4, 8, 16, 32] (fused vs unfused vs triton tl.dot)
    print("\n2. batch-size crossover (cold-l2, fused vs unfused vs triton tl.dot):")
    print(f"{'batch':<5} {'sp':<4} {'kernel':<20} | {'median (us)':<12} | {'p10 (us)':<10} | {'p90 (us)':<10}")

    batch_splits = {
        1:  [32, 64, 128, 256],
        2:  [16, 32, 64, 128],
        4:  [16, 32, 64, 128],
        8:  [8, 16, 32, 64],
        16: [8, 16, 32, 64],
        32: [8, 16, 32, 64],
    }

    summary = []
    for b, sp_list in batch_splits.items():
        one_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if one_mb > max(l2_mb, 64.0) * 2.1 else min(24, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_mb)))

        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
        qp = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.int8); qp[:, :, :3, :] = qi8
        qsp = torch.ones((b, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
        ki8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        vi8_l = [torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8) for _ in range(n_bufs)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
        cnt = torch.zeros((b, h_kv), device="cuda", dtype=torch.int32)
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        best_u, best_f, best_t = None, None, None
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

            med_u, p10_u, p90_u = measure_stats(run_unfused, n_bufs)
            cnt.zero_()
            med_f, p10_f, p90_f = measure_stats(run_fused, n_bufs)
            print(f"b={b:<2}   sp={sp:<3}  {'unfused_reg_pref':<20} | {med_u:<12.2f} | {p10_u:<10.2f} | {p90_u:<10.2f}")
            print(f"b={b:<2}   sp={sp:<3}  {'fused_reg_pref':<20} | {med_f:<12.2f} | {p10_f:<10.2f} | {p90_f:<10.2f}")
            csv_rows.append([gpu_name, b, sp, "unfused_reg_pref", round(med_u, 2), round(p10_u, 2), round(p90_u, 2), 0.0])
            csv_rows.append([gpu_name, b, sp, "fused_reg_pref", round(med_f, 2), round(p10_f, 2), round(p90_f, 2), 0.0])

            if best_u is None or med_u < best_u[0]:
                best_u = (med_u, sp, p10_u, p90_u)
            if best_f is None or med_f < best_f[0]:
                best_f = (med_f, sp, p10_f, p90_f)

            # also check triton int8pv (bk=64, nw=4, st=3) at b >= 2 for sp <= 64
            if b >= 2 and sp <= 64:
                st_tok = math.ceil(s / sp)
                mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
                ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
                ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
                def run_tc(sp=sp, st_tok=st_tok, mo16=mo16, ml16=ml16, ms16=ms16):
                    for i in range(n_bufs):
                        _int8_tc_int8pv_stage1[(b * h_kv * sp,)](
                            qp, qsp, ki8_l[i], vi8_l[i], sv_l[i], mo16, ml16, ms16,
                            qp.stride(0), qp.stride(1), qp.stride(2), qp.stride(3),
                            qsp.stride(0), qsp.stride(1), qsp.stride(2),
                            ki8_l[i].stride(0), ki8_l[i].stride(1), ki8_l[i].stride(2), ki8_l[i].stride(3),
                            vi8_l[i].stride(0), vi8_l[i].stride(1), vi8_l[i].stride(2), vi8_l[i].stride(3),
                            sv_l[i].stride(0), sv_l[i].stride(1), sv_l[i].stride(2),
                            mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                            ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                            s, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_G=16, BLOCK_K=64, BLOCK_D=128, num_warps=4, num_stages=3,
                        )
                        _simt_split_kv_stage2_kernel[(b * h_q,)](
                            mo16, ml16, ms16, fo,
                            mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                            ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                            fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                        )
                med_t, p10_t, p90_t = measure_stats(run_tc, n_bufs)
                print(f"b={b:<2}   sp={sp:<3}  {'triton_int8pv':<20} | {med_t:<12.2f} | {p10_t:<10.2f} | {p90_t:<10.2f}")
                csv_rows.append([gpu_name, b, sp, "triton_int8pv", round(med_t, 2), round(p10_t, 2), round(p90_t, 2), 0.0])
                if best_t is None or med_t < best_t[0]:
                    best_t = (med_t, sp, p10_t, p90_t)

        if b == 1:
            best_t = (best_triton_b1[0], best_triton_b1[4], best_triton_b1[1], best_triton_b1[2])

        summary.append((b, best_u, best_f, best_t))
        del ki8_l, vi8_l, sv_l, qi8, qsc, qp, qsp, cnt, fo
        torch.cuda.empty_cache()

    print("\nbest-vs-best batch crossover summary:")
    print(f"{'batch':<5} | {'unfused best (sp)':<20} | {'fused best (sp)':<20} | {'fused/unfused':<14} | {'triton int8pv (sp)'}")
    for b, bu, bf, bt in summary:
        ratio = bu[0] / bf[0]
        bt_str = f"{bt[0]:6.2f} us (sp={bt[1]})" if bt else "n/a"
        print(f"b={b:<3}  | {bu[0]:6.2f} us (sp={bu[1]:<3})  | {bf[0]:6.2f} us (sp={bf[1]:<3})  | {ratio:5.2f}x         | {bt_str}")

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "batch", "splits", "kernel", "median_us", "p10_us", "p90_us", "s1_only_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue()}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_check.with_options(gpu=gpu).remote()
    gpu_dir = f"{gpu.strip().lower().replace(':', '_')}_{res['tag']}"
    out_dir = os.path.join("results", "cross_arch", gpu_dir)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"b1_triton_and_crossover_{gpu_dir}.csv")
    with open(p, "w") as f:
        f.write(res["csv"])
    print(f"saved {p}")