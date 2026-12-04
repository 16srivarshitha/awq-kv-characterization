import os
import modal

app = modal.App("fp8-baseline-suite")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)

TRITON_FP8_CODE = '''
import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_tc_fp16pv_stage1(
    Q_pad_ptr, Q_scale_pad_ptr,
    K_fp8_ptr, V_fp8_ptr, Sv_ptr,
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

    q_fp8 = tl.load(Q_pad_ptr + b * stride_qb + h_kv * stride_qhkv + g_offs[:, None] * stride_qg + d_offs[None, :] * stride_qd)
    qs = tl.load(Q_scale_pad_ptr + b * stride_qsb + h_kv * stride_qshkv + g_offs * stride_qsg)

    m_acc = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_acc = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    for t_base in range(tok_start, tok_end, BLOCK_K):
        tok_idx = t_base + tl.arange(0, BLOCK_K)
        mask = tok_idx < tok_end

        k_fp8 = tl.load(K_fp8_ptr + b * stride_kb + tok_idx[:, None] * stride_ks + h_kv * stride_khkv + d_offs[None, :] * stride_kd, mask=mask[:, None], other=0.0)
        qk = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * qs[:, None]
        qk = tl.where(mask[None, :], qk, -float("inf"))

        v_fp8 = tl.load(V_fp8_ptr + b * stride_vb + tok_idx[:, None] * stride_vs + h_kv * stride_vhkv + d_offs[None, :] * stride_vd, mask=mask[:, None], other=0.0)
        sv = tl.load(Sv_ptr + b * stride_svb + tok_idx * stride_svs + h_kv * stride_svhkv, mask=mask, other=0.0).to(tl.float32)

        chunk_m = tl.max(qk, axis=1)
        new_m = tl.maximum(m_acc, chunk_m)
        alpha = tl.exp(m_acc - new_m)
        p = tl.where(mask[None, :], tl.exp(qk - new_m[:, None]), 0.0)

        l_acc = l_acc * alpha + tl.sum(p, axis=1)
        m_acc = new_m
        acc = acc * alpha[:, None]

        p_scaled = (p * sv[None, :]).to(tl.float16)
        acc = tl.dot(p_scaled, v_fp8.to(tl.float16), acc)

    tl.store(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + split_idx * stride_osplit + g_offs[:, None] * stride_og + d_offs[None, :] * stride_od, acc)
    tl.store(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, m_acc)
    tl.store(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, l_acc)


@triton.jit
def _fp8_tc_fp8pv_stage1(
    Q_pad_ptr, Q_scale_pad_ptr,
    K_fp8_ptr, V_fp8_ptr, Sv_ptr,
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

    q_fp8 = tl.load(Q_pad_ptr + b * stride_qb + h_kv * stride_qhkv + g_offs[:, None] * stride_qg + d_offs[None, :] * stride_qd)
    qs = tl.load(Q_scale_pad_ptr + b * stride_qsb + h_kv * stride_qshkv + g_offs * stride_qsg)

    m_acc = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_acc = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    for t_base in range(tok_start, tok_end, BLOCK_K):
        tok_idx = t_base + tl.arange(0, BLOCK_K)
        mask = tok_idx < tok_end

        k_fp8 = tl.load(K_fp8_ptr + b * stride_kb + tok_idx[:, None] * stride_ks + h_kv * stride_khkv + d_offs[None, :] * stride_kd, mask=mask[:, None], other=0.0)
        qk = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * qs[:, None]
        qk = tl.where(mask[None, :], qk, -float("inf"))

        v_fp8 = tl.load(V_fp8_ptr + b * stride_vb + tok_idx[:, None] * stride_vs + h_kv * stride_vhkv + d_offs[None, :] * stride_vd, mask=mask[:, None], other=0.0)
        sv = tl.load(Sv_ptr + b * stride_svb + tok_idx * stride_svs + h_kv * stride_svhkv, mask=mask, other=0.0).to(tl.float32)

        chunk_m = tl.max(qk, axis=1)
        new_m = tl.maximum(m_acc, chunk_m)
        alpha = tl.exp(m_acc - new_m)
        p = tl.where(mask[None, :], tl.exp(qk - new_m[:, None]), 0.0)

        l_acc = l_acc * alpha + tl.sum(p, axis=1)
        m_acc = new_m

        # scale row p*sv into fp8 e4m3 range so p*v stays on fp8 tensor cores
        p_sv = p * sv[None, :]
        p_sc = tl.maximum(tl.max(p_sv, axis=1), 1e-12) / 240.0
        p_fp8 = (p_sv / p_sc[:, None]).to(tl.float8e4nv)
        pv = tl.dot(p_fp8, v_fp8, out_dtype=tl.float32)
        acc = acc * alpha[:, None] + pv * p_sc[:, None]

    tl.store(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + split_idx * stride_osplit + g_offs[:, None] * stride_og + d_offs[None, :] * stride_od, acc)
    tl.store(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, m_acc)
    tl.store(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, l_acc)
'''


@app.function(image=image, timeout=600)
def run_fp8():
    import sys, io, csv, math, shutil, subprocess
    import torch
    import torch.nn.functional as F

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    with open("/tmp/triton_fp8_mod.py", "w") as f:
        f.write(TRITON_FP8_CODE)
    sys.path.insert(0, "/tmp")

    from src.simt_attn import _simt_split_kv_stage2_kernel
    from triton_fp8_mod import _fp8_tc_fp16pv_stage1, _fp8_tc_fp8pv_stage1

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024 * 1024)
    print(f"\nfp8 baseline suite on {gpu_name} (sm_{major}{minor}, l2={l2_mb:.1f} MB)")

    has_fi = False
    try:
        import flashinfer
        has_fi = True
        print(f"flashinfer version: {getattr(flashinfer, '__version__', 'unknown')}")
    except ImportError:
        print("flashinfer not installed")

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

    # 1. parity check for triton fp8 kernels
    torch.manual_seed(7)
    q2 = torch.randn((2, h_q, d), device="cuda", dtype=torch.float16)
    kf2 = torch.randn((2, s, h_kv, d), device="cuda", dtype=torch.float16)
    vf2 = torch.randn((2, s, h_kv, d), device="cuda", dtype=torch.float16)
    sk2 = (kf2.float().abs().amax(dim=(0, 1)) / 240.0).clamp(min=1e-8)
    k_fp8 = (kf2.float() / sk2.view(1, 1, h_kv, d)).to(torch.float8_e4m3fn).contiguous()
    sv2 = (vf2.float().abs().amax(dim=-1) / 240.0).clamp(min=1e-8).half().contiguous()
    v_fp8 = (vf2.float() / sv2.float().unsqueeze(-1)).to(torch.float8_e4m3fn).contiguous()

    qt2 = q2.view(2, h_kv, 3, d).float() * sk2.view(1, h_kv, 1, d)
    qsc2 = (qt2.abs().amax(dim=-1).clamp(min=1e-8) / 240.0)
    q_fp8_sub = (qt2 / qsc2.unsqueeze(-1)).to(torch.float8_e4m3fn)
    qp2 = torch.zeros((2, h_kv, 16, d), device="cuda", dtype=torch.float8_e4m3fn); qp2[:, :, :3, :] = q_fp8_sub
    qsp2 = torch.zeros((2, h_kv, 16), device="cuda", dtype=torch.float32); qsp2[:, :, :3] = qsc2 * sm_scale

    qe = q2.view(2, h_q, 1, d).float()
    ke = kf2.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ve = vf2.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ref2 = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) * sm_scale, dim=-1), ve).squeeze(2)

    for tag, kfn in [("triton_fp8_fp16pv", _fp8_tc_fp16pv_stage1), ("triton_fp8_fp8pv", _fp8_tc_fp8pv_stage1)]:
        mo = torch.empty((2, h_kv, 8, 16, d), device="cuda", dtype=torch.float32)
        ml = torch.empty((2, h_kv, 8, 16), device="cuda", dtype=torch.float32)
        ms = torch.empty((2, h_kv, 8, 16), device="cuda", dtype=torch.float32)
        out = torch.empty((2, h_q, d), device="cuda", dtype=torch.float16)
        kfn[(2 * h_kv * 8,)](
            qp2, qsp2, k_fp8, v_fp8, sv2, mo, ml, ms,
            qp2.stride(0), qp2.stride(1), qp2.stride(2), qp2.stride(3),
            qsp2.stride(0), qsp2.stride(1), qsp2.stride(2),
            k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2), k_fp8.stride(3),
            v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2), v_fp8.stride(3),
            sv2.stride(0), sv2.stride(1), sv2.stride(2),
            mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
            s, NUM_SPLITS=8, SPLIT_TOKENS=s // 8, BLOCK_G=16, BLOCK_K=64, BLOCK_D=128, num_warps=4, num_stages=3,
        )
        _simt_split_kv_stage2_kernel[(2 * h_q,)](
            mo, ml, ms, out,
            mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
            ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3),
            out.stride(0), out.stride(1), out.stride(2), NUM_SPLITS=8, BLOCK_D=128, num_warps=2,
        )
        torch.cuda.synchronize()
        print(f"parity {tag:<20}: rel_l2 vs fp16 = {((out.float() - ref2).norm() / ref2.norm()).item():.2e}")
    del q2, kf2, vf2, k_fp8, v_fp8, sv2, qp2, qsp2, qe, ke, ve, ref2
    torch.cuda.empty_cache()

    csv_rows = []
    print("\nbenchmarking b=32 and cold-l2 b=1:")
    print(f"{'batch':<5} {'sp':<4} {'kernel':<28} | {'median (us)':<12} | {'p10 (us)':<10} | {'p90 (us)':<10}")

    ncu_fi_cfg = None
    ncu_tr_cfg = None

    for b, sp_list in [(32, [4, 5, 8, 16, 32]), (1, [32, 64, 128])]:
        one_mb = 2 * b * s * h_kv * d / (1024 * 1024)
        n_bufs = 1 if one_mb > max(l2_mb, 64.0) * 2.1 else min(24, max(4, math.ceil((max(l2_mb, 64.0) * 2.2) / one_mb)))

        k_fp8_l = [torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn) for _ in range(n_bufs)]
        v_fp8_l = [torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn) for _ in range(n_bufs)]
        sv_l = [torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03 for _ in range(n_bufs)]
        qp = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.float8_e4m3fn)
        qsp = torch.ones((b, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        # a) flashinfer fp8 tests
        if has_fi:
            if b == 1:
                for qdt_name, qdt in [("f16", torch.float16), ("bf16", torch.bfloat16)]:
                    q_fi = torch.randn((h_q, d), device="cuda", dtype=qdt)
                    try:
                        med, p10, p90 = measure_stats(
                            lambda q_fi=q_fi: [flashinfer.single_decode_with_kv_cache(q_fi, k_fp8_l[i][0], v_fp8_l[i][0], kv_layout="NHD") for i in range(n_bufs)],
                            n_bufs,
                        )
                        tag = f"flashinfer_e4m3_q{qdt_name}"
                        print(f"b={b:<2}   sp=0    {tag:<28} | {med:<12.2f} | {p10:<10.2f} | {p90:<10.2f}")
                        csv_rows.append([gpu_name, b, 0, tag, round(med, 2), round(p10, 2), round(p90, 2)])
                    except Exception as exc:
                        print(f"b=1 flashinfer e4m3 (q={qdt_name}) unsupported: {str(exc).splitlines()[0][:120]}")
            else:
                page_size = 16
                pages_per_seq = s // page_size
                total_pages = b * pages_per_seq
                # create paged fp8 kv via uint8 view since torch.stack works cleanly on uint8/fp8
                paged_kv_l = [
                    torch.stack([
                        k_fp8_l[i].view(torch.uint8).view(b, pages_per_seq, page_size, h_kv, d),
                        v_fp8_l[i].view(torch.uint8).view(b, pages_per_seq, page_size, h_kv, d),
                    ], dim=2).reshape(total_pages, 2, page_size, h_kv, d).contiguous().view(torch.float8_e4m3fn)
                    for i in range(n_bufs)
                ]
                fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
                kv_indptr = torch.arange(0, b + 1, device="cuda", dtype=torch.int32) * pages_per_seq
                kv_indices = torch.arange(0, total_pages, device="cuda", dtype=torch.int32)
                kv_last_page = torch.full((b,), page_size, device="cuda", dtype=torch.int32)

                for qdt_name, qdt in [("f16", torch.float16), ("bf16", torch.bfloat16)]:
                    q_b = torch.randn((b, h_q, d), device="cuda", dtype=qdt)
                    for use_tc, mode_tag in [(False, "simt"), (True, "tc")]:
                        tag = f"flashinfer_e4m3_{mode_tag}_q{qdt_name}"
                        try:
                            fi_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                                fi_ws, "NHD", use_cuda_graph=True, use_tensor_cores=use_tc,
                                paged_kv_indptr_buffer=kv_indptr, paged_kv_indices_buffer=kv_indices,
                                paged_kv_last_page_len_buffer=kv_last_page,
                            )
                            fi_w.plan(
                                kv_indptr, kv_indices, kv_last_page, h_q, h_kv, d, page_size,
                                pos_encoding_mode="NONE", q_data_type=qdt, kv_data_type=torch.float8_e4m3fn,
                            )
                            med, p10, p90 = measure_stats(lambda fi_w=fi_w: [fi_w.run(q_b, paged_kv_l[i]) for i in range(n_bufs)], n_bufs)
                            print(f"b={b:<2}   sp=0    {tag:<28} | {med:<12.2f} | {p10:<10.2f} | {p90:<10.2f}")
                            csv_rows.append([gpu_name, b, 0, tag, round(med, 2), round(p10, 2), round(p90, 2)])
                            if use_tc and (ncu_fi_cfg is None or med < ncu_fi_cfg[0]):
                                ncu_fi_cfg = (med, qdt_name, tag)
                        except Exception as exc:
                            print(f"b=32 {tag} unsupported: {str(exc).splitlines()[0][:120]}")
                del paged_kv_l, fi_ws
                torch.cuda.empty_cache()

        # b) triton fp8 tl.dot sweep
        for pv_name, kfn in [("triton_fp8_fp16pv", _fp8_tc_fp16pv_stage1), ("triton_fp8_fp8pv", _fp8_tc_fp8pv_stage1)]:
            best_pv = None
            for sp in sp_list:
                st_tok = math.ceil(s / sp)
                mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
                ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
                ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
                for bk, nw, nst in [(64, 4, 3), (64, 4, 2), (32, 4, 3)]:
                    def run_fp8_tc(kfn=kfn, sp=sp, st_tok=st_tok, bk=bk, nw=nw, nst=nst, mo16=mo16, ml16=ml16, ms16=ms16):
                        for i in range(n_bufs):
                            kfn[(b * h_kv * sp,)](
                                qp, qsp, k_fp8_l[i], v_fp8_l[i], sv_l[i], mo16, ml16, ms16,
                                qp.stride(0), qp.stride(1), qp.stride(2), qp.stride(3),
                                qsp.stride(0), qsp.stride(1), qsp.stride(2),
                                k_fp8_l[i].stride(0), k_fp8_l[i].stride(1), k_fp8_l[i].stride(2), k_fp8_l[i].stride(3),
                                v_fp8_l[i].stride(0), v_fp8_l[i].stride(1), v_fp8_l[i].stride(2), v_fp8_l[i].stride(3),
                                sv_l[i].stride(0), sv_l[i].stride(1), sv_l[i].stride(2),
                                mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                                ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                                s, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_G=16, BLOCK_K=bk, BLOCK_D=128, num_warps=nw, num_stages=nst,
                            )
                            _simt_split_kv_stage2_kernel[(b * h_q,)](
                                mo16, ml16, ms16, fo,
                                mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                                ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                                fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                            )
                    try:
                        med, p10, p90 = measure_stats(run_fp8_tc, n_bufs)
                        tag = f"{pv_name}_bk{bk}_st{nst}"
                        csv_rows.append([gpu_name, b, sp, tag, round(med, 2), round(p10, 2), round(p90, 2)])
                        if best_pv is None or med < best_pv[0]:
                            best_pv = (med, p10, p90, sp, bk, nw, nst, tag)
                    except Exception:
                        pass
            if best_pv:
                print(f"b={b:<2}   sp={best_pv[3]:<3}  {best_pv[7]:<28} | {best_pv[0]:<12.2f} | {best_pv[1]:<10.2f} | {best_pv[2]:<10.2f}")
                if b == 32 and (ncu_tr_cfg is None or best_pv[0] < ncu_tr_cfg[0]):
                    ncu_tr_cfg = (best_pv[0], pv_name, best_pv[3], best_pv[4], best_pv[5], best_pv[6])

        del k_fp8_l, v_fp8_l, sv_l, qp, qsp, fo
        torch.cuda.empty_cache()

    # c) ncu on best b=32 triton fp8 + flashinfer fp8 tc (if available)
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin) and ncu_tr_cfg is not None:
        _, b_pv, b_sp, b_bk, b_nw, b_nst = ncu_tr_cfg
        fn_name = "_fp8_tc_fp16pv_stage1" if b_pv == "triton_fp8_fp16pv" else "_fp8_tc_fp8pv_stage1"
        fi_qdt = f"torch.{'bfloat16' if ncu_fi_cfg[1] == 'bf16' else 'float16'}" if ncu_fi_cfg else None
        hp = "/tmp/run_fp8_ncu.py"
        with open(hp, "w") as f:
            f.write(f"""
import ctypes, math, sys, torch
sys.path.insert(0, "/tmp")
from triton_fp8_mod import {fn_name}
b, s, h_q, h_kv, d, sp = 32, 8192, 24, 8, 128, {b_sp}
qp = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.float8_e4m3fn)
qsp = torch.ones((b, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
k_fp8 = torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
v_fp8 = torch.randn((b, s, h_kv, d), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
def run_tr():
    {fn_name}[(b * h_kv * sp,)](
        qp, qsp, k_fp8, v_fp8, sv, mo16, ml16, ms16,
        qp.stride(0), qp.stride(1), qp.stride(2), qp.stride(3),
        qsp.stride(0), qsp.stride(1), qsp.stride(2),
        k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2), k_fp8.stride(3),
        v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2), v_fp8.stride(3),
        sv.stride(0), sv.stride(1), sv.stride(2),
        mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
        ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
        s, NUM_SPLITS=sp, SPLIT_TOKENS=math.ceil(s / sp), BLOCK_G=16, BLOCK_K={b_bk}, BLOCK_D=128, num_warps={b_nw}, num_stages={b_nst},
    )
run_tr(); torch.cuda.synchronize()
""")
            if fi_qdt is not None:
                f.write(f"""
import flashinfer
page_size = 16; pages_per_seq = s // page_size; total_pages = b * pages_per_seq
paged_kv = torch.stack([
    k_fp8.view(torch.uint8).view(b, pages_per_seq, page_size, h_kv, d),
    v_fp8.view(torch.uint8).view(b, pages_per_seq, page_size, h_kv, d),
], dim=2).reshape(total_pages, 2, page_size, h_kv, d).contiguous().view(torch.float8_e4m3fn)
fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
kv_indptr = torch.arange(0, b + 1, device="cuda", dtype=torch.int32) * pages_per_seq
kv_indices = torch.arange(0, total_pages, device="cuda", dtype=torch.int32)
kv_last_page = torch.full((b,), page_size, device="cuda", dtype=torch.int32)
fi_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(fi_ws, "NHD", use_cuda_graph=True, use_tensor_cores=True, paged_kv_indptr_buffer=kv_indptr, paged_kv_indices_buffer=kv_indices, paged_kv_last_page_len_buffer=kv_last_page)
fi_w.plan(kv_indptr, kv_indices, kv_last_page, h_q, h_kv, d, page_size, pos_encoding_mode="NONE", q_data_type={fi_qdt}, kv_data_type=torch.float8_e4m3fn)
q_fi = torch.randn((b, h_q, d), device="cuda", dtype={fi_qdt})
fi_w.run(q_fi, paged_kv); torch.cuda.synchronize()
""")
            f.write("""
l2 = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device="cuda"); l2.zero_(); torch.cuda.synchronize()
cudart = ctypes.CDLL("libcudart.so")
cudart.cudaProfilerStart()
run_tr(); l2.zero_()
""")
            if fi_qdt is not None:
                f.write("fi_w.run(q_fi, paged_kv)\n")
            f.write("torch.cuda.synchronize()\ncudart.cudaProfilerStop()\n")

        nres = subprocess.run(
            [ncu_bin, "--clock-control", "none", "--profile-from-start", "off", "--target-processes", "all",
             "--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis", "--section", "InstructionStats",
             "--metrics", "gpu__time_duration.sum,dram__bytes_read.sum,smsp__inst_executed.sum",
             sys.executable, hp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ncu_log = nres.stdout
        print("\nncu on best fp8 kernels (b=32):")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "batch", "splits", "kernel", "median_us", "p10_us", "p90_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main(gpu: str = "B200"):
    res = run_fp8.with_options(gpu=gpu).remote()
    gpu_dir = f"{gpu.strip().lower().replace(':', '_')}_{res['tag']}"
    out_dir = os.path.join("results", "cross_arch", gpu_dir)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"fp8_baseline_{gpu_dir}")
    with open(p + ".csv", "w") as f: f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f: f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")