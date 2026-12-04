import os
import modal

app = modal.App("paged-like-for-like")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .run_commands("pip install -q --only-binary=:all: flashinfer-python || true")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)

TRITON_PAGED_CODE = '''
import torch
import triton
import triton.language as tl


@triton.jit
def _int8_tc_paged_stage1(
    Q_pad_ptr, Q_scale_pad_ptr,
    K_cache_ptr, V_cache_ptr, Sv_cache_ptr,
    BT_ptr, Seq_lens_ptr,
    Mid_Out_ptr, Mid_Lse_ptr, Mid_Sum_ptr,
    stride_qb, stride_qhkv, stride_qg, stride_qd,
    stride_qsb, stride_qshkv, stride_qsg,
    stride_kblk, stride_ktok, stride_khkv, stride_kd,
    stride_vblk, stride_vtok, stride_vhkv, stride_vd,
    stride_svblk, stride_svtok, stride_svhkv,
    stride_btb, stride_bts,
    stride_ob, stride_ohkv, stride_osplit, stride_og, stride_od,
    stride_sb, stride_shkv, stride_ssplit, stride_sg,
    NUM_SPLITS: tl.constexpr, USE_INT8_PV: tl.constexpr,
    BLOCK_G: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    split_idx = pid % NUM_SPLITS
    rem = pid // NUM_SPLITS
    h_kv = rem % 8
    b = rem // 8

    seq_len = tl.load(Seq_lens_ptr + b)
    split_tokens = tl.cdiv(tl.cdiv(seq_len, NUM_SPLITS), 16) * 16
    tok_start = split_idx * split_tokens
    tok_end = tl.minimum(tok_start + split_tokens, seq_len)

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, BLOCK_D)

    if tok_start >= tok_end:
        acc_z = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)
        tl.store(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + split_idx * stride_osplit + g_offs[:, None] * stride_og + d_offs[None, :] * stride_od, acc_z)
        tl.store(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, tl.full([BLOCK_G], -1e20, dtype=tl.float32))
        tl.store(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, tl.zeros([BLOCK_G], dtype=tl.float32))
        return

    q_i8 = tl.load(Q_pad_ptr + b * stride_qb + h_kv * stride_qhkv + g_offs[:, None] * stride_qg + d_offs[None, :] * stride_qd)
    qs = tl.load(Q_scale_pad_ptr + b * stride_qsb + h_kv * stride_qshkv + g_offs * stride_qsg)

    m_acc = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_acc = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    for t_base in range(tok_start, tok_end, BLOCK_K):
        tok_idx = t_base + tl.arange(0, BLOCK_K)
        mask = tok_idx < tok_end
        page_idx = tok_idx >> 4
        in_page = tok_idx & 15
        blk_id = tl.load(BT_ptr + b * stride_btb + page_idx * stride_bts, mask=mask, other=0)

        k_ptrs = K_cache_ptr + blk_id[:, None] * stride_kblk + in_page[:, None] * stride_ktok + h_kv * stride_khkv + d_offs[None, :] * stride_kd
        k_i8 = tl.load(k_ptrs, mask=mask[:, None], other=0)
        qk = tl.dot(q_i8, tl.trans(k_i8), out_dtype=tl.int32).to(tl.float32) * qs[:, None]
        qk = tl.where(mask[None, :], qk, -float("inf"))

        v_ptrs = V_cache_ptr + blk_id[:, None] * stride_vblk + in_page[:, None] * stride_vtok + h_kv * stride_vhkv + d_offs[None, :] * stride_vd
        v_i8 = tl.load(v_ptrs, mask=mask[:, None], other=0)
        sv = tl.load(Sv_cache_ptr + blk_id * stride_svblk + in_page * stride_svtok + h_kv * stride_svhkv, mask=mask, other=0.0).to(tl.float32)

        chunk_m = tl.max(qk, axis=1)
        new_m = tl.maximum(m_acc, chunk_m)
        alpha = tl.exp(m_acc - new_m)
        p = tl.where(mask[None, :], tl.exp(qk - new_m[:, None]), 0.0)
        l_acc = l_acc * alpha + tl.sum(p, axis=1)
        m_acc = new_m

        if USE_INT8_PV:
            p_sv = p * sv[None, :]
            p_sc = tl.maximum(tl.max(p_sv, axis=1), 1e-12) / 127.0
            p_i8 = tl.minimum(tl.floor(p_sv / p_sc[:, None] + 0.5), 127.0).to(tl.int8)
            pv_i32 = tl.dot(p_i8, v_i8, out_dtype=tl.int32)
            acc = acc * alpha[:, None] + pv_i32.to(tl.float32) * p_sc[:, None]
        else:
            acc = acc * alpha[:, None]
            p_scaled = (p * sv[None, :]).to(tl.float16)
            acc = tl.dot(p_scaled, v_i8.to(tl.float16), acc)

    tl.store(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + split_idx * stride_osplit + g_offs[:, None] * stride_og + d_offs[None, :] * stride_od, acc)
    tl.store(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, m_acc)
    tl.store(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg, l_acc)
'''


@app.function(image=image, timeout=600)
def run_paged_bench():
    import sys, io, csv, math, shutil, subprocess
    import torch
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    with open("/tmp/triton_paged_mod.py", "w") as f:
        f.write(TRITON_PAGED_CODE)
    sys.path.insert(0, "/tmp")

    from src.simt_attn import _simt_split_kv_stage2_kernel
    from triton_paged_mod import _int8_tc_paged_stage1

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = props.name
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_contig = load(
        name=f"dp4a_pg_contig_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )
    ext_paged = load(
        name=f"dp4a_pg_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_paged.cu", "/root/repo/src/cuda/dp4a_paged_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    has_fi = False
    try:
        import flashinfer
        has_fi = True
    except ImportError:
        pass

    print(f"\nlike-for-like paged decode (page_size=16) on {gpu_name} (sm_{major}{minor})")

    h_q, h_kv, d, page_size = 24, 8, 128, 16
    sm_scale = 1.0 / math.sqrt(d)

    # 1. correctness check: (a) uniform s=8192 shuffled pages vs contiguous; (b) variable seq_lens vs pytorch ref
    torch.manual_seed(42)
    b_chk, max_s_chk = 4, 8192
    max_pages_chk = max_s_chk // page_size
    total_pages_chk = b_chk * max_pages_chk
    perm_chk = torch.randperm(total_pages_chk, device="cuda", dtype=torch.int32)
    bt_chk = perm_chk.view(b_chk, max_pages_chk).contiguous()

    q_c = torch.randn((b_chk, h_q, d), device="cuda", dtype=torch.float16)
    kf_c = torch.randn((b_chk, max_s_chk, h_kv, d), device="cuda", dtype=torch.float16)
    vf_c = torch.randn((b_chk, max_s_chk, h_kv, d), device="cuda", dtype=torch.float16)
    sk_c = (kf_c.float().abs().amax(dim=(0, 1)) / 127.0).clamp(min=1e-8)
    ki8_c = torch.clamp(torch.round(kf_c.float() / sk_c.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
    sv_c = (vf_c.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
    vi8_c = torch.clamp(torch.round(vf_c.float() / sv_c.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()

    qt_c = q_c.view(b_chk, h_kv, 3, d).float() * sk_c.view(1, h_kv, 1, d)
    qsc_c = (qt_c.abs().amax(dim=-1).clamp(min=1e-8) / 127.0)
    qi8_c = torch.clamp(torch.round(qt_c / qsc_c.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
    qsc_sm_c = (qsc_c * sm_scale).contiguous()
    qp_c = torch.zeros((b_chk, h_kv, 16, d), device="cuda", dtype=torch.int8); qp_c[:, :, :3, :] = qi8_c
    qsp_c = torch.zeros((b_chk, h_kv, 16), device="cuda", dtype=torch.float32); qsp_c[:, :, :3] = qsc_sm_c

    # scatter contiguous kv into shuffled pages
    k_cache_chk = torch.empty((total_pages_chk, page_size, h_kv, d), device="cuda", dtype=torch.int8)
    v_cache_chk = torch.empty((total_pages_chk, page_size, h_kv, d), device="cuda", dtype=torch.int8)
    sv_cache_chk = torch.empty((total_pages_chk, page_size, h_kv), device="cuda", dtype=torch.float16)
    k_cache_chk[bt_chk.view(-1).long()] = ki8_c.view(total_pages_chk, page_size, h_kv, d)
    v_cache_chk[bt_chk.view(-1).long()] = vi8_c.view(total_pages_chk, page_size, h_kv, d)
    sv_cache_chk[bt_chk.view(-1).long()] = sv_c.view(total_pages_chk, page_size, h_kv)

    # (a) uniform 8192 parity
    sp_chk = 8
    sl_uni = torch.full((b_chk,), max_s_chk, device="cuda", dtype=torch.int32)
    mo_c = torch.empty((b_chk, h_kv, sp_chk, 3, d), device="cuda", dtype=torch.float32)
    ml_c = torch.empty((b_chk, h_kv, sp_chk, 3), device="cuda", dtype=torch.float32)
    ms_c = torch.empty((b_chk, h_kv, sp_chk, 3), device="cuda", dtype=torch.float32)
    out_contig = torch.empty((b_chk, h_q, d), device="cuda", dtype=torch.float16)
    out_paged = torch.empty((b_chk, h_q, d), device="cuda", dtype=torch.float16)

    ext_contig.launch_dp4a_pipe_stage1(1, qi8_c, qsc_sm_c, ki8_c, vi8_c, sv_c, mo_c, ml_c, ms_c, sp_chk)
    _simt_split_kv_stage2_kernel[(b_chk * h_q,)](
        mo_c, ml_c, ms_c, out_contig, mo_c.stride(0), mo_c.stride(1), mo_c.stride(2), mo_c.stride(3), mo_c.stride(4),
        ml_c.stride(0), ml_c.stride(1), ml_c.stride(2), ml_c.stride(3), out_contig.stride(0), out_contig.stride(1), out_contig.stride(2),
        NUM_SPLITS=sp_chk, BLOCK_D=128, num_warps=2,
    )
    ext_paged.launch_dp4a_paged_stage1(qi8_c, qsc_sm_c, k_cache_chk, v_cache_chk, sv_cache_chk, bt_chk, sl_uni, mo_c, ml_c, ms_c, sp_chk)
    _simt_split_kv_stage2_kernel[(b_chk * h_q,)](
        mo_c, ml_c, ms_c, out_paged, mo_c.stride(0), mo_c.stride(1), mo_c.stride(2), mo_c.stride(3), mo_c.stride(4),
        ml_c.stride(0), ml_c.stride(1), ml_c.stride(2), ml_c.stride(3), out_paged.stride(0), out_paged.stride(1), out_paged.stride(2),
        NUM_SPLITS=sp_chk, BLOCK_D=128, num_warps=2,
    )
    torch.cuda.synchronize()
    print(f"parity uniform s=8192 shuffled pages vs contig: max_diff={(out_paged - out_contig).abs().max().item():.3e}")

    # (b) variable seq_lens parity (tests alignment + empty splits + tail tokens)
    sl_var = torch.tensor([2053, 4112, 6001, 8192], device="cuda", dtype=torch.int32)
    sp_var = 16
    mo_v = torch.empty((b_chk, h_kv, sp_var, 3, d), device="cuda", dtype=torch.float32)
    ml_v = torch.empty((b_chk, h_kv, sp_var, 3), device="cuda", dtype=torch.float32)
    ms_v = torch.empty((b_chk, h_kv, sp_var, 3), device="cuda", dtype=torch.float32)
    out_vp = torch.empty((b_chk, h_q, d), device="cuda", dtype=torch.float16)
    ext_paged.launch_dp4a_paged_stage1(qi8_c, qsc_sm_c, k_cache_chk, v_cache_chk, sv_cache_chk, bt_chk, sl_var, mo_v, ml_v, ms_v, sp_var)
    _simt_split_kv_stage2_kernel[(b_chk * h_q,)](
        mo_v, ml_v, ms_v, out_vp, mo_v.stride(0), mo_v.stride(1), mo_v.stride(2), mo_v.stride(3), mo_v.stride(4),
        ml_v.stride(0), ml_v.stride(1), ml_v.stride(2), ml_v.stride(3), out_vp.stride(0), out_vp.stride(1), out_vp.stride(2),
        NUM_SPLITS=sp_var, BLOCK_D=128, num_warps=2,
    )
    mo_t = torch.empty((b_chk, h_kv, sp_var, 16, d), device="cuda", dtype=torch.float32)
    ml_t = torch.empty((b_chk, h_kv, sp_var, 16), device="cuda", dtype=torch.float32)
    ms_t = torch.empty((b_chk, h_kv, sp_var, 16), device="cuda", dtype=torch.float32)
    out_vt = torch.empty((b_chk, h_q, d), device="cuda", dtype=torch.float16)
    _int8_tc_paged_stage1[(b_chk * h_kv * sp_var,)](
        qp_c, qsp_c, k_cache_chk, v_cache_chk, sv_cache_chk, bt_chk, sl_var, mo_t, ml_t, ms_t,
        qp_c.stride(0), qp_c.stride(1), qp_c.stride(2), qp_c.stride(3), qsp_c.stride(0), qsp_c.stride(1), qsp_c.stride(2),
        k_cache_chk.stride(0), k_cache_chk.stride(1), k_cache_chk.stride(2), k_cache_chk.stride(3),
        v_cache_chk.stride(0), v_cache_chk.stride(1), v_cache_chk.stride(2), v_cache_chk.stride(3),
        sv_cache_chk.stride(0), sv_cache_chk.stride(1), sv_cache_chk.stride(2),
        bt_chk.stride(0), bt_chk.stride(1),
        mo_t.stride(0), mo_t.stride(1), mo_t.stride(2), mo_t.stride(3), mo_t.stride(4),
        ml_t.stride(0), ml_t.stride(1), ml_t.stride(2), ml_t.stride(3),
        NUM_SPLITS=sp_var, USE_INT8_PV=False, BLOCK_G=16, BLOCK_K=64, BLOCK_D=128, num_warps=4, num_stages=3,
    )
    _simt_split_kv_stage2_kernel[(b_chk * h_q,)](
        mo_t, ml_t, ms_t, out_vt, mo_t.stride(0), mo_t.stride(1), mo_t.stride(2), mo_t.stride(3), mo_t.stride(4),
        ml_t.stride(0), ml_t.stride(1), ml_t.stride(2), ml_t.stride(3), out_vt.stride(0), out_vt.stride(1), out_vt.stride(2),
        NUM_SPLITS=sp_var, BLOCK_D=128, num_warps=2,
    )
    torch.cuda.synchronize()
    qe = q_c.view(b_chk, h_q, 1, d).float()
    ke = kf_c.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ve = vf_c.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ref_v = []
    for bi in range(b_chk):
        s_i = int(sl_var[bi].item())
        sc = torch.matmul(qe[bi:bi+1], ke[bi:bi+1, :, :s_i, :].transpose(-1, -2)) * sm_scale
        ref_v.append(torch.matmul(torch.softmax(sc, dim=-1), ve[bi:bi+1, :, :s_i, :]).squeeze(2))
    ref_v = torch.cat(ref_v, dim=0)
    print(f"parity var seq_lens: paged_dp4a rel_l2={((out_vp.float() - ref_v).norm() / ref_v.norm()).item():.3e} | paged_triton rel_l2={((out_vt.float() - ref_v).norm() / ref_v.norm()).item():.3e}\n")
    del q_c, kf_c, vf_c, ki8_c, vi8_c, sv_c, k_cache_chk, v_cache_chk, sv_cache_chk
    torch.cuda.empty_cache()

    def measure_stats(fn, iters=60, warmup=20):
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
            lats.append(e0.elapsed_time(e1) * 1000.0)
        del g
        t = torch.tensor(lats)
        return t.median().item(), torch.quantile(t, 0.10).item(), torch.quantile(t, 0.90).item()

    # 2. b=32 like-for-like benchmark (uniform 8192 + variable 2048..8192, shuffled pages)
    b, max_s = 32, 8192
    max_pages = max_s // page_size
    total_pages = b * max_pages
    csv_rows = []

    for scen, seq_lens_t in [
        ("uniform_8192", torch.full((b,), 8192, device="cuda", dtype=torch.int32)),
        ("varlen_2k_8k", torch.linspace(2048, 8192, b, device="cuda").to(torch.int32)),
    ]:
        print(f"scenario: b=32, page_size=16 (shuffled pages), {scen}:")
        print(f"  {'kernel':<28} {'sp':<4} | {'median (us)':<12} | {'p10 (us)':<10} | {'p90 (us)':<10}")

        bt = torch.randperm(total_pages, device="cuda", dtype=torch.int32).view(b, max_pages).contiguous()
        qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
        qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
        qp = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.int8); qp[:, :, :3, :] = qi8
        qsp = torch.ones((b, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
        fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

        k_cache = torch.randint(-128, 127, (total_pages, page_size, h_kv, d), device="cuda", dtype=torch.int8)
        v_cache = torch.randint(-128, 127, (total_pages, page_size, h_kv, d), device="cuda", dtype=torch.int8)
        sv_cache = torch.ones((total_pages, page_size, h_kv), device="cuda", dtype=torch.float16) * 0.03

        # contiguous reference on uniform_8192
        if scen == "uniform_8192":
            ki8_c = k_cache.view(b, max_s, h_kv, d)
            vi8_c = v_cache.view(b, max_s, h_kv, d)
            sv_c = sv_cache.view(b, max_s, h_kv)
            best_c = None
            for sp in [8, 16, 32]:
                mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
                ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
                ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
                med, p10, p90 = measure_stats(lambda sp=sp, mo=mo, ml=ml, ms=ms: (
                    ext_contig.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8_c, vi8_c, sv_c, mo, ml, ms, sp),
                    _simt_split_kv_stage2_kernel[(b * h_q,)](
                        mo, ml, ms, fo, mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                        ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                        NUM_SPLITS=sp, BLOCK_D=128, num_warps=2),
                ))
                if best_c is None or med < best_c[0]:
                    best_c = (med, p10, p90, sp)
            print(f"  {'contig_dp4a_reg_pref':<28} {best_c[3]:<4} | {best_c[0]:<12.2f} | {best_c[1]:<10.2f} | {best_c[2]:<10.2f}")
            csv_rows.append([gpu_name, scen, "contig_dp4a_reg_pref", best_c[3], round(best_c[0], 2), round(best_c[1], 2), round(best_c[2], 2)])

        # paged dp4a_reg_prefetch
        best_pg = None
        for sp in [8, 16, 32, 64]:
            mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
            ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
            med, p10, p90 = measure_stats(lambda sp=sp, mo=mo, ml=ml, ms=ms: (
                ext_paged.launch_dp4a_paged_stage1(qi8, qsc, k_cache, v_cache, sv_cache, bt, seq_lens_t, mo, ml, ms, sp),
                _simt_split_kv_stage2_kernel[(b * h_q,)](
                    mo, ml, ms, fo, mo.stride(0), mo.stride(1), mo.stride(2), mo.stride(3), mo.stride(4),
                    ml.stride(0), ml.stride(1), ml.stride(2), ml.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                    NUM_SPLITS=sp, BLOCK_D=128, num_warps=2),
            ))
            csv_rows.append([gpu_name, scen, "paged_dp4a_reg_pref", sp, round(med, 2), round(p10, 2), round(p90, 2)])
            if best_pg is None or med < best_pg[0]:
                best_pg = (med, p10, p90, sp)
        print(f"  {'paged_dp4a_reg_pref':<28} {best_pg[3]:<4} | {best_pg[0]:<12.2f} | {best_pg[1]:<10.2f} | {best_pg[2]:<10.2f}")

        # paged triton int8 tl.dot (fp16pv & int8pv)
        for use_i8pv, tname in [(False, "paged_triton_int8_fp16pv"), (True, "paged_triton_int8_int8pv")]:
            best_tr = None
            for sp in [4, 5, 8, 16]:
                mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
                ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
                ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
                med, p10, p90 = measure_stats(lambda sp=sp, use_i8pv=use_i8pv, mo16=mo16, ml16=ml16, ms16=ms16: (
                    _int8_tc_paged_stage1[(b * h_kv * sp,)](
                        qp, qsp, k_cache, v_cache, sv_cache, bt, seq_lens_t, mo16, ml16, ms16,
                        qp.stride(0), qp.stride(1), qp.stride(2), qp.stride(3), qsp.stride(0), qsp.stride(1), qsp.stride(2),
                        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
                        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
                        sv_cache.stride(0), sv_cache.stride(1), sv_cache.stride(2),
                        bt.stride(0), bt.stride(1),
                        mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                        ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                        NUM_SPLITS=sp, USE_INT8_PV=use_i8pv, BLOCK_G=16, BLOCK_K=64, BLOCK_D=128, num_warps=4, num_stages=3),
                    _simt_split_kv_stage2_kernel[(b * h_q,)](
                        mo16, ml16, ms16, fo, mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                        ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3), fo.stride(0), fo.stride(1), fo.stride(2),
                        NUM_SPLITS=sp, BLOCK_D=128, num_warps=2),
                ))
                csv_rows.append([gpu_name, scen, tname, sp, round(med, 2), round(p10, 2), round(p90, 2)])
                if best_tr is None or med < best_tr[0]:
                    best_tr = (med, p10, p90, sp)
            print(f"  {tname:<28} {best_tr[3]:<4} | {best_tr[0]:<12.2f} | {best_tr[1]:<10.2f} | {best_tr[2]:<10.2f}")

        del k_cache, v_cache, sv_cache
        torch.cuda.empty_cache()

        # flashinfer like-for-like (same shuffled block_table, seq_lens, page_size=16)
        if has_fi:
            pages_per_b = (seq_lens_t + page_size - 1) // page_size
            kv_indptr = torch.zeros((b + 1,), device="cuda", dtype=torch.int32)
            kv_indptr[1:] = torch.cumsum(pages_per_b, dim=0)
            used_indices = torch.cat([bt[bi, :int(pages_per_b[bi].item())] for bi in range(b)]).contiguous()
            kv_last_page = ((seq_lens_t - 1) % page_size + 1).to(torch.int32)
            fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
            q_fi = torch.randn((b, h_q, d), device="cuda", dtype=torch.float16)

            for kv_dt_name, kv_dt in [("fp16", torch.float16), ("e4m3", torch.float8_e4m3fn)]:
                if kv_dt == torch.float8_e4m3fn and major < 9:
                    continue
                if kv_dt == torch.float16:
                    pkv = torch.randn((total_pages, 2, page_size, h_kv, d), device="cuda", dtype=torch.float16)
                else:
                    pkv = torch.randn((total_pages, 2, page_size, h_kv, d), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
                for use_tc, mode_tag in [(False, "simt"), (True, "tc")]:
                    tag = f"flashinfer_{kv_dt_name}_{mode_tag}"
                    try:
                        fi_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                            fi_ws, "NHD", use_cuda_graph=True, use_tensor_cores=use_tc,
                            paged_kv_indptr_buffer=kv_indptr, paged_kv_indices_buffer=used_indices,
                            paged_kv_last_page_len_buffer=kv_last_page,
                        )
                        fi_w.plan(
                            kv_indptr, used_indices, kv_last_page, h_q, h_kv, d, page_size,
                            pos_encoding_mode="NONE", q_data_type=torch.float16, kv_data_type=kv_dt,
                        )
                        med, p10, p90 = measure_stats(lambda fi_w=fi_w: fi_w.run(q_fi, pkv))
                        print(f"  {tag:<28} {0:<4} | {med:<12.2f} | {p10:<10.2f} | {p90:<10.2f}")
                        csv_rows.append([gpu_name, scen, tag, 0, round(med, 2), round(p10, 2), round(p90, 2)])
                    except Exception as exc:
                        print(f"  {tag} failed: {str(exc).splitlines()[0][:100]}")
                del pkv
                torch.cuda.empty_cache()
            del fi_ws, q_fi
        print("")

    # 3. ncu on contiguous vs paged dp4a_reg_prefetch (b=32, s=8192, sp=8)
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        hp = "/tmp/run_paged_ncu.py"
        with open(hp, "w") as f:
            f.write(f"""
import ctypes, torch
from torch.utils.cpp_extension import load
ext_c = load(name="dp4a_pg_contig_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
ext_p = load(name="dp4a_pg_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_paged.cu", "/root/repo/src/cuda/dp4a_paged_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", "{arch_flag}"], verbose=False)
b, s, h_kv, d, sp, ps = 32, 8192, 8, 128, 8, 16
tp = b * (s // ps)
qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
kc = torch.randint(-128, 127, (tp, ps, h_kv, d), device="cuda", dtype=torch.int8)
vc = torch.randint(-128, 127, (tp, ps, h_kv, d), device="cuda", dtype=torch.int8)
svc = torch.ones((tp, ps, h_kv), device="cuda", dtype=torch.float16) * 0.03
bt = torch.randperm(tp, device="cuda", dtype=torch.int32).view(b, s // ps).contiguous()
sl = torch.full((b,), s, device="cuda", dtype=torch.int32)
mo = torch.empty((b, h_kv, sp, 3, d), device="cuda", dtype=torch.float32)
ml = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ms = torch.empty((b, h_kv, sp, 3), device="cuda", dtype=torch.float32)
ext_c.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp)
ext_p.launch_dp4a_paged_stage1(qi8, qsc, kc, vc, svc, bt, sl, mo, ml, ms, sp)
torch.cuda.synchronize()
l2 = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device="cuda")
cudart = ctypes.CDLL("libcudart.so")
l2.zero_(); torch.cuda.synchronize()
cudart.cudaProfilerStart()
ext_c.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo, ml, ms, sp); l2.zero_()
ext_p.launch_dp4a_paged_stage1(qi8, qsc, kc, vc, svc, bt, sl, mo, ml, ms, sp); torch.cuda.synchronize()
cudart.cudaProfilerStop()
""")
        metrics = "gpu__time_duration.sum,launch__registers_per_thread,dram__bytes_read.sum,smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__issue_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
        nres = subprocess.run(
            [ncu_bin, "--clock-control", "none", "--profile-from-start", "off", "--target-processes", "all",
             "-k", "regex:(dp4a_reg_prefetch_stage1_kernel|dp4a_paged_reg_prefetch_stage1_kernel)",
             "--metrics", metrics, sys.executable, hp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ncu_log = nres.stdout
        print("\nncu contiguous vs paged dp4a_reg_prefetch (b=32, sp=8):")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "scenario", "kernel", "splits", "median_us", "p10_us", "p90_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main(gpu: str = "H100"):
    res = run_paged_bench.with_options(gpu=gpu).remote()
    gpu_dir = f"{gpu.strip().lower().replace(':', '_')}_{res['tag']}"
    out_dir = os.path.join("results", "cross_arch", gpu_dir)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"paged_like_for_like_{gpu_dir}")
    with open(p + ".csv", "w") as f: f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f: f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")