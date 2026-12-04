import os
import modal

app = modal.App("b200-int8-tc-probe")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


TRITON_KERNEL_CODE = '''
import math
import torch
import triton
import triton.language as tl


@triton.jit
def _q_prescale_pad_kernel(
    Q_ptr, Sk_ptr, Q_pad_ptr, Q_scale_pad_ptr,
    stride_qb, stride_qhkv, stride_qg, stride_qd,
    stride_skb, stride_skd,
    stride_qpb, stride_qphkv, stride_qpg, stride_qpd,
    stride_qsb, stride_qshkv, stride_qsg,
    sm_scale,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    hq = pid % 24
    b = pid // 24
    h_kv = hq // 3
    g = hq % 3

    d_offs = tl.arange(0, BLOCK_D)
    q = tl.load(Q_ptr + b * stride_qb + h_kv * stride_qhkv + g * stride_qg + d_offs * stride_qd).to(tl.float32)
    sk = tl.load(Sk_ptr + h_kv * stride_skb + d_offs * stride_skd).to(tl.float32)
    qt = q * sk
    max_val = tl.max(tl.abs(qt), axis=0)
    scale = tl.maximum(max_val, 1e-8) / 127.0
    x = qt / scale
    q_i8 = tl.where(x >= 0.0, tl.floor(x + 0.5), tl.ceil(x - 0.5))
    q_i8 = tl.minimum(tl.maximum(q_i8, -128.0), 127.0).to(tl.int8)

    tl.store(Q_pad_ptr + b * stride_qpb + h_kv * stride_qphkv + g * stride_qpg + d_offs * stride_qpd, q_i8)
    tl.store(Q_scale_pad_ptr + b * stride_qsb + h_kv * stride_qshkv + g * stride_qsg, scale * sm_scale)


@triton.jit
def _int8_tc_probe_stage1_kernel(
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
    NUM_SPLITS: tl.constexpr,
    SPLIT_TOKENS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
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

    q_ptrs = Q_pad_ptr + b * stride_qb + h_kv * stride_qhkv + g_offs[:, None] * stride_qg + d_offs[None, :] * stride_qd
    q_i8 = tl.load(q_ptrs)
    qs = tl.load(Q_scale_pad_ptr + b * stride_qsb + h_kv * stride_qshkv + g_offs * stride_qsg)

    m_acc = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_acc = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    for t_base in range(tok_start, tok_end, BLOCK_K):
        tok_idx = t_base + tl.arange(0, BLOCK_K)
        mask = tok_idx < tok_end

        k_ptrs = K_i8_ptr + b * stride_kb + tok_idx[:, None] * stride_ks + h_kv * stride_khkv + d_offs[None, :] * stride_kd
        k_i8 = tl.load(k_ptrs, mask=mask[:, None], other=0)

        qk_i32 = tl.dot(q_i8, tl.trans(k_i8), out_dtype=tl.int32)
        qk = qk_i32.to(tl.float32) * qs[:, None]
        qk = tl.where(mask[None, :], qk, -float("inf"))

        v_ptrs = V_i8_ptr + b * stride_vb + tok_idx[:, None] * stride_vs + h_kv * stride_vhkv + d_offs[None, :] * stride_vd
        v_i8 = tl.load(v_ptrs, mask=mask[:, None], other=0)
        sv = tl.load(Sv_ptr + b * stride_svb + tok_idx * stride_svs + h_kv * stride_svhkv, mask=mask, other=0.0).to(tl.float32)

        chunk_m = tl.max(qk, axis=1)
        new_m = tl.maximum(m_acc, chunk_m)
        alpha = tl.exp(m_acc - new_m)
        p = tl.where(mask[None, :], tl.exp(qk - new_m[:, None]), 0.0)

        l_acc = l_acc * alpha + tl.sum(p, axis=1)
        m_acc = new_m
        acc = acc * alpha[:, None]

        # fold per-token v scale into p before fp16 tensor-core p*v dot
        p_scaled = (p * sv[None, :]).to(tl.float16)
        acc = tl.dot(p_scaled, v_i8.to(tl.float16), acc)

    out_ptrs = (Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv +
                split_idx * stride_osplit + g_offs[:, None] * stride_og + d_offs[None, :] * stride_od)
    tl.store(out_ptrs, acc)

    stat_ptrs = Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg
    sum_ptrs = Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offs * stride_sg
    tl.store(stat_ptrs, m_acc)
    tl.store(sum_ptrs, l_acc)
'''


@app.function(image=image, gpu="B200", timeout=600)
def run_probe():
    import sys, io, csv, math, shutil, subprocess
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    with open("/tmp/int8_tc_probe_mod.py", "w") as f:
        f.write(TRITON_KERNEL_CODE)
    sys.path.insert(0, "/tmp")

    from src.simt_attn import _simt_split_kv_stage2_kernel
    from int8_tc_probe_mod import _q_prescale_pad_kernel, _int8_tc_probe_stage1_kernel

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    arch_flag = f"-arch=sm_{major}{minor}" if f"sm_{major}{minor}" in nvcc_codes else "-arch=sm_90"

    ext_pipe = load(
        name=f"dp4a_tcprobe_sm{major}{minor}",
        sources=["/root/repo/src/cuda/dp4a_pipelined.cu", "/root/repo/src/cuda/dp4a_pipe_bind.cpp"],
        extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
        verbose=False,
    )

    print(f"\nint8 tl.dot probe on {props.name} (sm_{major}{minor})")

    # 1. correctness parity check at b=2, s=8192
    b_chk, s_chk, h_q, h_kv, d = 2, 8192, 24, 8, 128
    sm_scale = 1.0 / math.sqrt(d)
    torch.manual_seed(42)
    q = torch.randn((b_chk, h_q, d), device="cuda", dtype=torch.float16)
    q_simt = q.view(b_chk, h_kv, 3, d).contiguous()
    kf = torch.randn((b_chk, s_chk, h_kv, d), device="cuda", dtype=torch.float16)
    vf = torch.randn((b_chk, s_chk, h_kv, d), device="cuda", dtype=torch.float16)

    sk = (kf.abs().amax(dim=(0, 1)) / 127.0).clamp(min=1e-8).float().contiguous()
    ki8 = torch.clamp(torch.round(kf / sk.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
    sv = (vf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
    vi8 = torch.clamp(torch.round(vf / sv.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()

    q_pad_i8 = torch.zeros((b_chk, h_kv, 16, d), device="cuda", dtype=torch.int8)
    q_sc_pad = torch.zeros((b_chk, h_kv, 16), device="cuda", dtype=torch.float32)
    _q_prescale_pad_kernel[(b_chk * h_q,)](
        q_simt, sk, q_pad_i8, q_sc_pad,
        q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
        sk.stride(0), sk.stride(1),
        q_pad_i8.stride(0), q_pad_i8.stride(1), q_pad_i8.stride(2), q_pad_i8.stride(3),
        q_sc_pad.stride(0), q_sc_pad.stride(1), q_sc_pad.stride(2),
        sm_scale, BLOCK_D=128, num_warps=1,
    )

    sp_chk = 8
    mo16 = torch.empty((b_chk, h_kv, sp_chk, 16, d), device="cuda", dtype=torch.float32)
    ml16 = torch.empty((b_chk, h_kv, sp_chk, 16), device="cuda", dtype=torch.float32)
    ms16 = torch.empty((b_chk, h_kv, sp_chk, 16), device="cuda", dtype=torch.float32)
    out_tc = torch.empty((b_chk, h_q, d), device="cuda", dtype=torch.float16)

    _int8_tc_probe_stage1_kernel[(b_chk * h_kv * sp_chk,)](
        q_pad_i8, q_sc_pad, ki8, vi8, sv, mo16, ml16, ms16,
        q_pad_i8.stride(0), q_pad_i8.stride(1), q_pad_i8.stride(2), q_pad_i8.stride(3),
        q_sc_pad.stride(0), q_sc_pad.stride(1), q_sc_pad.stride(2),
        ki8.stride(0), ki8.stride(1), ki8.stride(2), ki8.stride(3),
        vi8.stride(0), vi8.stride(1), vi8.stride(2), vi8.stride(3),
        sv.stride(0), sv.stride(1), sv.stride(2),
        mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
        ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
        s_chk, NUM_SPLITS=sp_chk, SPLIT_TOKENS=math.ceil(s_chk / sp_chk),
        BLOCK_G=16, BLOCK_K=64, BLOCK_D=128, num_warps=4, num_stages=2,
    )
    _simt_split_kv_stage2_kernel[(b_chk * h_q,)](
        mo16, ml16, ms16, out_tc,
        mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
        ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
        out_tc.stride(0), out_tc.stride(1), out_tc.stride(2),
        NUM_SPLITS=sp_chk, BLOCK_D=128, num_warps=2,
    )

    qe = q.view(b_chk, h_q, 1, d).float()
    ke = kf.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ve = vf.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ref_fp16 = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) * sm_scale, dim=-1), ve).squeeze(2)

    mo3 = torch.empty((b_chk, h_kv, sp_chk, 3, d), device="cuda", dtype=torch.float32)
    ml3 = torch.empty((b_chk, h_kv, sp_chk, 3), device="cuda", dtype=torch.float32)
    ms3 = torch.empty((b_chk, h_kv, sp_chk, 3), device="cuda", dtype=torch.float32)
    out_dp4a = torch.empty((b_chk, h_q, d), device="cuda", dtype=torch.float16)
    qi8_sub = q_pad_i8[:, :, :3, :].contiguous()
    qsc_sub = q_sc_pad[:, :, :3].contiguous()
    ext_pipe.launch_dp4a_pipe_stage1(1, qi8_sub, qsc_sub, ki8, vi8, sv, mo3, ml3, ms3, sp_chk)
    _simt_split_kv_stage2_kernel[(b_chk * h_q,)](
        mo3, ml3, ms3, out_dp4a,
        mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
        ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3),
        out_dp4a.stride(0), out_dp4a.stride(1), out_dp4a.stride(2),
        NUM_SPLITS=sp_chk, BLOCK_D=128, num_warps=2,
    )
    torch.cuda.synchronize()
    rel_fp16 = ((out_tc.float() - ref_fp16).norm() / ref_fp16.norm()).item()
    rel_dp4a = ((out_tc.float() - out_dp4a.float()).norm() / out_dp4a.float().norm()).item()
    print(f"parity check: rel_l2 vs fp16 = {rel_fp16:.2e} | rel_l2 vs dp4a = {rel_dp4a:.2e}\n")

    # 2. b=32, s=8192 sweep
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

    b, s = 32, 8192
    q_b = torch.randn((b, h_q, d), device="cuda", dtype=torch.float16)
    q_simt = q_b.view(b, h_kv, 3, d).contiguous()
    sk = torch.ones((h_kv, d), device="cuda", dtype=torch.float32) * 0.03
    q_pad_i8 = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.int8)
    q_sc_pad = torch.zeros((b, h_kv, 16), device="cuda", dtype=torch.float32)
    qi8 = torch.randint(-128, 127, (b, h_kv, 3, d), device="cuda", dtype=torch.int8)
    qsc = torch.ones((b, h_kv, 3), device="cuda", dtype=torch.float32) * 0.01
    ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
    fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

    # references in same container
    mo3 = torch.empty((b, h_kv, 8, 3, d), device="cuda", dtype=torch.float32)
    ml3 = torch.empty((b, h_kv, 8, 3), device="cuda", dtype=torch.float32)
    ms3 = torch.empty((b, h_kv, 8, 3), device="cuda", dtype=torch.float32)
    def run_dp4a():
        ext_pipe.launch_dp4a_pipe_stage1(1, qi8, qsc, ki8, vi8, sv, mo3, ml3, ms3, 8)
        _simt_split_kv_stage2_kernel[(b * h_q,)](
            mo3, ml3, ms3, fo,
            mo3.stride(0), mo3.stride(1), mo3.stride(2), mo3.stride(3), mo3.stride(4),
            ml3.stride(0), ml3.stride(1), ml3.stride(2), ml3.stride(3),
            fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=8, BLOCK_D=128, num_warps=2)
    med_dp4a, p10_dp4a, p90_dp4a = measure_stats(run_dp4a)

    q_sdpa = q_b.view(b, h_q, 1, d)
    ks = torch.randn((b, h_kv, s, d), device="cuda", dtype=torch.float16)
    vs = torch.randn((b, h_kv, s, d), device="cuda", dtype=torch.float16)
    med_sdpa, p10_sdpa, p90_sdpa = measure_stats(lambda: F.scaled_dot_product_attention(q_sdpa, ks, vs, enable_gqa=True))
    del ks, vs
    torch.cuda.empty_cache()

    print(f"references: dp4a_reg_prefetch(sp=8) = {med_dp4a:.2f} us | sdpa_fp16 = {med_sdpa:.2f} us\n")
    print(f"{'sp':<4} {'bk':<4} {'nw':<3} {'st':<3} | {'s1+s2 med':<10} {'p10':<8} {'p90':<8} | {'q+s1+s2 med':<11} | {'s1 alone'}")

    csv_rows = [
        [props.name, "dp4a_reg_prefetch", 8, 0, 1, 0, round(med_dp4a, 2), round(p10_dp4a, 2), round(p90_dp4a, 2), 0.0, 0.0],
        [props.name, "pytorch_sdpa_fp16", 0, 0, 0, 0, round(med_sdpa, 2), round(p10_sdpa, 2), round(p90_sdpa, 2), 0.0, 0.0],
    ]

    best_cfg = None
    for sp in [4, 5, 8, 16, 32]:
        st_tok = math.ceil(s / sp)
        mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
        ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
        ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)

        for bk in [32, 64, 128]:
            for nw in [4, 8]:
                for nst in [2, 3]:
                    def run_s1_only(sp=sp, st_tok=st_tok, bk=bk, nw=nw, nst=nst, mo16=mo16, ml16=ml16, ms16=ms16):
                        _int8_tc_probe_stage1_kernel[(b * h_kv * sp,)](
                            q_pad_i8, q_sc_pad, ki8, vi8, sv, mo16, ml16, ms16,
                            q_pad_i8.stride(0), q_pad_i8.stride(1), q_pad_i8.stride(2), q_pad_i8.stride(3),
                            q_sc_pad.stride(0), q_sc_pad.stride(1), q_sc_pad.stride(2),
                            ki8.stride(0), ki8.stride(1), ki8.stride(2), ki8.stride(3),
                            vi8.stride(0), vi8.stride(1), vi8.stride(2), vi8.stride(3),
                            sv.stride(0), sv.stride(1), sv.stride(2),
                            mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                            ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                            s, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok,
                            BLOCK_G=16, BLOCK_K=bk, BLOCK_D=128, num_warps=nw, num_stages=nst,
                        )
                    def run_s1_s2(sp=sp, st_tok=st_tok, bk=bk, nw=nw, nst=nst, mo16=mo16, ml16=ml16, ms16=ms16):
                        run_s1_only()
                        _simt_split_kv_stage2_kernel[(b * h_q,)](
                            mo16, ml16, ms16, fo,
                            mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                            ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                            fo.stride(0), fo.stride(1), fo.stride(2),
                            NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
                        )
                    def run_full(sp=sp, st_tok=st_tok, bk=bk, nw=nw, nst=nst, mo16=mo16, ml16=ml16, ms16=ms16):
                        _q_prescale_pad_kernel[(b * h_q,)](
                            q_simt, sk, q_pad_i8, q_sc_pad,
                            q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                            sk.stride(0), sk.stride(1),
                            q_pad_i8.stride(0), q_pad_i8.stride(1), q_pad_i8.stride(2), q_pad_i8.stride(3),
                            q_sc_pad.stride(0), q_sc_pad.stride(1), q_sc_pad.stride(2),
                            sm_scale, BLOCK_D=128, num_warps=1,
                        )
                        run_s1_s2()

                    try:
                        med12, p10, p90 = measure_stats(run_s1_s2)
                        med_full, _, _ = measure_stats(run_full)
                        med_s1, _, _ = measure_stats(run_s1_only)
                    except Exception as exc:
                        print(f"{sp:<4} {bk:<4} {nw:<3} {nst:<3} | failed: {exc}")
                        continue

                    print(f"{sp:<4} {bk:<4} {nw:<3} {nst:<3} | {med12:<10.2f} {p10:<8.2f} {p90:<8.2f} | {med_full:<11.2f} | {med_s1:.2f}")
                    csv_rows.append([props.name, "int8_tl_dot_probe", sp, bk, nw, nst, round(med12, 2), round(p10, 2), round(p90, 2), round(med_full, 2), round(med_s1, 2)])
                    if best_cfg is None or med12 < best_cfg[0]:
                        best_cfg = (med12, sp, bk, nw, nst, med_full, med_s1)

    print(f"\nbest int8_tl_dot_probe: {best_cfg[0]:.2f} us (q+s1+s2={best_cfg[5]:.2f} us, s1={best_cfg[6]:.2f} us) at sp={best_cfg[1]}, bk={best_cfg[2]}, nw={best_cfg[3]}, st={best_cfg[4]}")

    # 3. ncu on the winning int8_tl_dot_probe config
    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    ncu_log = "ncu not found"
    if os.path.exists(ncu_bin):
        _, b_sp, b_bk, b_nw, b_nst, _, _ = best_cfg
        b_st = math.ceil(s / b_sp)
        hp = "/tmp/run_tc_probe_ncu.py"
        with open(hp, "w") as f:
            f.write(f"""
import ctypes, sys, torch
sys.path.insert(0, "/tmp")
from int8_tc_probe_mod import _int8_tc_probe_stage1_kernel

b, s, h_kv, d, sp, st_tok = 32, 8192, 8, 128, {b_sp}, {b_st}
q_pad_i8 = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.int8)
q_sc_pad = torch.ones((b, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)

def launch():
    _int8_tc_probe_stage1_kernel[(b * h_kv * sp,)](
        q_pad_i8, q_sc_pad, ki8, vi8, sv, mo16, ml16, ms16,
        q_pad_i8.stride(0), q_pad_i8.stride(1), q_pad_i8.stride(2), q_pad_i8.stride(3),
        q_sc_pad.stride(0), q_sc_pad.stride(1), q_sc_pad.stride(2),
        ki8.stride(0), ki8.stride(1), ki8.stride(2), ki8.stride(3),
        vi8.stride(0), vi8.stride(1), vi8.stride(2), vi8.stride(3),
        sv.stride(0), sv.stride(1), sv.stride(2),
        mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
        ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
        s, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok,
        BLOCK_G=16, BLOCK_K={b_bk}, BLOCK_D=128, num_warps={b_nw}, num_stages={b_nst},
    )

launch()
torch.cuda.synchronize()
l2_flush = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device="cuda")
l2_flush.zero_()
torch.cuda.synchronize()

cudart = ctypes.CDLL("libcudart.so")
cudart.cudaProfilerStart()
launch()
torch.cuda.synchronize()
cudart.cudaProfilerStop()
""")
        nres = subprocess.run(
            [ncu_bin, "--clock-control", "none", "--profile-from-start", "off", "--target-processes", "all",
             "--section", "SpeedOfLight", "--section", "ComputeWorkloadAnalysis",
             "--section", "MemoryWorkloadAnalysis", "--section", "InstructionStats",
             "--metrics", "gpu__time_duration.sum,dram__bytes_read.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
             sys.executable, hp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        ncu_log = nres.stdout
        print("\nncu on winning int8_tl_dot_probe:")
        print(ncu_log)

    out_csv = io.StringIO()
    cw = csv.writer(out_csv)
    cw.writerow(["gpu", "kernel", "splits", "block_k", "num_warps", "num_stages", "s1_s2_med_us", "p10_us", "p90_us", "full_med_us", "s1_only_us"])
    cw.writerows(csv_rows)
    return {"tag": f"sm{major}{minor}", "csv": out_csv.getvalue(), "ncu": ncu_log}


@app.local_entrypoint()
def main():
    res = run_probe.remote()
    out_dir = os.path.join("results", "cross_arch", f"b200_{res['tag']}")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"b200_int8_tc_probe_{res['tag']}")
    with open(p + ".csv", "w") as f:
        f.write(res["csv"])
    with open(p + "_ncu.txt", "w") as f:
        f.write(res["ncu"])
    print(f"saved {p}.csv and {p}_ncu.txt")