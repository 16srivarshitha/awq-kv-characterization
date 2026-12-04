import os
import modal

app = modal.App("b200-int8-tc-tune")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .run_commands("apt-get update -qq && apt-get install -y -qq --no-install-recommends cuda-nsight-compute-12-8 || true")
    .pip_install("torch", "triton", "ninja", "numpy")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)

KERNELS_CODE = '''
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

        # quantize non-negative p * sv to int8 [0, 127] so p*v also uses int8 tensor cores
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
def run_tune():
    import sys, math, shutil, subprocess
    import torch
    import torch.nn.functional as F

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    sys.path.insert(0, "/root/repo")
    with open("/tmp/int8_tc_tune_mod.py", "w") as f:
        f.write(KERNELS_CODE)
    sys.path.insert(0, "/tmp")

    from src.simt_attn import _simt_split_kv_stage2_kernel
    from int8_tc_tune_mod import _int8_tc_fp16pv_stage1, _int8_tc_int8pv_stage1

    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f"\nint8 tl.dot tune on {props.name} (sm_{major}{minor})")

    b, s, h_q, h_kv, d = 32, 8192, 24, 8, 128
    sm_scale = 1.0 / math.sqrt(d)

    # quick parity check for int8pv at b=2
    torch.manual_seed(42)
    q2 = torch.randn((2, h_q, d), device="cuda", dtype=torch.float16)
    kf2 = torch.randn((2, s, h_kv, d), device="cuda", dtype=torch.float16)
    vf2 = torch.randn((2, s, h_kv, d), device="cuda", dtype=torch.float16)
    sk2 = (kf2.abs().amax(dim=(0, 1)) / 127.0).clamp(min=1e-8).float()
    ki2 = torch.clamp(torch.round(kf2 / sk2.view(1, 1, h_kv, d)), -128, 127).to(torch.int8)
    sv2 = (vf2.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half()
    vi2 = torch.clamp(torch.round(vf2 / sv2.unsqueeze(-1)), -128, 127).to(torch.int8)
    qt2 = q2.view(2, h_kv, 3, d).float() * sk2.view(1, h_kv, 1, d)
    qsc2_s = qt2.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    qi2_s = torch.clamp(torch.round(qt2 / qsc2_s.unsqueeze(-1)), -128, 127).to(torch.int8)
    qp2 = torch.zeros((2, h_kv, 16, d), device="cuda", dtype=torch.int8); qp2[:, :, :3, :] = qi2_s
    qsp2 = torch.zeros((2, h_kv, 16), device="cuda", dtype=torch.float32); qsp2[:, :, :3] = qsc2_s * sm_scale

    mo2 = torch.empty((2, h_kv, 8, 16, d), device="cuda", dtype=torch.float32)
    ml2 = torch.empty((2, h_kv, 8, 16), device="cuda", dtype=torch.float32)
    ms2 = torch.empty((2, h_kv, 8, 16), device="cuda", dtype=torch.float32)
    out_i8pv = torch.empty((2, h_q, d), device="cuda", dtype=torch.float16)
    _int8_tc_int8pv_stage1[(2 * h_kv * 8,)](
        qp2, qsp2, ki2, vi2, sv2, mo2, ml2, ms2,
        qp2.stride(0), qp2.stride(1), qp2.stride(2), qp2.stride(3), qsp2.stride(0), qsp2.stride(1), qsp2.stride(2),
        ki2.stride(0), ki2.stride(1), ki2.stride(2), ki2.stride(3), vi2.stride(0), vi2.stride(1), vi2.stride(2), vi2.stride(3),
        sv2.stride(0), sv2.stride(1), sv2.stride(2), mo2.stride(0), mo2.stride(1), mo2.stride(2), mo2.stride(3), mo2.stride(4),
        ml2.stride(0), ml2.stride(1), ml2.stride(2), ml2.stride(3), s,
        NUM_SPLITS=8, SPLIT_TOKENS=s // 8, BLOCK_G=16, BLOCK_K=64, BLOCK_D=128, num_warps=4, num_stages=3,
    )
    _simt_split_kv_stage2_kernel[(2 * h_q,)](
        mo2, ml2, ms2, out_i8pv,
        mo2.stride(0), mo2.stride(1), mo2.stride(2), mo2.stride(3), mo2.stride(4),
        ml2.stride(0), ml2.stride(1), ml2.stride(2), ml2.stride(3),
        out_i8pv.stride(0), out_i8pv.stride(1), out_i8pv.stride(2), NUM_SPLITS=8, BLOCK_D=128, num_warps=2,
    )
    qe = q2.view(2, h_q, 1, d).float()
    ke = kf2.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ve = vf2.repeat_interleave(3, dim=2).transpose(1, 2).float()
    ref2 = torch.matmul(torch.softmax(torch.matmul(qe, ke.transpose(-1, -2)) * sm_scale, dim=-1), ve).squeeze(2)
    print(f"int8pv parity rel_l2 vs fp16 = {((out_i8pv.float() - ref2).norm() / ref2.norm()).item():.2e}\n")
    del q2, kf2, vf2, ki2, vi2, sv2, qp2, qsp2, mo2, ml2, ms2, out_i8pv, qe, ke, ve, ref2

    def measure_stats(fn, iters=50, warmup=15):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(warmup): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
        torch.cuda.current_stream().wait_stream(st)
        for _ in range(10): g.replay()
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

    q_pad_i8 = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.int8)
    q_sc_pad = torch.ones((b, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
    ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
    sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
    fo = torch.empty((b, h_q, d), device="cuda", dtype=torch.float16)

    q_sdpa = torch.randn((b, h_q, 1, d), device="cuda", dtype=torch.float16)
    ks = torch.randn((b, h_kv, s, d), device="cuda", dtype=torch.float16)
    vs = torch.randn((b, h_kv, s, d), device="cuda", dtype=torch.float16)
    med_sdpa, _, _ = measure_stats(lambda: F.scaled_dot_product_attention(q_sdpa, ks, vs, enable_gqa=True))
    del q_sdpa, ks, vs
    torch.cuda.empty_cache()
    print(f"sdpa_fp16 = {med_sdpa:.2f} us\n")
    print(f"{'pv':<7} {'sp':<4} {'bk':<4} {'nw':<3} {'st':<3} | {'s1+s2 med':<10} {'p10':<8} {'p90':<8} | {'s1 alone'}")

    best = None
    configs = []
    for pv_mode, kfn in [("fp16pv", _int8_tc_fp16pv_stage1), ("int8pv", _int8_tc_int8pv_stage1)]:
        for sp in [4, 5, 6, 8, 10, 12]:
            for nw in [2, 4]:
                for nst in [3, 4, 5]:
                    configs.append((pv_mode, kfn, sp, 64, nw, nst))
        # also check bk=32, 128 at st=4, 5 with nw=4
        for sp in [5, 8]:
            for bk in [32, 128]:
                for nst in [4, 5]:
                    configs.append((pv_mode, kfn, sp, bk, 4, nst))

    for pv_mode, kfn, sp, bk, nw, nst in configs:
        st_tok = math.ceil(s / sp)
        mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
        ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
        ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)

        def run_s1(kfn=kfn, sp=sp, st_tok=st_tok, bk=bk, nw=nw, nst=nst, mo16=mo16, ml16=ml16, ms16=ms16):
            kfn[(b * h_kv * sp,)](
                q_pad_i8, q_sc_pad, ki8, vi8, sv, mo16, ml16, ms16,
                q_pad_i8.stride(0), q_pad_i8.stride(1), q_pad_i8.stride(2), q_pad_i8.stride(3),
                q_sc_pad.stride(0), q_sc_pad.stride(1), q_sc_pad.stride(2),
                ki8.stride(0), ki8.stride(1), ki8.stride(2), ki8.stride(3),
                vi8.stride(0), vi8.stride(1), vi8.stride(2), vi8.stride(3),
                sv.stride(0), sv.stride(1), sv.stride(2),
                mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                s, NUM_SPLITS=sp, SPLIT_TOKENS=st_tok, BLOCK_G=16, BLOCK_K=bk, BLOCK_D=128, num_warps=nw, num_stages=nst,
            )

        def run_12(run_s1=run_s1, sp=sp, mo16=mo16, ml16=ml16, ms16=ms16):
            run_s1()
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo16, ml16, ms16, fo,
                mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
                ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3),
                fo.stride(0), fo.stride(1), fo.stride(2), NUM_SPLITS=sp, BLOCK_D=128, num_warps=2,
            )

        try:
            med12, p10, p90 = measure_stats(run_12)
            med_s1, _, _ = measure_stats(run_s1)
            print(f"{pv_mode:<7} {sp:<4} {bk:<4} {nw:<3} {nst:<3} | {med12:<10.2f} {p10:<8.2f} {p90:<8.2f} | {med_s1:.2f}")
            if best is None or med12 < best[0]:
                best = (med12, pv_mode, sp, bk, nw, nst, med_s1)
        except Exception:
            pass

    print(f"\nbest: {best[0]:.2f} us ({best[1]}, sp={best[2]}, bk={best[3]}, nw={best[4]}, st={best[5]}, s1={best[6]:.2f} us)")

    ncu_bin = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    if os.path.exists(ncu_bin):
        _, b_pv, b_sp, b_bk, b_nw, b_nst, _ = best
        fn_name = "_int8_tc_fp16pv_stage1" if b_pv == "fp16pv" else "_int8_tc_int8pv_stage1"
        hp = "/tmp/run_tc_tune_ncu.py"
        with open(hp, "w") as f:
            f.write(f"""
import ctypes, math, sys, torch
sys.path.insert(0, "/tmp")
from int8_tc_tune_mod import {fn_name}
b, s, h_kv, d, sp = 32, 8192, 8, 128, {b_sp}
qp = torch.zeros((b, h_kv, 16, d), device="cuda", dtype=torch.int8)
qsp = torch.ones((b, h_kv, 16), device="cuda", dtype=torch.float32) * 0.01
ki8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
vi8 = torch.randint(-128, 127, (b, s, h_kv, d), device="cuda", dtype=torch.int8)
sv = torch.ones((b, s, h_kv), device="cuda", dtype=torch.float16) * 0.03
mo16 = torch.empty((b, h_kv, sp, 16, d), device="cuda", dtype=torch.float32)
ml16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
ms16 = torch.empty((b, h_kv, sp, 16), device="cuda", dtype=torch.float32)
def launch():
    {fn_name}[(b * h_kv * sp,)](
        qp, qsp, ki8, vi8, sv, mo16, ml16, ms16,
        qp.stride(0), qp.stride(1), qp.stride(2), qp.stride(3), qsp.stride(0), qsp.stride(1), qsp.stride(2),
        ki8.stride(0), ki8.stride(1), ki8.stride(2), ki8.stride(3), vi8.stride(0), vi8.stride(1), vi8.stride(2), vi8.stride(3),
        sv.stride(0), sv.stride(1), sv.stride(2), mo16.stride(0), mo16.stride(1), mo16.stride(2), mo16.stride(3), mo16.stride(4),
        ml16.stride(0), ml16.stride(1), ml16.stride(2), ml16.stride(3), s,
        NUM_SPLITS=sp, SPLIT_TOKENS=math.ceil(s / sp), BLOCK_G=16, BLOCK_K={b_bk}, BLOCK_D=128, num_warps={b_nw}, num_stages={b_nst},
    )
launch(); torch.cuda.synchronize()
l2_flush = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device="cuda"); l2_flush.zero_(); torch.cuda.synchronize()
cudart = ctypes.CDLL("libcudart.so")
cudart.cudaProfilerStart()
launch(); torch.cuda.synchronize()
cudart.cudaProfilerStop()
""")
        nres = subprocess.run(
            [ncu_bin, "--clock-control", "none", "--profile-from-start", "off", "--target-processes", "all",
             "--section", "SpeedOfLight", "--section", "ComputeWorkloadAnalysis",
             "--section", "MemoryWorkloadAnalysis", "--section", "WarpStateStats", "--section", "InstructionStats",
             sys.executable, hp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        print(nres.stdout)


@app.local_entrypoint()
def main(gpu: str = "B200"):
    run_tune.with_options(gpu=gpu).remote()