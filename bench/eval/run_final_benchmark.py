import os, sys, modal

app = modal.App("final-benchmark-suite")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("torch", "triton", "ninja", "matplotlib", "numpy")
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
    .add_local_dir("bench", remote_path="/root/repo/bench", ignore=["**/__pycache__", "results*", "plots*"])
)

@app.function(image=image, timeout=450)
def run_eval_suite():
    import csv, io, math, shutil, subprocess, tempfile, torch
    import torch.nn.functional as F
    import triton
    import triton.language as tl
    from torch.utils.cpp_extension import load

    repo_root = "/root/repo"
    sys.path.insert(0, repo_root)
    os.chdir(repo_root)

    from src.simt_attn import _simt_split_kv_stage1_kernel, _simt_split_kv_stage2_kernel
    from src.scale_free_int8_attn import _int32_packed_fused_sk_vtok_stage1_kernel

    @triton.jit
    def _padded_tc_g_stage1_kernel(
        Q_ptr, K_ptr, V_ptr, Mid_Out_ptr, Mid_Lse_ptr, Mid_Sum_ptr,
        stride_qb, stride_qhkv, stride_qg, stride_qd,
        stride_kb, stride_ks, stride_khkv, stride_kd,
        stride_vb, stride_vs, stride_vhkv, stride_vd,
        stride_ob, stride_ohkv, stride_osplit, stride_og, stride_od,
        stride_sb, stride_shkv, stride_ssplit, stride_sg,
        seq_len, sm_scale,
        G_VAL: tl.constexpr, BLOCK_G: tl.constexpr,
        NUM_SPLITS: tl.constexpr, SPLIT_TOKENS: tl.constexpr,
        BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0); split_idx = pid % NUM_SPLITS; rem = pid // NUM_SPLITS; h_kv = rem % 8; b = rem // 8
        tok_start = split_idx * SPLIT_TOKENS; tok_end = tl.minimum(tok_start + SPLIT_TOKENS, seq_len)
        g_offsets = tl.arange(0, BLOCK_G); d_offsets = tl.arange(0, BLOCK_D)

        q_ptrs = Q_ptr + b * stride_qb + h_kv * stride_qhkv + g_offsets[:, None] * stride_qg + d_offsets[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=g_offsets[:, None] < G_VAL, other=0.0)

        m = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32); l = tl.zeros([BLOCK_G], dtype=tl.float32); acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)
        for t_base in range(tok_start, tok_end, BLOCK_K):
            tok_idx = t_base + tl.arange(0, BLOCK_K); mask_k = tok_idx < tok_end
            k_ptrs = K_ptr + b * stride_kb + tok_idx[:, None] * stride_ks + h_kv * stride_khkv + d_offsets[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=mask_k[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale; s = tl.where(mask_k[None, :], s, -float("inf"))
            v_ptrs = V_ptr + b * stride_vb + tok_idx[:, None] * stride_vs + h_kv * stride_vhkv + d_offsets[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=mask_k[:, None], other=0.0)
            new_m = tl.maximum(m, tl.max(s, axis=1)); alpha = tl.exp(m - new_m); p = tl.where(mask_k[None, :], tl.exp(s - new_m[:, None]), 0.0)
            l = l * alpha + tl.sum(p, axis=1); acc = tl.dot(p.to(tl.float16), v, acc * alpha[:, None]); m = new_m
        tl.store(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + split_idx * stride_osplit + g_offsets[:, None] * stride_og + d_offsets[None, :] * stride_od, acc, mask=g_offsets[:, None] < G_VAL)
        tl.store(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offsets * stride_sg, m, mask=g_offsets < G_VAL)
        tl.store(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + split_idx * stride_ssplit + g_offsets * stride_sg, l, mask=g_offsets < G_VAL)

    @triton.jit
    def _fp16_kv_write_kernel(
        K_new_ptr, V_new_ptr, K_cache_ptr, V_cache_ptr,
        stride_knb, stride_kns, stride_knh, stride_knd,
        stride_vnb, stride_vns, stride_vnh, stride_vnd,
        stride_kcb, stride_kcs, stride_kch, stride_kcd,
        stride_vcb, stride_vcs, stride_vch, stride_vcd,
        num_new_tokens, write_pos,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        h_kv = pid % 8
        b = pid // 8
        d_off = tl.arange(0, BLOCK_D)

        k_val = tl.load(K_new_ptr + b * stride_knb + 0 * stride_kns + h_kv * stride_knh + d_off * stride_knd)
        v_val = tl.load(V_new_ptr + b * stride_vnb + 0 * stride_vns + h_kv * stride_vnh + d_off * stride_vnd)

        tl.store(K_cache_ptr + b * stride_kcb + write_pos * stride_kcs + h_kv * stride_kch + d_off * stride_kcd, k_val)
        tl.store(V_cache_ptr + b * stride_vcb + write_pos * stride_vcs + h_kv * stride_vch + d_off * stride_vcd, v_val)

    @triton.jit
    def _quantize_kv_write_kernel(
        K_new_ptr, V_new_ptr, S_k_ptr,
        K_cache_ptr, V_cache_ptr, S_v_tok_ptr,
        stride_knb, stride_kns, stride_knh, stride_knd,
        stride_vnb, stride_vns, stride_vnh, stride_vnd,
        stride_skh, stride_skd,
        stride_kcb, stride_kcs, stride_kch, stride_kcd,
        stride_vcb, stride_vcs, stride_vch, stride_vcd,
        stride_svb, stride_svs, stride_svh,
        num_new_tokens, write_pos,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        h_kv = pid % 8
        b = pid // 8
        d_off = tl.arange(0, BLOCK_D)

        k_val = tl.load(K_new_ptr + b * stride_knb + 0 * stride_kns + h_kv * stride_knh + d_off * stride_knd).to(tl.float32)
        v_val = tl.load(V_new_ptr + b * stride_vnb + 0 * stride_vns + h_kv * stride_vnh + d_off * stride_vnd).to(tl.float32)
        s_k = tl.load(S_k_ptr + h_kv * stride_skh + d_off * stride_skd).to(tl.float32)

        # Quantize K using static per-channel scale
        k_q = tl.extra.cuda.libdevice.rint(k_val / s_k)
        k_q = tl.clamp(k_q, -128.0, 127.0).to(tl.int8)

        # Quantize V using dynamic per-token scalar absmax scale
        v_amax = tl.max(tl.abs(v_val), axis=0)
        s_v = tl.maximum(v_amax / 127.0, 1e-8)
        v_q = tl.extra.cuda.libdevice.rint(v_val / s_v)
        v_q = tl.clamp(v_q, -128.0, 127.0).to(tl.int8)

        tl.store(K_cache_ptr + b * stride_kcb + write_pos * stride_kcs + h_kv * stride_kch + d_off * stride_kcd, k_q)
        tl.store(V_cache_ptr + b * stride_vcb + write_pos * stride_vcs + h_kv * stride_vch + d_off * stride_vcd, v_q)
        tl.store(S_v_tok_ptr + b * stride_svb + write_pos * stride_svs + h_kv * stride_svh, s_v.to(tl.float16))

    @triton.jit
    def _generic_stage2_kernel(Mid_Out_ptr, Mid_Lse_ptr, Mid_Sum_ptr, Final_Out_ptr, stride_ob, stride_ohkv, stride_osplit, stride_og, stride_od, stride_sb, stride_shkv, stride_ssplit, stride_sg, stride_fb, stride_fhq, stride_fd, G_VAL: tl.constexpr, NUM_SPLITS: tl.constexpr, BLOCK_D: tl.constexpr):
        pid = tl.program_id(0); hq = pid % (8 * G_VAL); b = pid // (8 * G_VAL); h_kv = hq // G_VAL; g = hq % G_VAL; d_off = tl.arange(0, BLOCK_D)
        m_acc, l_acc = -float("inf"), 0.0; out_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for s in range(NUM_SPLITS):
            m_s = tl.load(Mid_Lse_ptr + b * stride_sb + h_kv * stride_shkv + s * stride_ssplit + g * stride_sg)
            l_s = tl.load(Mid_Sum_ptr + b * stride_sb + h_kv * stride_shkv + s * stride_ssplit + g * stride_sg)
            o_s = tl.load(Mid_Out_ptr + b * stride_ob + h_kv * stride_ohkv + s * stride_osplit + g * stride_og + d_off * stride_od)
            m_new = tl.maximum(m_acc, m_s); alpha, beta = tl.exp(m_acc - m_new), tl.exp(m_s - m_new)
            l_acc = l_acc * alpha + l_s * beta; out_acc = out_acc * alpha + o_s * beta; m_acc = m_new
        tl.store(Final_Out_ptr + b * stride_fb + hq * stride_fhq + d_off * stride_fd, (out_acc / l_acc).to(tl.float16))

    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    dev = "cuda:0"
    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    cuda_ver = torch.version.cuda or "unknown"
    modal_image_id = os.environ.get("MODAL_IMAGE_ID", "unknown")
    smi_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=driver_version,clocks.current.graphics,clocks.current.memory,clocks_throttle_reasons.applications_clocks_setting",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().split(", ")
    driver_ver, gfx_clk, mem_clk = smi_out[0], smi_out[1], smi_out[2]
    clocks_locked = "locked" if smi_out[3].strip().lower() == "active" else "unlocked"
    major, minor = torch.cuda.get_device_capability(0)
    nvcc_codes = subprocess.run(["nvcc", "--list-gpu-code"], stdout=subprocess.PIPE, text=True).stdout
    target_sm = f"sm_{major}{minor}"
    arch_flag = f"-arch={target_sm}" if target_sm in nvcc_codes else "-arch=sm_90"
    dp4a_ext = load(name=f"dp4a_final_sm{major}{minor}", sources=["/root/repo/src/cuda/dp4a_kernels.cu", "/root/repo/src/cuda/dp4a_bind.cpp"], extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag], verbose=False)

    def benchmark_kernel(fn, iters=100, warmup=25):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(warmup): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
        torch.cuda.current_stream().wait_stream(st)
        for _ in range(20): g.replay()
        torch.cuda.synchronize()
        latencies = []
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            latencies.append(e0.elapsed_time(e1) * 1000.0)
        del g; t = torch.tensor(latencies)
        return t.median().item(), torch.quantile(t, 0.10).item(), torch.quantile(t, 0.90).item(), t.min().item(), t.max().item()

    test_cases = [(1, 8192, 64), (32, 8192, 2)]
    csv_rows = []
    for b, s, sp in test_cases:
        h_q, h_kv, d = 24, 8, 128; sm_scale = 1.0 / math.sqrt(d)
        torch.manual_seed(42)
        q = torch.randn((b, h_q, d), device=dev, dtype=torch.float16)
        k_fp16 = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
        v_fp16 = torch.randn((b, s, h_kv, d), device=dev, dtype=torch.float16)
        k_new, v_new = k_fp16[:, s-1:s, :, :].contiguous(), v_fp16[:, s-1:s, :, :].contiguous()
        s_k = (k_fp16.abs().amax(dim=(0, 1)) / 127.0).float().contiguous()
        k_int8 = torch.clamp(torch.round(k_fp16 / s_k.view(1, 1, h_kv, d)), -128, 127).to(torch.int8).contiguous()
        s_v_tok = (v_fp16.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).half().contiguous()
        v_int8 = torch.clamp(torch.round(v_fp16 / s_v_tok.unsqueeze(-1)), -128, 127).to(torch.int8).contiguous()
        k_i32, v_i32 = k_int8.view(torch.int32), v_int8.view(torch.int32)
        q_simt = q.view(b, h_kv, 3, d).contiguous()
        q_pad = torch.zeros((b, h_kv, 16, d), device=dev, dtype=torch.float16); q_pad[:, :, :3, :] = q_simt
        q_sdpa = q.view(b, h_q, 1, d); k_sdpa = k_fp16.transpose(1, 2).contiguous(); v_sdpa = v_fp16.transpose(1, 2).contiguous()
        st = math.ceil(s / sp)
        mo_tc = torch.empty((b, h_kv, sp, 16, d), device=dev, dtype=torch.float32); ml_tc = torch.empty((b, h_kv, sp, 16), device=dev, dtype=torch.float32); ms_tc = torch.empty((b, h_kv, sp, 16), device=dev, dtype=torch.float32)
        mo_s = torch.empty((b, h_kv, sp, 3, d), device=dev, dtype=torch.float32); ml_s = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32); ms_s = torch.empty((b, h_kv, sp, 3), device=dev, dtype=torch.float32)
        fo = torch.empty((b, h_q, d), device=dev, dtype=torch.float16); qi8_b = torch.empty((b, h_kv, 3, d), device=dev, dtype=torch.int8); qsc_b = torch.empty((b, h_kv, 3), device=dev, dtype=torch.float32)

        def write_fp16(): _fp16_kv_write_kernel[(b * h_kv,)](k_new, v_new, k_fp16, v_fp16, k_new.stride(0), k_new.stride(1), k_new.stride(2), k_new.stride(3), v_new.stride(0), v_new.stride(1), v_new.stride(2), v_new.stride(3), k_fp16.stride(0), k_fp16.stride(1), k_fp16.stride(2), k_fp16.stride(3), v_fp16.stride(0), v_fp16.stride(1), v_fp16.stride(2), v_fp16.stride(3), 1, s-1, BLOCK_D=128, num_warps=1)
        def write_int8(): _quantize_kv_write_kernel[(b * h_kv,)](k_new, v_new, s_k, k_int8, v_int8, s_v_tok, k_new.stride(0), k_new.stride(1), k_new.stride(2), k_new.stride(3), v_new.stride(0), v_new.stride(1), v_new.stride(2), v_new.stride(3), s_k.stride(0), s_k.stride(1), k_int8.stride(0), k_int8.stride(1), k_int8.stride(2), k_int8.stride(3), v_int8.stride(0), v_int8.stride(1), v_int8.stride(2), v_int8.stride(3), s_v_tok.stride(0), s_v_tok.stride(1), s_v_tok.stride(2), 1, s-1, BLOCK_D=128, num_warps=1)
        def run_tc():
            _padded_tc_g_stage1_kernel[(b * h_kv * sp,)](
                q_pad, k_fp16, v_fp16, mo_tc, ml_tc, ms_tc,
                q_pad.stride(0), q_pad.stride(1), q_pad.stride(2), q_pad.stride(3),
                k_fp16.stride(0), k_fp16.stride(1), k_fp16.stride(2), k_fp16.stride(3),
                v_fp16.stride(0), v_fp16.stride(1), v_fp16.stride(2), v_fp16.stride(3),
                mo_tc.stride(0), mo_tc.stride(1), mo_tc.stride(2), mo_tc.stride(3), mo_tc.stride(4),
                ml_tc.stride(0), ml_tc.stride(1), ml_tc.stride(2), ml_tc.stride(3),
                s, sm_scale, 3, 16, sp, st, 32, 128, num_warps=4, num_stages=2,
            )
            _generic_stage2_kernel[(b * h_q,)](
                mo_tc, ml_tc, ms_tc, fo,
                mo_tc.stride(0), mo_tc.stride(1), mo_tc.stride(2), mo_tc.stride(3), mo_tc.stride(4),
                ml_tc.stride(0), ml_tc.stride(1), ml_tc.stride(2), ml_tc.stride(3),
                fo.stride(0), fo.stride(1), fo.stride(2),
                3, sp, 128, num_warps=2,
            )

        def run_simt():
            _simt_split_kv_stage1_kernel[(b * h_kv * sp,)](
                q_simt, k_fp16, v_fp16, mo_s, ml_s, ms_s,
                q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                k_fp16.stride(0), k_fp16.stride(1), k_fp16.stride(2), k_fp16.stride(3),
                v_fp16.stride(0), v_fp16.stride(1), v_fp16.stride(2), v_fp16.stride(3),
                mo_s.stride(0), mo_s.stride(1), mo_s.stride(2), mo_s.stride(3), mo_s.stride(4),
                ml_s.stride(0), ml_s.stride(1), ml_s.stride(2), ml_s.stride(3),
                s, sm_scale, sp, st, 16, 128, num_warps=1, num_stages=1,
            )
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo_s, ml_s, ms_s, fo,
                mo_s.stride(0), mo_s.stride(1), mo_s.stride(2), mo_s.stride(3), mo_s.stride(4),
                ml_s.stride(0), ml_s.stride(1), ml_s.stride(2), ml_s.stride(3),
                fo.stride(0), fo.stride(1), fo.stride(2),
                sp, 128, num_warps=2,
            )

        def run_ti8():
            _int32_packed_fused_sk_vtok_stage1_kernel[(b * h_kv * sp,)](
                q_simt, s_k, k_i32, v_i32, s_v_tok, mo_s, ml_s, ms_s,
                q_simt.stride(0), q_simt.stride(1), q_simt.stride(2), q_simt.stride(3),
                s_k.stride(0), s_k.stride(1),
                k_i32.stride(0), k_i32.stride(1), k_i32.stride(2), k_i32.stride(3),
                v_i32.stride(0), v_i32.stride(1), v_i32.stride(2), v_i32.stride(3),
                s_v_tok.stride(0), s_v_tok.stride(1), s_v_tok.stride(2),
                mo_s.stride(0), mo_s.stride(1), mo_s.stride(2), mo_s.stride(3), mo_s.stride(4),
                ml_s.stride(0), ml_s.stride(1), ml_s.stride(2), ml_s.stride(3),
                s, sm_scale, sp, st, 16, 32, num_warps=1, num_stages=1,
            )
            _simt_split_kv_stage2_kernel[(b * h_q,)](
                mo_s, ml_s, ms_s, fo,
                mo_s.stride(0), mo_s.stride(1), mo_s.stride(2), mo_s.stride(3), mo_s.stride(4),
                ml_s.stride(0), ml_s.stride(1), ml_s.stride(2), ml_s.stride(3),
                fo.stride(0), fo.stride(1), fo.stride(2),
                sp, 128, num_warps=2,
            )      
        def run_dp4a():
            dp4a_ext.launch_dp4a_gqa_attn(q_simt, s_k, k_int8, v_int8, s_v_tok, qi8_b, qsc_b, mo_s, ml_s, ms_s, fo, sp)

        for kname, fn, is_wr in [("padded_tc", run_tc, True), ("simt_fp16", run_simt, True), ("triton_int8", run_ti8, True), ("cuda_dp4a", run_dp4a, True)]:
            wr_fn = (lambda f=fn, wr=(write_fp16 if "int" not in kname else write_int8): (wr(), f())) if is_wr else fn
            med, p10, p90, mn, mx = benchmark_kernel(wr_fn, iters=100, warmup=25)
            csv_rows.append([gpu_name, driver_ver, cuda_ver, gfx_clk, mem_clk, clocks_locked, modal_image_id, b, s, sp, kname, round(med, 2), round(p10, 2), round(p90, 2)])

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["gpu", "driver", "cuda", "gfx_clk", "mem_clk", "clocks_locked", "modal_image_id", "batch", "seq_len", "splits", "kernel", "median_us", "p10_us", "p90_us"])
    writer.writerows(csv_rows)
    return buf.getvalue()


@app.local_entrypoint()
def main(gpu: str = "B200"):
    csv_data = run_eval_suite.with_options(gpu=gpu).remote()
    os.makedirs("results/cross_arch", exist_ok=True)
    gpu_tag = gpu.strip().lower().replace(":", "_")
    out_path = f"results/cross_arch/final_protocol_benchmarks_{gpu_tag}.csv"
    with open(out_path, "w", newline="") as f:
        f.write(csv_data)
    print(f"Saved {out_path} locally")
