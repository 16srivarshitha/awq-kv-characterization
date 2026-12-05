import inspect
import math
import statistics
import modal

app = modal.App("vllm-031-paged-microbench")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .pip_install("uv", "ninja")
    .run_commands(
        "uv pip install --system "
        "\"https://github.com/vllm-project/vllm/releases/download/v0.31.0/vllm-0.31.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl\" "
        "--index-strategy unsafe-best-match "
        "--extra-index-url https://download.pytorch.org/whl/cu129",
        "uv pip install --system --reinstall --no-deps torchcodec "
        "--index-url https://download.pytorch.org/whl/cu129",
    )
    .add_local_dir("src", remote_path="/root/repo/src", ignore=["**/__pycache__"])
)


@app.function(image=image, timeout=900)
def run_step1():
    import sys
    sys.path.insert(0, "/root/repo")

    import torch
    import torch.nn.functional as F
    import vllm
    import vllm.envs as vllm_envs
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionMetadata,
        TritonAttentionMetadataBuilder,
    )
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode
    from src.vllm_dp4a_backend import DP4APagedAttentionImpl, get_paged_ext

    device = torch.device("cuda")
    dtype = torch.float16
    H_Q, H_KV, D, BLK = 24, 8, 128, 16
    sm_scale = 1.0 / math.sqrt(D)
    print(f"GPU: {torch.cuda.get_device_name(0)}, SMs: {torch.cuda.get_device_properties(0).multi_processor_count}")

    # ------------------------------------------------------------------
    # 0. Inspect exact vLLM 0.31.0 APIs for Steps 2-4
    # ------------------------------------------------------------------
    print("\n=== 0. vLLM 0.31.0 API Signatures ===")
    print("vllm.__version__:", vllm.__version__)
    print("LLM.__init__:", inspect.signature(vllm.LLM.__init__))
    if hasattr(vllm.config, "AttentionConfig"):
        print("AttentionConfig:", inspect.signature(vllm.config.AttentionConfig))
    print("Has VLLM_ATTENTION_BACKEND:", hasattr(vllm_envs, "VLLM_ATTENTION_BACKEND"))
    print("Has VLLM_ENABLE_V1_MULTIPROCESSING:", hasattr(vllm_envs, "VLLM_ENABLE_V1_MULTIPROCESSING"))

    class DummyLayer(torch.nn.Module):
        layer_name = "model.layers.0.self_attn.attn"

    layer = DummyLayer()

    # ------------------------------------------------------------------
    # 1. Ragged-batch parity (rel_l2_err + max_abs_err vs original FP16 KV)
    #    & CUDA graph capture/replay bit-exactness
    # ------------------------------------------------------------------
    print("\n=== 1. Ragged Parity & CUDA Graph Check ===")
    torch.manual_seed(0)
    ragged_lens = [1, 15, 17, 513, 8192]  # non-block-multiples, short+long mix, splits past seq_len
    B_rag = len(ragged_lens)
    total_pages_rag = sum((s + BLK - 1) // BLK for s in ragged_lens)
    max_pages_rag = (max(ragged_lens) + BLK - 1) // BLK

    impl = DP4APagedAttentionImpl(
        num_heads=H_Q, head_size=D, scale=sm_scale, num_kv_heads=H_KV,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="int8_per_token_head",
    )
    kv_rag = torch.empty((total_pages_rag + 32, BLK, H_KV, 264), dtype=torch.int8, device=device).transpose(1, 2)

    perm_rag = torch.randperm(total_pages_rag + 32, dtype=torch.int32, device=device)
    bt_rag = torch.zeros((B_rag, max_pages_rag), dtype=torch.int32, device=device)
    k_hist, v_hist, slots_list = [], [], []
    cursor = 0
    for b_idx, slen in enumerate(ragged_lens):
        n_pg = (slen + BLK - 1) // BLK
        bt_rag[b_idx, :n_pg] = perm_rag[cursor:cursor + n_pg]
        cursor += n_pg
        kh = torch.randn((slen, H_KV, D), dtype=dtype, device=device) * 0.5
        kh[:, :, 0] *= 20.0
        kh[:, :, 13] *= 12.0
        vh = torch.randn((slen, H_KV, D), dtype=dtype, device=device) * 0.5
        k_hist.append(kh)
        v_hist.append(vh)
        pos = torch.arange(slen, device=device)
        slots_list.append(bt_rag[b_idx, pos // BLK].to(torch.int64) * BLK + (pos % BLK))

    # Calibrate s_k over ragged K history
    s_k = (torch.cat(k_hist, dim=0).abs().float().amax(dim=0) / 127.0).clamp(min=1e-5)
    impl._s_k = s_k

    # Populate paged INT8 cache using quantize-on-write
    k_all = torch.cat(k_hist, dim=0)
    v_all = torch.cat(v_hist, dim=0)
    slots_all = torch.cat(slots_list, dim=0)
    impl.do_kv_cache_update(layer, k_all, v_all, kv_rag, slots_all)

    # Decode step on ragged lengths (each sequence gets 1 new token -> [2, 16, 18, 514, 8193] or decode over existing [1,15,17,513,8192])
    # Test decode directly against the stored [1, 15, 17, 513, 8192] cache using a fresh query
    q_rag = torch.randn((B_rag, H_Q, D), dtype=dtype, device=device) * 0.5
    out_rag = torch.empty_like(q_rag)
    q_start_dec = torch.arange(0, B_rag + 1, dtype=torch.int32, device=device)
    meta_rag_dec = TritonAttentionMetadata(
        num_actual_tokens=B_rag, max_query_len=1, query_start_loc=q_start_dec,
        max_seq_len=max(ragged_lens), seq_lens=torch.tensor(ragged_lens, dtype=torch.int32, device=device),
        block_table=bt_rag, slot_mapping=torch.zeros(B_rag, dtype=torch.int64, device=device),
        seq_threshold_3D=None, num_par_softmax_segments=None,
        softmax_segm_output=None, softmax_segm_max=None, softmax_segm_expsum=None,
        causal=True, use_cascade=False, common_prefix_len=0,
        cu_prefix_query_lens=None, prefix_kv_lens=None, suffix_kv_lens=None,
    )
    impl.forward(layer, q_rag, k_all[:B_rag], v_all[:B_rag], kv_rag, meta_rag_dec, out_rag)

    def dequant_seq(b_idx, slen):
        n_pg = (slen + BLK - 1) // BLK
        pgs = bt_rag[b_idx, :n_pg]
        k_i8 = impl._k_cache_i8[pgs].reshape(-1, H_KV, D)[:slen]
        v_i8 = impl._v_cache_i8[pgs].reshape(-1, H_KV, D)[:slen]
        sv_f = impl._sv_cache_f32[pgs].reshape(-1, H_KV)[:slen]
        k_deq = (k_i8.float() * s_k.unsqueeze(0)).to(dtype)
        v_deq = (v_i8.float() * sv_f.unsqueeze(-1)).to(dtype)
        return k_deq, v_deq

    for b_idx, slen in enumerate(ragged_lens):
        ref = F.scaled_dot_product_attention(
            q_rag[b_idx:b_idx+1].transpose(0, 1).unsqueeze(0),
            k_hist[b_idx].transpose(0, 1).unsqueeze(0),
            v_hist[b_idx].transpose(0, 1).unsqueeze(0),
            is_causal=False, scale=sm_scale, enable_gqa=True,
        ).squeeze(0).transpose(0, 1)
        k_deq, v_deq = dequant_seq(b_idx, slen)
        ref_deq = F.scaled_dot_product_attention(
            q_rag[b_idx:b_idx+1].transpose(0, 1).unsqueeze(0),
            k_deq.transpose(0, 1).unsqueeze(0),
            v_deq.transpose(0, 1).unsqueeze(0),
            is_causal=False, scale=sm_scale, enable_gqa=True,
        ).squeeze(0).transpose(0, 1)

        got = out_rag[b_idx:b_idx+1]
        rel_fp16 = ((got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-8)).item()
        rel_deq = ((got.float() - ref_deq.float()).norm() / ref_deq.float().norm().clamp(min=1e-8)).item()
        max_abs = (got.float() - ref.float()).abs().max().item()
        ref_rms = ref.float().pow(2).mean().sqrt().item()
        print(f"  Decode seq_len={slen:4d}: rel_dequant={rel_deq:.5f}, rel_fp16={rel_fp16:.5f}, max_abs={max_abs:.5f}, ref_rms={ref_rms:.4f}")
        assert rel_deq < 0.03 and rel_fp16 < 0.05


    # Check prefill parity on seq 8192 (using is_causal=True, attn_mask=None so SDPA uses flash)
    q_pre_8k = torch.randn((8192, H_Q, D), dtype=dtype, device=device) * 0.5
    out_pre_8k = torch.empty_like(q_pre_8k)
    meta_pre_8k = TritonAttentionMetadata(
        num_actual_tokens=8192, max_query_len=8192,
        query_start_loc=torch.tensor([0, 8192], dtype=torch.int32, device=device),
        max_seq_len=8192, seq_lens=torch.tensor([8192], dtype=torch.int32, device=device),
        block_table=bt_rag[4:5], slot_mapping=slots_list[4],
        seq_threshold_3D=None, num_par_softmax_segments=None,
        softmax_segm_output=None, softmax_segm_max=None, softmax_segm_expsum=None,
        causal=True, use_cascade=False, common_prefix_len=0,
        cu_prefix_query_lens=None, prefix_kv_lens=None, suffix_kv_lens=None,
    )
    impl.forward(layer, q_pre_8k, k_hist[4], v_hist[4], kv_rag, meta_pre_8k, out_pre_8k)
    ref_pre_8k = F.scaled_dot_product_attention(
        q_pre_8k.transpose(0, 1).unsqueeze(0),
        k_hist[4].transpose(0, 1).unsqueeze(0),
        v_hist[4].transpose(0, 1).unsqueeze(0),
        is_causal=True, scale=sm_scale, enable_gqa=True,
    ).squeeze(0).transpose(0, 1)
    k_deq_8k, v_deq_8k = dequant_seq(4, 8192)
    ref_deq_8k = F.scaled_dot_product_attention(
        q_pre_8k.transpose(0, 1).unsqueeze(0),
        k_deq_8k.transpose(0, 1).unsqueeze(0),
        v_deq_8k.transpose(0, 1).unsqueeze(0),
        is_causal=True, scale=sm_scale, enable_gqa=True,
    ).squeeze(0).transpose(0, 1)
    rel_fp16_pre = ((out_pre_8k.float() - ref_pre_8k.float()).norm() / ref_pre_8k.float().norm()).item()
    rel_deq_pre = ((out_pre_8k.float() - ref_deq_8k.float()).norm() / ref_deq_8k.float().norm()).item()
    print(f"  Prefill seq_len=8192: rel_dequant={rel_deq_pre:.5f}, rel_fp16={rel_fp16_pre:.5f}, max_abs={(out_pre_8k - ref_pre_8k).abs().max().item():.5f}")
    assert rel_deq_pre < 0.03 and rel_fp16_pre < 0.05

    # Check prefill parity on seq 8192 (using is_causal=True, attn_mask=None so SDPA uses flash)
    q_pre_8k = torch.randn((8192, H_Q, D), dtype=dtype, device=device) * 0.5
    out_pre_8k = torch.empty_like(q_pre_8k)
    meta_pre_8k = TritonAttentionMetadata(
        num_actual_tokens=8192, max_query_len=8192,
        query_start_loc=torch.tensor([0, 8192], dtype=torch.int32, device=device),
        max_seq_len=8192, seq_lens=torch.tensor([8192], dtype=torch.int32, device=device),
        block_table=bt_rag[4:5], slot_mapping=slots_list[4],
        seq_threshold_3D=None, num_par_softmax_segments=None,
        softmax_segm_output=None, softmax_segm_max=None, softmax_segm_expsum=None,
        causal=True, use_cascade=False, common_prefix_len=0,
        cu_prefix_query_lens=None, prefix_kv_lens=None, suffix_kv_lens=None,
    )
    impl.forward(layer, q_pre_8k, k_hist[4], v_hist[4], kv_rag, meta_pre_8k, out_pre_8k)
    ref_pre_8k = F.scaled_dot_product_attention(
        q_pre_8k.transpose(0, 1).unsqueeze(0),
        k_hist[4].transpose(0, 1).unsqueeze(0),
        v_hist[4].transpose(0, 1).unsqueeze(0),
        is_causal=True, scale=sm_scale, enable_gqa=True,
    ).squeeze(0).transpose(0, 1)
    rel_l2_pre = ((out_pre_8k.float() - ref_pre_8k.float()).norm() / ref_pre_8k.float().norm()).item()
    print(f"  Prefill seq_len=8192: rel_l2={rel_l2_pre:.5f}, max_abs={(out_pre_8k - ref_pre_8k).abs().max().item():.5f}")
    assert rel_l2_pre < 0.02

    # Check CUDA graph capture & bit-exact replay (also test decode write + forward)
    out_eager = out_rag.clone()
    out_graph = torch.empty_like(q_rag)
    k_new = torch.randn((B_rag, H_KV, D), dtype=dtype, device=device) * 0.5
    v_new = torch.randn((B_rag, H_KV, D), dtype=dtype, device=device) * 0.5
    dummy_slots = torch.full((B_rag,), -1, dtype=torch.int64, device=device)  # test graph capture of update+forward
    meta_rag_dec.slot_mapping = dummy_slots

    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        impl.do_kv_cache_update(layer, k_new, v_new, kv_rag, dummy_slots)
        impl.forward(layer, q_rag, k_new, v_new, kv_rag, meta_rag_dec, out_graph)
    g.replay()
    torch.cuda.synchronize()
    cg_diff = (out_graph - out_eager).abs().max().item()
    print(f"  CUDA graph capture+replay max diff vs eager: {cg_diff:.6f}")
    assert cg_diff == 0.0

    del kv_rag, k_all, v_all, k_hist, v_hist, q_pre_8k, out_pre_8k, ref_pre_8k
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Paged Decode Microbenchmark (page_size=16, S=8192, B=32 and B=1)
    # ------------------------------------------------------------------
    try:
        import flashinfer
        has_flashinfer = True
        print(f"\nFlashInfer version: {getattr(flashinfer, '__version__', 'unknown')}")
    except ImportError:
        has_flashinfer = False
        print("\nWARNING: flashinfer not installed; skipping FlashInfer baseline.")

    ext = get_paged_ext()
    S = 8192
    pages_per_seq = S // BLK  # 512

    def bench_graph(fn_list, warmup_eager=20, warmup_graph=15, iters=60):
        # fn_list cycles cold-L2 buffers inside one CUDA graph capture
        n_bufs = len(fn_list)
        for _ in range(warmup_eager):
            fn_list[0]()
        torch.cuda.synchronize()

        g_bench = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bench):
            for fn in fn_list:
                fn()
        for _ in range(warmup_graph):
            g_bench.replay()
        torch.cuda.synchronize()

        times_us = []
        for _ in range(iters):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            g_bench.replay()
            e_ev.record()
            e_ev.synchronize()
            times_us.append((s_ev.elapsed_time(e_ev) * 1000.0) / n_bufs)
        times_us.sort()
        med = statistics.median(times_us)
        p10 = times_us[int(0.10 * len(times_us))]
        p90 = times_us[int(0.90 * len(times_us))]
        return med, p10, p90

    for B in (32, 1):
        print(f"\n=== 2. Cold-L2 Paged Decode Benchmark (B={B}, S={S}, page_size={BLK}) ===")
        n_bufs = 3 if B == 32 else 8  # > 2.2x 50MB L2 for B=1; ~3GB for B=32 on 80GB H100
        blocks_per_buf = B * pages_per_seq

        q = torch.randn((B, H_Q, D), dtype=dtype, device=device)
        out = torch.empty_like(q)
        seq_lens = torch.full((B,), S, dtype=torch.int32, device=device)
        q_start = torch.arange(0, B + 1, dtype=torch.int32, device=device)
        s_k_buf = torch.full((H_KV, D), 0.1, dtype=torch.float32, device=device)

        # Shared DP4A workspaces
        qi8 = torch.empty((B, H_KV, 3, D), dtype=torch.int8, device=device)
        qsc = torch.empty((B, H_KV, 3), dtype=torch.float32, device=device)
        mid_out = torch.empty((B, H_KV, 32, 3, D), dtype=torch.float32, device=device)
        mid_lse = torch.empty((B, H_KV, 32, 3), dtype=torch.float32, device=device)
        mid_sum = torch.empty((B, H_KV, 32, 3), dtype=torch.float32, device=device)

        # Allocate cold-L2 buffer pool for INT8 paged decode
        int8_bufs = []
        for _ in range(n_bufs):
            perm = torch.randperm(blocks_per_buf, dtype=torch.int32, device=device)
            bt = perm.view(B, pages_per_seq).contiguous()
            kc = torch.randint(-127, 127, (blocks_per_buf, BLK, H_KV, D), dtype=torch.int8, device=device)
            vc = torch.randint(-127, 127, (blocks_per_buf, BLK, H_KV, D), dtype=torch.int8, device=device)
            sv = torch.rand((blocks_per_buf, BLK, H_KV), dtype=torch.float32, device=device) * 0.05 + 0.01
            ks_ones = torch.ones((1, 1, 1), dtype=torch.float32, device=device).expand(blocks_per_buf, BLK, H_KV)
            int8_bufs.append((bt, kc, vc, sv, ks_ones))

        # A) Our dp4a_paged CUDA decode (sweep splits)
        best_dp4a = None
        for sp in (4, 8, 16, 32):
            fns = [
                (lambda bt=bt, kc=kc, vc=vc, sv=sv, sp=sp: ext.launch_dp4a_paged_decode(
                    q, s_k_buf, kc, vc, sv, bt, seq_lens,
                    qi8, qsc, mid_out[:, :, :sp], mid_lse[:, :, :sp], mid_sum[:, :, :sp],
                    out, sp, sm_scale,
                ))
                for (bt, kc, vc, sv, _) in int8_bufs
            ]
            med, p10, p90 = bench_graph(fns)
            print(f"  dp4a_paged (sp={sp:2d}): {med:7.2f} us  [p10={p10:7.2f}, p90={p90:7.2f}]")
            if best_dp4a is None or med < best_dp4a[0]:
                best_dp4a = (med, p10, p90, sp)

        # Measure quantize_and_write_paged_kv alone (B tokens/step)
        k_tok = torch.randn((B, H_KV, D), dtype=dtype, device=device)
        v_tok = torch.randn((B, H_KV, D), dtype=dtype, device=device)
        write_fns = [
            (lambda bt=bt, kc=kc, vc=vc, sv=sv: ext.quantize_and_write_paged_kv(
                k_tok, v_tok, s_k_buf, bt[:, 0].to(torch.int64) * BLK, kc, vc, sv
            ))
            for (bt, kc, vc, sv, _) in int8_bufs
        ]
        w_med, w_p10, w_p90 = bench_graph(write_fns)
        print(f"  quant_write_kv (B={B}): {w_med:7.2f} us  [p10={w_p10:7.2f}, p90={w_p90:7.2f}]")

        # B) vLLM stock unified_attention INT8_PER_TOKEN_HEAD (2D and 3D split-KV)
        segm_out = torch.empty((B, H_Q, 16, D), dtype=torch.float32, device=device)
        segm_max = torch.empty((B, H_Q, 16), dtype=torch.float32, device=device)
        segm_exp = torch.empty((B, H_Q, 16), dtype=torch.float32, device=device)
        best_tri_i8 = None
        for segs, thresh in [(None, None), (16, 1024)]:
            fns = [
                (lambda bt=bt, kc=kc, vc=vc, sv=sv, ks=ks, segs=segs, thresh=thresh: unified_attention(
                    q=q, k=kc, v=vc, out=out,
                    cu_seqlens_q=q_start, max_seqlen_q=1, seqused_k=seq_lens, max_seqlen_k=S,
                    softmax_scale=sm_scale, causal=True, window_size=(-1, -1),
                    block_table=bt, softcap=0.0, q_descale=None, k_descale=None, v_descale=None,
                    seq_threshold_3D=thresh, num_par_softmax_segments=segs,
                    softmax_segm_output=segm_out if segs else None,
                    softmax_segm_max=segm_max if segs else None,
                    softmax_segm_expsum=segm_exp if segs else None,
                    kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
                    k_scale_cache=ks, v_scale_cache=sv, use_td=False,
                ))
                for (bt, kc, vc, sv, ks) in int8_bufs
            ]
            med, p10, p90 = bench_graph(fns)
            tag = "3D-16" if segs else "2D   "
            print(f"  vLLM unified_attn INT8 ({tag}): {med:7.2f} us  [p10={p10:7.2f}, p90={p90:7.2f}]")
            if best_tri_i8 is None or med < best_tri_i8[0]:
                best_tri_i8 = (med, p10, p90, tag)

        del int8_bufs
        torch.cuda.empty_cache()

        # Allocate cold-L2 buffer pool for FP16 paged baselines
        fp16_bufs = []
        for _ in range(n_bufs):
            perm = torch.randperm(blocks_per_buf, dtype=torch.int32, device=device)
            bt = perm.view(B, pages_per_seq).contiguous()
            kc = torch.randn((blocks_per_buf, BLK, H_KV, D), dtype=dtype, device=device)
            vc = torch.randn((blocks_per_buf, BLK, H_KV, D), dtype=dtype, device=device)
            fp16_bufs.append((bt, kc, vc))

        # C) vLLM stock unified_attention FP16
        best_tri_f16 = None
        for segs, thresh in [(None, None), (16, 1024)]:
            fns = [
                (lambda bt=bt, kc=kc, vc=vc, segs=segs, thresh=thresh: unified_attention(
                    q=q, k=kc, v=vc, out=out,
                    cu_seqlens_q=q_start, max_seqlen_q=1, seqused_k=seq_lens, max_seqlen_k=S,
                    softmax_scale=sm_scale, causal=True, window_size=(-1, -1),
                    block_table=bt, softcap=0.0, q_descale=None, k_descale=None, v_descale=None,
                    seq_threshold_3D=thresh, num_par_softmax_segments=segs,
                    softmax_segm_output=segm_out if segs else None,
                    softmax_segm_max=segm_max if segs else None,
                    softmax_segm_expsum=segm_exp if segs else None,
                    kv_quant_mode=KVQuantMode.NONE, use_td=False,
                ))
                for (bt, kc, vc) in fp16_bufs
            ]
            med, p10, p90 = bench_graph(fns)
            tag = "3D-16" if segs else "2D   "
            print(f"  vLLM unified_attn FP16 ({tag}): {med:7.2f} us  [p10={p10:7.2f}, p90={p90:7.2f}]")
            if best_tri_f16 is None or med < best_tri_f16[0]:
                best_tri_f16 = (med, p10, p90, tag)

        # D) FlashInfer FP16 paged decode (page_size=16, NHD)
        best_fi = None
        if has_flashinfer:
            ws_fi = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
            indptr = torch.arange(0, B + 1, dtype=torch.int32, device=device) * pages_per_seq
            last_pg = torch.full((B,), BLK, dtype=torch.int32, device=device)
            fi_wrappers = []
            for (bt, kc, vc) in fp16_bufs:
                w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws_fi, "NHD")
                indices = bt.reshape(-1).contiguous()
                try:
                    w.plan(indptr, indices, last_pg, H_Q, H_KV, D, BLK,
                           pos_encoding_mode="NONE", q_data_type=dtype, kv_data_type=dtype)
                except TypeError:
                    w.plan(indptr, indices, last_pg, H_Q, H_KV, D, BLK,
                           pos_encoding_mode="NONE", data_type=dtype)
                fi_wrappers.append((w, kc, vc))

            fi_fns = [(lambda w=w, kc=kc, vc=vc: w.run(q, (kc, vc))) for (w, kc, vc) in fi_wrappers]
            med, p10, p90 = bench_graph(fi_fns)
            best_fi = (med, p10, p90)
            print(f"  FlashInfer FP16 paged  (pg=16): {med:7.2f} us  [p10={p10:7.2f}, p90={p90:7.2f}]")

        # Summary ratios
        print(f"  --- Summary (B={B}, S={S}) ---")
        print(f"  dp4a_paged best: sp={best_dp4a[3]} -> {best_dp4a[0]:.2f} us (vs 226.18 us contiguous on H100 B=32)")
        print(f"  Speedup vs vLLM unified_attn FP16: {best_tri_f16[0] / best_dp4a[0]:.2f}x")
        print(f"  Speedup vs vLLM unified_attn INT8: {best_tri_i8[0] / best_dp4a[0]:.2f}x")
        if best_fi is not None:
            print(f"  Speedup vs FlashInfer FP16 paged : {best_fi[0] / best_dp4a[0]:.2f}x")

        del fp16_bufs
        torch.cuda.empty_cache()


@app.local_entrypoint()
def main(gpu: str = "H100"):
    run_step1.with_options(gpu=gpu).remote()