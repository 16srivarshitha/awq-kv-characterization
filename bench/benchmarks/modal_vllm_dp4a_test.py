import math
import modal

app = modal.App("vllm-031-dp4a-test")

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


@app.function(image=image, timeout=600)
def test_dp4a_backend():
    import sys
    sys.path.insert(0, "/root/repo")

    import torch
    import torch.nn.functional as F
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata
    from src.vllm_dp4a_backend import DP4APagedAttentionImpl

    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.float16
    H_Q, H_KV, D, BLK = 24, 8, 128, 16
    sm_scale = 1.0 / math.sqrt(D)

    class DummyLayer(torch.nn.Module):
        layer_name = "model.layers.0.self_attn.attn"

    layer = DummyLayer()

    def make_meta(q_lens, kv_lens, block_table, slot_mapping):
        q_start = torch.tensor([0] + list(torch.cumsum(torch.tensor(q_lens), 0).tolist()),
                               dtype=torch.int32, device=device)
        return TritonAttentionMetadata(
            num_actual_tokens=sum(q_lens),
            max_query_len=max(q_lens),
            query_start_loc=q_start,
            max_seq_len=max(kv_lens),
            seq_lens=torch.tensor(kv_lens, dtype=torch.int32, device=device),
            block_table=block_table,
            slot_mapping=slot_mapping,
            seq_threshold_3D=None,
            num_par_softmax_segments=None,
            softmax_segm_output=None,
            softmax_segm_max=None,
            softmax_segm_expsum=None,
            causal=True,
            use_cascade=False,
            common_prefix_len=0,
            cu_prefix_query_lens=None,
            prefix_kv_lens=None,
            suffix_kv_lens=None,
        )

    def ref_sdpa(q_seq, k_seq, v_seq):
        # q_seq: [q_len, 24, 128], k_seq/v_seq: [kv_len, 8, 128]
        q_len, kv_len = q_seq.shape[0], k_seq.shape[0]
        q_pos = torch.arange(kv_len - q_len, kv_len, device=device)[:, None]
        k_pos = torch.arange(kv_len, device=device)[None, :]
        mask = k_pos <= q_pos  # [q_len, kv_len]
        out = F.scaled_dot_product_attention(
            q_seq.transpose(0, 1).unsqueeze(0),
            k_seq.transpose(0, 1).unsqueeze(0),
            v_seq.transpose(0, 1).unsqueeze(0),
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
            scale=sm_scale,
            enable_gqa=True,
        )
        return out.squeeze(0).transpose(0, 1)

    for kv_dtype_mode, cache_dtype, content_dim in [
        ("auto", torch.float16, 256),
        ("int8_per_token_head", torch.int8, 264),
    ]:
        print(f"\n=== Testing kv_cache_dtype={kv_dtype_mode} ===")
        impl = DP4APagedAttentionImpl(
            num_heads=H_Q,
            head_size=D,
            scale=sm_scale,
            num_kv_heads=H_KV,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=kv_dtype_mode,
        )

        # Simulate NHD physical layout transposed to logical (num_blocks, H_KV, BLK, content)
        num_blocks = 128
        kv_cache = torch.empty((num_blocks, BLK, H_KV, content_dim), dtype=cache_dtype, device=device).transpose(1, 2)

        # Build realistic outlier-prone K and normal V, plus calibrated s_k
        S0, S1 = 130, 70  # non-multiples of 16 to exercise boundary masking
        k_hist = [torch.randn((S0, H_KV, D), dtype=dtype, device=device) * 0.5,
                  torch.randn((S1, H_KV, D), dtype=dtype, device=device) * 0.5]
        for kh in k_hist:
            kh[:, :, 0] *= 20.0
            kh[:, :, 7] *= 12.0
        v_hist = [torch.randn((S0, H_KV, D), dtype=dtype, device=device) * 0.5,
                  torch.randn((S1, H_KV, D), dtype=dtype, device=device) * 0.5]

        all_k = torch.cat(k_hist, dim=0)
        s_k = (all_k.abs().float().amax(dim=0) / 127.0).clamp(min=1e-5)
        impl._s_k = s_k

        # Shuffled physical block allocation for 2 sequences
        perm = torch.randperm(num_blocks, dtype=torch.int32, device=device)
        bt0 = perm[:16]
        bt1 = perm[16:32]
        block_table = torch.stack([bt0, bt1], dim=0)

        def slots_for(bt, start, length):
            pos = torch.arange(start, start + length, device=device)
            return (bt[pos // BLK].to(torch.int64) * BLK) + (pos % BLK)

        # 1) Prefill step (seq 0: 130 tokens, seq 1: 70 tokens)
        k_pre = torch.cat(k_hist, dim=0)
        v_pre = torch.cat(v_hist, dim=0)
        q_pre = torch.randn((S0 + S1, H_Q, D), dtype=dtype, device=device) * 0.5
        out_pre = torch.empty_like(q_pre)
        slots_pre = torch.cat([slots_for(bt0, 0, S0), slots_for(bt1, 0, S1)])
        meta_pre = make_meta([S0, S1], [S0, S1], block_table, slots_pre)

        impl.do_kv_cache_update(layer, k_pre, v_pre, kv_cache, slots_pre)
        impl.forward(layer, q_pre, k_pre, v_pre, kv_cache, meta_pre, out_pre)

        ref0 = ref_sdpa(q_pre[:S0], k_hist[0], v_hist[0])
        ref1 = ref_sdpa(q_pre[S0:], k_hist[1], v_hist[1])
        err_pre = (out_pre - torch.cat([ref0, ref1], dim=0)).abs().max().item()
        print(f"  Prefill (unified_attention INT8) max_abs_err: {err_pre:.5f}")
        assert err_pre < 0.05

        # 2) Pure Decode step (1 token each, plus 1 padding slot_mapping=-1)
        k_dec = torch.randn((2, H_KV, D), dtype=dtype, device=device) * 0.5
        k_dec[:, :, 0] *= 20.0
        v_dec = torch.randn((2, H_KV, D), dtype=dtype, device=device) * 0.5
        k_hist[0] = torch.cat([k_hist[0], k_dec[0:1]], dim=0)
        k_hist[1] = torch.cat([k_hist[1], k_dec[1:2]], dim=0)
        v_hist[0] = torch.cat([v_hist[0], v_dec[0:1]], dim=0)
        v_hist[1] = torch.cat([v_hist[1], v_dec[1:2]], dim=0)

        # Include padded batch dim (3 tokens with slot_mapping=-1 for 3rd) to test CUDA graph padding
        k_dec_pad = torch.cat([k_dec, torch.zeros_like(k_dec[:1])], dim=0)
        v_dec_pad = torch.cat([v_dec, torch.zeros_like(v_dec[:1])], dim=0)
        q_dec_pad = torch.randn((3, H_Q, D), dtype=dtype, device=device) * 0.5
        out_dec_pad = torch.empty_like(q_dec_pad)
        slots_dec = torch.cat([
            slots_for(bt0, S0, 1),
            slots_for(bt1, S1, 1),
            torch.tensor([-1], dtype=torch.int64, device=device),
        ])
        meta_dec = make_meta([1, 1], [S0 + 1, S1 + 1], block_table, slots_dec)

        impl.do_kv_cache_update(layer, k_dec_pad, v_dec_pad, kv_cache, slots_dec)
        impl.forward(layer, q_dec_pad, k_dec_pad, v_dec_pad, kv_cache, meta_dec, out_dec_pad)

        ref_d0 = ref_sdpa(q_dec_pad[0:1], k_hist[0], v_hist[0])
        ref_d1 = ref_sdpa(q_dec_pad[1:2], k_hist[1], v_hist[1])
        err_dec = (out_dec_pad[:2] - torch.cat([ref_d0, ref_d1], dim=0)).abs().max().item()
        print(f"  Decode  (dp4a_paged CUDA)        max_abs_err: {err_dec:.5f}")
        assert err_dec < 0.05

        # 3) Mixed prefill+decode step (seq 0: 1 decode token, seq 1: 19 chunked-prefill tokens)
        k_m0 = torch.randn((1, H_KV, D), dtype=dtype, device=device) * 0.5
        k_m1 = torch.randn((19, H_KV, D), dtype=dtype, device=device) * 0.5
        v_m0 = torch.randn((1, H_KV, D), dtype=dtype, device=device) * 0.5
        v_m1 = torch.randn((19, H_KV, D), dtype=dtype, device=device) * 0.5
        k_hist[0] = torch.cat([k_hist[0], k_m0], dim=0)
        k_hist[1] = torch.cat([k_hist[1], k_m1], dim=0)
        v_hist[0] = torch.cat([v_hist[0], v_m0], dim=0)
        v_hist[1] = torch.cat([v_hist[1], v_m1], dim=0)

        k_mix = torch.cat([k_m0, k_m1], dim=0)
        v_mix = torch.cat([v_m0, v_m1], dim=0)
        q_mix = torch.randn((20, H_Q, D), dtype=dtype, device=device) * 0.5
        out_mix = torch.empty_like(q_mix)
        slots_mix = torch.cat([slots_for(bt0, S0 + 1, 1), slots_for(bt1, S1 + 1, 19)])
        meta_mix = make_meta([1, 19], [S0 + 2, S1 + 20], block_table, slots_mix)

        impl.do_kv_cache_update(layer, k_mix, v_mix, kv_cache, slots_mix)
        impl.forward(layer, q_mix, k_mix, v_mix, kv_cache, meta_mix, out_mix)

        ref_m0 = ref_sdpa(q_mix[0:1], k_hist[0], v_hist[0])
        ref_m1 = ref_sdpa(q_mix[1:], k_hist[1], v_hist[1])
        err_mix = (out_mix - torch.cat([ref_m0, ref_m1], dim=0)).abs().max().item()
        print(f"  Mixed   (unified_attention INT8) max_abs_err: {err_mix:.5f}")
        assert err_mix < 0.05

    print("\nALL_TESTS_PASSED")


@app.local_entrypoint()
def main(gpu: str = "H100"):
    test_dp4a_backend.with_options(gpu=gpu).remote()