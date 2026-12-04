#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ void unpack_s8x4_pg(uint32_t w, float &v0, float &v1, float &v2, float &v3) {
    v0 = (float)((int8_t)(w & 0xFF));
    v1 = (float)((int8_t)((w >> 8) & 0xFF));
    v2 = (float)((int8_t)((w >> 16) & 0xFF));
    v3 = (float)((int8_t)((w >> 24) & 0xFF));
}

// paged int8 dp4a reg-prefetch stage 1 (page_size = 16, hoisted block_table prefetch)
__global__ void dp4a_paged_reg_prefetch_stage1_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_cache,     // [num_blocks, 16, 8, 128]
    const int8_t* __restrict__ v_cache,     // [num_blocks, 16, 8, 128]
    const __half* __restrict__ sv_cache,    // [num_blocks, 16, 8]
    const int32_t* __restrict__ block_table,// [b, max_num_blocks]
    const int32_t* __restrict__ seq_lens,   // [b]
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int bt_stride,
    int num_splits
) {
    int pid = blockIdx.x;
    int split_idx = pid % num_splits;
    int rem = pid / num_splits;
    int h_kv = rem % 8;
    int b = rem / 8;

    int lane = threadIdx.x;
    int tok_lane = lane >> 3;
    int d_lane = lane & 7;

    int seq_len = seq_lens[b];
    // align split_tokens to 16 so 4-token tiles never straddle a 16-token page
    int split_tokens = (((seq_len + num_splits - 1) / num_splits) + 15) & ~15;
    int tok_start = split_idx * split_tokens;
    int tok_end = min(tok_start + split_tokens, seq_len);

    if (tok_start >= tok_end) {
        if (tok_lane == 0) {
            int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128 + d_lane * 16;
            float4* out0 = reinterpret_cast<float4*>(mid_out + out_base + 0 * 128);
            float4* out1 = reinterpret_cast<float4*>(mid_out + out_base + 1 * 128);
            float4* out2 = reinterpret_cast<float4*>(mid_out + out_base + 2 * 128);
            float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                out0[w] = z4; out1[w] = z4; out2[w] = z4;
            }
        }
        if (lane == 0) {
            int64_t stat_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3;
            mid_lse[stat_base + 0] = -1e20f; mid_lse[stat_base + 1] = -1e20f; mid_lse[stat_base + 2] = -1e20f;
            mid_sum[stat_base + 0] = 0.0f;   mid_sum[stat_base + 1] = 0.0f;   mid_sum[stat_base + 2] = 0.0f;
        }
        return;
    }

    const uint4* q_base = reinterpret_cast<const uint4*>(q_int8 + ((int64_t)(b * 8 + h_kv) * 3) * 128);
    uint4 q0 = q_base[0 * 8 + d_lane], q1 = q_base[1 * 8 + d_lane], q2 = q_base[2 * 8 + d_lane];
    const float* qs_base = q_scale + (int64_t)(b * 8 + h_kv) * 3;
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float acc0[16] = {0.0f}, acc1[16] = {0.0f}, acc2[16] = {0.0f};

    constexpr int64_t BLK_KV_STRIDE = 16 * 8 * 128;
    constexpr int64_t TOK_KV_STRIDE = 8 * 128;
    constexpr int64_t BLK_SV_STRIDE = 16 * 8;

    const int8_t* k_base = k_cache + h_kv * 128 + d_lane * 16;
    const int8_t* v_base = v_cache + h_kv * 128 + d_lane * 16;
    const __half* sv_base = sv_cache + h_kv;
    const int32_t* bt_row = block_table + (int64_t)b * bt_stride;

    int page_idx = tok_start >> 4;
    int32_t cur_blk = bt_row[page_idx];
    int32_t nxt_blk = ((tok_start + 16) < tok_end) ? bt_row[page_idx + 1] : 0;

    bool cur_valid = (tok_start + tok_lane < tok_end);
    uint4 cur_k = {0, 0, 0, 0}, cur_v = {0, 0, 0, 0};
    float cur_sv = 0.0f;
    if (cur_valid) {
        int64_t kv_off = (int64_t)cur_blk * BLK_KV_STRIDE + (int64_t)tok_lane * TOK_KV_STRIDE;
        int64_t sv_off = (int64_t)cur_blk * BLK_SV_STRIDE + (int64_t)tok_lane * 8;
        cur_k = *reinterpret_cast<const uint4*>(k_base + kv_off);
        cur_v = *reinterpret_cast<const uint4*>(v_base + kv_off);
        cur_sv = __half2float(sv_base[sv_off]);
    }

    for (int p_tok = tok_start; p_tok < tok_end; p_tok += 16, ++page_idx) {
        // prefetch block index two pages ahead so block_table latency never stalls kv loads
        int32_t nxt2_blk = ((p_tok + 32) < tok_end) ? bt_row[page_idx + 2] : 0;

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int t_next = p_tok + step * 4 + 4 + tok_lane;
            bool next_valid = (t_next < tok_end);
            int32_t next_blk = (step < 3) ? cur_blk : nxt_blk;
            int next_in_blk = (step < 3) ? ((step + 1) * 4 + tok_lane) : tok_lane;

            uint4 nxt_k = {0, 0, 0, 0}, nxt_v = {0, 0, 0, 0};
            float nxt_sv = 0.0f;
            if (next_valid) {
                int64_t n_kv_off = (int64_t)next_blk * BLK_KV_STRIDE + (int64_t)next_in_blk * TOK_KV_STRIDE;
                int64_t n_sv_off = (int64_t)next_blk * BLK_SV_STRIDE + (int64_t)next_in_blk * 8;
                nxt_k = *reinterpret_cast<const uint4*>(k_base + n_kv_off);
                nxt_v = *reinterpret_cast<const uint4*>(v_base + n_kv_off);
                nxt_sv = __half2float(sv_base[n_sv_off]);
            }

            int d0 = __dp4a((int)cur_k.x, (int)q0.x, 0); d0 = __dp4a((int)cur_k.y, (int)q0.y, d0);
            d0 = __dp4a((int)cur_k.z, (int)q0.z, d0); d0 = __dp4a((int)cur_k.w, (int)q0.w, d0);
            int d1 = __dp4a((int)cur_k.x, (int)q1.x, 0); d1 = __dp4a((int)cur_k.y, (int)q1.y, d1);
            d1 = __dp4a((int)cur_k.z, (int)q1.z, d1); d1 = __dp4a((int)cur_k.w, (int)q1.w, d1);
            int d2 = __dp4a((int)cur_k.x, (int)q2.x, 0); d2 = __dp4a((int)cur_k.y, (int)q2.y, d2);
            d2 = __dp4a((int)cur_k.z, (int)q2.z, d2); d2 = __dp4a((int)cur_k.w, (int)q2.w, d2);

            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffff, d0, off);
                d1 += __shfl_xor_sync(0xffffffff, d1, off);
                d2 += __shfl_xor_sync(0xffffffff, d2, off);
            }

            float s0 = cur_valid ? ((float)d0 * qs0) : -1e20f;
            float s1 = cur_valid ? ((float)d1 * qs1) : -1e20f;
            float s2 = cur_valid ? ((float)d2 * qs2) : -1e20f;

            float cm0 = fmaxf(s0, __shfl_xor_sync(0xffffffff, s0, 8)); cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 16));
            float cm1 = fmaxf(s1, __shfl_xor_sync(0xffffffff, s1, 8)); cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 16));
            float cm2 = fmaxf(s2, __shfl_xor_sync(0xffffffff, s2, 8)); cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffff, cm2, 16));

            float nm0 = fmaxf(m0, cm0), nm1 = fmaxf(m1, cm1), nm2 = fmaxf(m2, cm2);
            float alpha0 = __expf(m0 - nm0), alpha1 = __expf(m1 - nm1), alpha2 = __expf(m2 - nm2);
            float p0 = cur_valid ? __expf(s0 - nm0) : 0.0f;
            float p1 = cur_valid ? __expf(s1 - nm1) : 0.0f;
            float p2 = cur_valid ? __expf(s2 - nm2) : 0.0f;

            float ps0 = p0 + __shfl_xor_sync(0xffffffff, p0, 8); ps0 += __shfl_xor_sync(0xffffffff, ps0, 16);
            float ps1 = p1 + __shfl_xor_sync(0xffffffff, p1, 8); ps1 += __shfl_xor_sync(0xffffffff, ps1, 16);
            float ps2 = p2 + __shfl_xor_sync(0xffffffff, p2, 8); ps2 += __shfl_xor_sync(0xffffffff, ps2, 16);

            l0 = l0 * alpha0 + ps0; l1 = l1 * alpha1 + ps1; l2 = l2 * alpha2 + ps2;
            m0 = nm0; m1 = nm1; m2 = nm2;

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc0[i] *= alpha0; acc1[i] *= alpha1; acc2[i] *= alpha2;
            }

            float w0 = p0 * cur_sv, w1 = p1 * cur_sv, w2 = p2 * cur_sv;
            uint32_t vw[4] = {cur_v.x, cur_v.y, cur_v.z, cur_v.w};
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                float v0, v1, v2, v3;
                unpack_s8x4_pg(vw[word], v0, v1, v2, v3);
                int base = word * 4;
                acc0[base + 0] += w0 * v0; acc0[base + 1] += w0 * v1; acc0[base + 2] += w0 * v2; acc0[base + 3] += w0 * v3;
                acc1[base + 0] += w1 * v0; acc1[base + 1] += w1 * v1; acc1[base + 2] += w1 * v2; acc1[base + 3] += w1 * v3;
                acc2[base + 0] += w2 * v0; acc2[base + 1] += w2 * v1; acc2[base + 2] += w2 * v2; acc2[base + 3] += w2 * v3;
            }

            cur_k = nxt_k; cur_v = nxt_v; cur_sv = nxt_sv; cur_valid = next_valid;
        }

        cur_blk = nxt_blk;
        nxt_blk = nxt2_blk;
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 8); acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 16);
        acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 8); acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 16);
        acc2[i] += __shfl_xor_sync(0xffffffff, acc2[i], 8); acc2[i] += __shfl_xor_sync(0xffffffff, acc2[i], 16);
    }

    if (tok_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128 + d_lane * 16;
        float4* out0 = reinterpret_cast<float4*>(mid_out + out_base + 0 * 128);
        float4* out1 = reinterpret_cast<float4*>(mid_out + out_base + 1 * 128);
        float4* out2 = reinterpret_cast<float4*>(mid_out + out_base + 2 * 128);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            out0[w] = make_float4(acc0[w*4], acc0[w*4+1], acc0[w*4+2], acc0[w*4+3]);
            out1[w] = make_float4(acc1[w*4], acc1[w*4+1], acc1[w*4+2], acc1[w*4+3]);
            out2[w] = make_float4(acc2[w*4], acc2[w*4+1], acc2[w*4+2], acc2[w*4+3]);
        }
    }
    if (lane == 0) {
        int64_t stat_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3;
        mid_lse[stat_base + 0] = m0; mid_lse[stat_base + 1] = m1; mid_lse[stat_base + 2] = m2;
        mid_sum[stat_base + 0] = l0; mid_sum[stat_base + 1] = l1; mid_sum[stat_base + 2] = l2;
    }
}

extern "C" void launch_dp4a_paged_raw(
    const int8_t* q_int8, const float* q_scale,
    const int8_t* k_cache, const int8_t* v_cache, const void* sv_cache,
    const int32_t* block_table, const int32_t* seq_lens,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int bt_stride, int num_splits, cudaStream_t stream
) {
    int grid = b * 8 * num_splits;
    dp4a_paged_reg_prefetch_stage1_kernel<<<grid, 32, 0, stream>>>(
        q_int8, q_scale, k_cache, v_cache, reinterpret_cast<const __half*>(sv_cache),
        block_table, seq_lens, mid_out, mid_lse, mid_sum, bt_stride, num_splits
    );
}