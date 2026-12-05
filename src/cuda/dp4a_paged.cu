#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename scalar_t>
__device__ __forceinline__ void load4_as_float(const scalar_t* ptr, float& f0, float& f1, float& f2, float& f3);

template <>
__device__ __forceinline__ void load4_as_float<__half>(const __half* ptr, float& f0, float& f1, float& f2, float& f3) {
    half2 h01 = *reinterpret_cast<const half2*>(ptr);
    half2 h23 = *reinterpret_cast<const half2*>(ptr + 2);
    f0 = __half2float(h01.x);
    f1 = __half2float(h01.y);
    f2 = __half2float(h23.x);
    f3 = __half2float(h23.y);
}

template <>
__device__ __forceinline__ void load4_as_float<__nv_bfloat16>(const __nv_bfloat16* ptr, float& f0, float& f1, float& f2, float& f3) {
    __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(ptr);
    __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(ptr + 2);
    f0 = __bfloat162float(b01.x);
    f1 = __bfloat162float(b01.y);
    f2 = __bfloat162float(b23.x);
    f3 = __bfloat162float(b23.y);
}

template <typename scalar_t>
__device__ __forceinline__ void store4_from_float(scalar_t* ptr, float f0, float f1, float f2, float f3);

template <>
__device__ __forceinline__ void store4_from_float<__half>(__half* ptr, float f0, float f1, float f2, float f3) {
    *reinterpret_cast<half2*>(ptr) = __floats2half2_rn(f0, f1);
    *reinterpret_cast<half2*>(ptr + 2) = __floats2half2_rn(f2, f3);
}

template <>
__device__ __forceinline__ void store4_from_float<__nv_bfloat16>(__nv_bfloat16* ptr, float f0, float f1, float f2, float f3) {
    *reinterpret_cast<__nv_bfloat162*>(ptr) = __floats2bfloat162_rn(f0, f1);
    *reinterpret_cast<__nv_bfloat162*>(ptr + 2) = __floats2bfloat162_rn(f2, f3);
}

__device__ __forceinline__ void unpack_s8x4_pg(uint32_t w, float &v0, float &v1, float &v2, float &v3) {
    v0 = (float)((int8_t)(w & 0xFF));
    v1 = (float)((int8_t)((w >> 8) & 0xFF));
    v2 = (float)((int8_t)((w >> 16) & 0xFF));
    v3 = (float)((int8_t)((w >> 24) & 0xFF));
}

__device__ __forceinline__ int32_t pack_s8x4_pg(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    uint32_t u0 = (uint8_t)b0;
    uint32_t u1 = ((uint32_t)(uint8_t)b1) << 8;
    uint32_t u2 = ((uint32_t)(uint8_t)b2) << 16;
    uint32_t u3 = ((uint32_t)(uint8_t)b3) << 24;
    return (int32_t)(u0 | u1 | u2 | u3);
}

// Quantize FP16/BF16 K/V tokens into paged INT8 caches via vLLM slot_mapping
template <typename scalar_t>
__global__ void quantize_and_write_paged_kv_kernel(
    const scalar_t* __restrict__ key,        // [num_tokens, 8, 128]
    const scalar_t* __restrict__ value,      // [num_tokens, 8, 128]
    const float* __restrict__ s_k,           // [8, 128]
    const int64_t* __restrict__ slot_mapping,// [num_tokens]
    int8_t* __restrict__ k_cache,            // [num_blocks, 16, 8, 128], stride(0)=blk_kv_stride
    int8_t* __restrict__ v_cache,            // [num_blocks, 16, 8, 128], stride(0)=blk_kv_stride
    float* __restrict__ sv_cache,            // [num_blocks, 16, 8],      stride(0)=blk_sv_stride
    int64_t key_stride_tok,
    int64_t key_stride_h,
    int64_t val_stride_tok,
    int64_t val_stride_h,
    int64_t blk_kv_stride,
    int64_t blk_sv_stride
) {
    int pid = blockIdx.x;
    int tok = pid >> 3;
    int h_kv = pid & 7;
    int lane = threadIdx.x; // 0..31, 4 channels each

    int64_t slot = slot_mapping[tok];
    if (slot < 0) return;

    int64_t blk_id = slot >> 4;
    int64_t off_in_blk = slot & 15;

    auto q_s8 = [](float x, float inv_s) -> int8_t {
        float r = rintf(x * inv_s);
        r = fminf(fmaxf(r, -128.0f), 127.0f);
        return (int8_t)((int)r);
    };

    // 1. K with static per-channel scale s_k
    const scalar_t* k_ptr = key + (int64_t)tok * key_stride_tok + (int64_t)h_kv * key_stride_h + lane * 4;
    float kf0, kf1, kf2, kf3;
    load4_as_float(k_ptr, kf0, kf1, kf2, kf3);
    float4 sk4 = *reinterpret_cast<const float4*>(s_k + h_kv * 128 + lane * 4);

    int32_t k_packed = pack_s8x4_pg(
        q_s8(kf0, 1.0f / sk4.x),
        q_s8(kf1, 1.0f / sk4.y),
        q_s8(kf2, 1.0f / sk4.z),
        q_s8(kf3, 1.0f / sk4.w)
    );

    int64_t cache_off = blk_id * blk_kv_stride + off_in_blk * (8 * 128) + h_kv * 128 + lane * 4;
    *reinterpret_cast<int32_t*>(k_cache + cache_off) = k_packed;

    // 2. V with dynamic per-token-head scale sv (float32)
    const scalar_t* v_ptr = value + (int64_t)tok * val_stride_tok + (int64_t)h_kv * val_stride_h + lane * 4;
    float vf0, vf1, vf2, vf3;
    load4_as_float(v_ptr, vf0, vf1, vf2, vf3);

    float vmax = fmaxf(fmaxf(fabsf(vf0), fabsf(vf1)), fmaxf(fabsf(vf2), fabsf(vf3)));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, off));
    }
    float sv = fmaxf(vmax, 1e-8f) / 127.0f;
    float inv_sv = 1.0f / sv;

    int32_t v_packed = pack_s8x4_pg(
        q_s8(vf0, inv_sv), q_s8(vf1, inv_sv), q_s8(vf2, inv_sv), q_s8(vf3, inv_sv)
    );
    *reinterpret_cast<int32_t*>(v_cache + cache_off) = v_packed;

    if (lane == 0) {
        sv_cache[blk_id * blk_sv_stride + off_in_blk * 8 + h_kv] = sv;
    }
}

// Strided Q prescale supporting non-contiguous QKV-split slices
template <typename scalar_t>
__global__ void q_prescale_paged_dp4a_kernel(
    const scalar_t* __restrict__ q_in,
    const float* __restrict__ s_k,
    int32_t* __restrict__ q_int32,
    float* __restrict__ q_scale,
    int64_t q_stride_tok,
    int64_t q_stride_h,
    float sm_scale
) {
    int pid = blockIdx.x;
    int lane = threadIdx.x;
    int hq = pid % 24;
    int b = pid / 24;
    int h_kv = hq / 3;
    int g = hq % 3;

    const scalar_t* q_ptr = q_in + (int64_t)b * q_stride_tok + (int64_t)hq * q_stride_h + lane * 4;
    float qf0, qf1, qf2, qf3;
    load4_as_float(q_ptr, qf0, qf1, qf2, qf3);
    float4 sk4 = *reinterpret_cast<const float4*>(s_k + h_kv * 128 + lane * 4);

    float qt0 = qf0 * sk4.x;
    float qt1 = qf1 * sk4.y;
    float qt2 = qf2 * sk4.z;
    float qt3 = qf3 * sk4.w;

    float local_max = fmaxf(fmaxf(fabsf(qt0), fabsf(qt1)), fmaxf(fabsf(qt2), fabsf(qt3)));
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, offset));
    }

    float scale = fmaxf(local_max, 1e-8f) / 127.0f;
    float inv_scale = 1.0f / scale;

    auto quant_s8 = [&](float x) -> int8_t {
        float r = rintf(x * inv_scale);
        r = fminf(fmaxf(r, -128.0f), 127.0f);
        return (int8_t)((int)r);
    };

    int32_t packed = pack_s8x4_pg(quant_s8(qt0), quant_s8(qt1), quant_s8(qt2), quant_s8(qt3));
    q_int32[((int64_t)(b * 8 + h_kv) * 3 + g) * 32 + lane] = packed;
    if (lane == 0) {
        q_scale[(int64_t)(b * 8 + h_kv) * 3 + g] = scale * sm_scale;
    }
}

// Paged INT8 dp4a reg-prefetch Stage 1 (page_size = 16, launch_bounds keeps <= 128 regs)
__global__ __launch_bounds__(32, 16) void dp4a_paged_reg_prefetch_stage1_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_cache,     // [num_blocks, 16, 8, 128], stride(0)=blk_kv_stride
    const int8_t* __restrict__ v_cache,     // [num_blocks, 16, 8, 128], stride(0)=blk_kv_stride
    const float* __restrict__ sv_cache,     // [num_blocks, 16, 8],      stride(0)=blk_sv_stride
    const int32_t* __restrict__ block_table,// [b, bt_stride]
    const int32_t* __restrict__ seq_lens,   // [b]
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int64_t blk_kv_stride,
    int64_t blk_sv_stride,
    int64_t bt_stride,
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

    constexpr int64_t TOK_KV_STRIDE = 8 * 128;

    const int8_t* k_base = k_cache + h_kv * 128 + d_lane * 16;
    const int8_t* v_base = v_cache + h_kv * 128 + d_lane * 16;
    const float* sv_base = sv_cache + h_kv;
    const int32_t* bt_row = block_table + (int64_t)b * bt_stride;

    int page_idx = tok_start >> 4;
    int32_t cur_blk = bt_row[page_idx];
    int32_t nxt_blk = ((tok_start + 16) < tok_end) ? bt_row[page_idx + 1] : 0;

    bool cur_valid = (tok_start + tok_lane < tok_end);
    uint4 cur_k = {0, 0, 0, 0}, cur_v = {0, 0, 0, 0};
    float cur_sv = 0.0f;
    if (cur_valid) {
        int64_t kv_off = (int64_t)cur_blk * blk_kv_stride + (int64_t)tok_lane * TOK_KV_STRIDE;
        int64_t sv_off = (int64_t)cur_blk * blk_sv_stride + (int64_t)tok_lane * 8;
        cur_k = *reinterpret_cast<const uint4*>(k_base + kv_off);
        cur_v = *reinterpret_cast<const uint4*>(v_base + kv_off);
        cur_sv = sv_base[sv_off];
    }

    for (int p_tok = tok_start; p_tok < tok_end; p_tok += 16, ++page_idx) {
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
                int64_t n_kv_off = (int64_t)next_blk * blk_kv_stride + (int64_t)next_in_blk * TOK_KV_STRIDE;
                int64_t n_sv_off = (int64_t)next_blk * blk_sv_stride + (int64_t)next_in_blk * 8;
                nxt_k = *reinterpret_cast<const uint4*>(k_base + n_kv_off);
                nxt_v = *reinterpret_cast<const uint4*>(v_base + n_kv_off);
                nxt_sv = sv_base[n_sv_off];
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

template <typename scalar_t>
__global__ void dp4a_paged_stage2_kernel(
    const float* __restrict__ mid_out,
    const float* __restrict__ mid_lse,
    const float* __restrict__ mid_sum,
    scalar_t* __restrict__ final_out,
    int64_t out_stride_tok,
    int64_t out_stride_h,
    int num_splits
) {
    int pid = blockIdx.x;
    int lane = threadIdx.x;
    int hq = pid % 24;
    int b = pid / 24;
    int h_kv = hq / 3;
    int g = hq % 3;

    float m_acc = -1e20f;
    float l_acc = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int s = 0; s < num_splits; ++s) {
        int64_t stat_idx = ((int64_t)(b * 8 + h_kv) * num_splits + s) * 3 + g;
        float ms = mid_lse[stat_idx];
        float ls = mid_sum[stat_idx];
        float4 os = *reinterpret_cast<const float4*>(mid_out + stat_idx * 128 + lane * 4);

        float mn = fmaxf(m_acc, ms);
        float alpha = __expf(m_acc - mn);
        float beta = __expf(ms - mn);

        l_acc = l_acc * alpha + ls * beta;
        o_acc.x = o_acc.x * alpha + os.x * beta;
        o_acc.y = o_acc.y * alpha + os.y * beta;
        o_acc.z = o_acc.z * alpha + os.z * beta;
        o_acc.w = o_acc.w * alpha + os.w * beta;
        m_acc = mn;
    }

    float inv_l = 1.0f / fmaxf(l_acc, 1e-20f);
    scalar_t* out_ptr = final_out + (int64_t)b * out_stride_tok + (int64_t)hq * out_stride_h + lane * 4;
    store4_from_float(out_ptr, o_acc.x * inv_l, o_acc.y * inv_l, o_acc.z * inv_l, o_acc.w * inv_l);
}

extern "C" void launch_quant_write_paged_kv_raw(
    const void* key, const void* value, const float* s_k, const int64_t* slot_mapping,
    int8_t* k_cache, int8_t* v_cache, float* sv_cache,
    int num_tokens, int64_t key_stride_tok, int64_t key_stride_h,
    int64_t val_stride_tok, int64_t val_stride_h,
    int64_t blk_kv_stride, int64_t blk_sv_stride,
    bool is_bf16, cudaStream_t stream
) {
    if (num_tokens <= 0) return;
    if (is_bf16) {
        quantize_and_write_paged_kv_kernel<__nv_bfloat16><<<num_tokens * 8, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(key),
            reinterpret_cast<const __nv_bfloat16*>(value),
            s_k, slot_mapping, k_cache, v_cache, sv_cache,
            key_stride_tok, key_stride_h, val_stride_tok, val_stride_h,
            blk_kv_stride, blk_sv_stride
        );
    } else {
        quantize_and_write_paged_kv_kernel<__half><<<num_tokens * 8, 32, 0, stream>>>(
            reinterpret_cast<const __half*>(key),
            reinterpret_cast<const __half*>(value),
            s_k, slot_mapping, k_cache, v_cache, sv_cache,
            key_stride_tok, key_stride_h, val_stride_tok, val_stride_h,
            blk_kv_stride, blk_sv_stride
        );
    }
}

extern "C" void launch_dp4a_paged_raw(
    const int8_t* q_int8, const float* q_scale,
    const int8_t* k_cache, const int8_t* v_cache, const float* sv_cache,
    const int32_t* block_table, const int32_t* seq_lens,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int64_t blk_kv_stride, int64_t blk_sv_stride, int64_t bt_stride,
    int num_splits, cudaStream_t stream
) {
    int grid = b * 8 * num_splits;
    dp4a_paged_reg_prefetch_stage1_kernel<<<grid, 32, 0, stream>>>(
        q_int8, q_scale, k_cache, v_cache, sv_cache,
        block_table, seq_lens, mid_out, mid_lse, mid_sum,
        blk_kv_stride, blk_sv_stride, bt_stride, num_splits
    );
}

extern "C" void launch_dp4a_paged_decode_raw(
    const void* q_in, const float* s_k,
    const int8_t* k_cache, const int8_t* v_cache, const float* sv_cache,
    const int32_t* block_table, const int32_t* seq_lens,
    int8_t* q_int8_buf, float* q_scale_buf,
    float* mid_out, float* mid_lse, float* mid_sum, void* final_out,
    int b, int64_t blk_kv_stride, int64_t blk_sv_stride, int64_t bt_stride, int num_splits,
    int64_t q_stride_tok, int64_t q_stride_h,
    int64_t out_stride_tok, int64_t out_stride_h,
    float sm_scale, bool is_bf16, cudaStream_t stream
) {
    if (b <= 0) return;
    if (is_bf16) {
        q_prescale_paged_dp4a_kernel<__nv_bfloat16><<<b * 24, 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_in), s_k,
            reinterpret_cast<int32_t*>(q_int8_buf), q_scale_buf,
            q_stride_tok, q_stride_h, sm_scale
        );
    } else {
        q_prescale_paged_dp4a_kernel<__half><<<b * 24, 32, 0, stream>>>(
            reinterpret_cast<const __half*>(q_in), s_k,
            reinterpret_cast<int32_t*>(q_int8_buf), q_scale_buf,
            q_stride_tok, q_stride_h, sm_scale
        );
    }
    dp4a_paged_reg_prefetch_stage1_kernel<<<b * 8 * num_splits, 32, 0, stream>>>(
        q_int8_buf, q_scale_buf, k_cache, v_cache, sv_cache,
        block_table, seq_lens, mid_out, mid_lse, mid_sum,
        blk_kv_stride, blk_sv_stride, bt_stride, num_splits
    );
    if (is_bf16) {
        dp4a_paged_stage2_kernel<__nv_bfloat16><<<b * 24, 32, 0, stream>>>(
            mid_out, mid_lse, mid_sum, reinterpret_cast<__nv_bfloat16*>(final_out),
            out_stride_tok, out_stride_h, num_splits
        );
    } else {
        dp4a_paged_stage2_kernel<__half><<<b * 24, 32, 0, stream>>>(
            mid_out, mid_lse, mid_sum, reinterpret_cast<__half*>(final_out),
            out_stride_tok, out_stride_h, num_splits
        );
    }
}