#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

// unpack 8 unsigned 4-bit nibbles from a 32-bit word into floats
__device__ __forceinline__ void unpack_u4x8(
    uint32_t w,
    float &v0, float &v1, float &v2, float &v3,
    float &v4, float &v5, float &v6, float &v7
) {
    v0 = (float)(w & 0xFu);
    v1 = (float)((w >> 4) & 0xFu);
    v2 = (float)((w >> 8) & 0xFu);
    v3 = (float)((w >> 12) & 0xFu);
    v4 = (float)((w >> 16) & 0xFu);
    v5 = (float)((w >> 20) & 0xFu);
    v6 = (float)((w >> 24) & 0xFu);
    v7 = (float)((w >> 28) & 0xFu);
}

__device__ __forceinline__ int32_t pack_s8x4_i4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    uint32_t u0 = (uint8_t)b0;
    uint32_t u1 = ((uint32_t)(uint8_t)b1) << 8;
    uint32_t u2 = ((uint32_t)(uint8_t)b2) << 16;
    uint32_t u3 = ((uint32_t)(uint8_t)b3) << 24;
    return (int32_t)(u0 | u1 | u2 | u3);
}

// quantize q to int8 and permute into even/odd channel words for uint2 nibble dp4a
__global__ void q_prescale_quant_int4_dp4a_kernel(
    const __half* __restrict__ q_in,
    const float* __restrict__ s_k,
    int32_t* __restrict__ q_int32,
    float* __restrict__ q_scale,
    float* __restrict__ q_bias,
    float sm_scale
) {
    int pid = blockIdx.x;
    int lane = threadIdx.x;
    int hq = pid % 24;
    int b = pid / 24;
    int h_kv = hq / 3;
    int g = hq % 3;

    int64_t q_base = ((int64_t)(b * 8 + h_kv) * 3 + g) * 128 + lane * 4;
    int sk_base = h_kv * 128 + lane * 4;

    float4 sk4 = *reinterpret_cast<const float4*>(s_k + sk_base);
    half2 h01 = *reinterpret_cast<const half2*>(q_in + q_base);
    half2 h23 = *reinterpret_cast<const half2*>(q_in + q_base + 2);

    float qt0 = __half2float(h01.x) * sk4.x;
    float qt1 = __half2float(h01.y) * sk4.y;
    float qt2 = __half2float(h23.x) * sk4.z;
    float qt3 = __half2float(h23.y) * sk4.w;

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

    int qv0 = (int)quant_s8(qt0);
    int qv1 = (int)quant_s8(qt1);
    int qv2 = (int)quant_s8(qt2);
    int qv3 = (int)quant_s8(qt3);

    // total sum of quantized q for offset-binary k zero-point correction (z_k = 8)
    int q_sum = qv0 + qv1 + qv2 + qv3;
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        q_sum += __shfl_xor_sync(0xffffffff, q_sum, offset);
    }

    // exchange with neighbor lane to group even channels in even words and odd channels in odd words
    int p_qv0 = __shfl_xor_sync(0xffffffff, qv0, 1);
    int p_qv1 = __shfl_xor_sync(0xffffffff, qv1, 1);
    int p_qv2 = __shfl_xor_sync(0xffffffff, qv2, 1);
    int p_qv3 = __shfl_xor_sync(0xffffffff, qv3, 1);

    int32_t packed;
    if ((lane & 1) == 0) {
        packed = pack_s8x4_i4((int8_t)qv0, (int8_t)qv2, (int8_t)p_qv0, (int8_t)p_qv2);
    } else {
        packed = pack_s8x4_i4((int8_t)p_qv1, (int8_t)p_qv3, (int8_t)qv1, (int8_t)qv3);
    }

    q_int32[((int64_t)(b * 8 + h_kv) * 3 + g) * 32 + lane] = packed;
    if (lane == 0) {
        float eff_scale = scale * sm_scale;
        int64_t stat_idx = (int64_t)(b * 8 + h_kv) * 3 + g;
        q_scale[stat_idx] = eff_scale;
        q_bias[stat_idx] = 8.0f * (float)q_sum * eff_scale;
    }
}

template <bool ASYM_V>
__global__ void int4_dp4a_stage1_orig_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const float* __restrict__ q_bias,
    const uint8_t* __restrict__ k_int4,
    const uint8_t* __restrict__ v_int4,
    const __half* __restrict__ s_v_tok,
    const __half* __restrict__ v_off_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len,
    int num_splits,
    int split_tokens
) {
    int pid = blockIdx.x;
    int split_idx = pid % num_splits;
    int rem = pid / num_splits;
    int h_kv = rem % 8;
    int b = rem / 8;

    int lane = threadIdx.x;
    int tok_lane = lane >> 3;
    int d_lane = lane & 7;

    int tok_start = split_idx * split_tokens;
    int tok_end = min(tok_start + split_tokens, seq_len);

    const uint4* q_base = reinterpret_cast<const uint4*>(q_int8 + ((int64_t)(b * 8 + h_kv) * 3) * 128);
    uint4 q0 = q_base[0 * 8 + d_lane];
    uint4 q1 = q_base[1 * 8 + d_lane];
    uint4 q2 = q_base[2 * 8 + d_lane];

    const float* qs_base = q_scale + (int64_t)(b * 8 + h_kv) * 3;
    const float* qb_base = q_bias + (int64_t)(b * 8 + h_kv) * 3;
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];
    float qb0 = qb_base[0], qb1 = qb_base[1], qb2 = qb_base[2];

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float vb0 = 0.0f, vb1 = 0.0f, vb2 = 0.0f;
    float acc0[16] = {0.0f};
    float acc1[16] = {0.0f};
    float acc2[16] = {0.0f};

    const int kv_stride_tok = 8 * 64;
    const uint8_t* k_batch = k_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const uint8_t* v_batch = v_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;
    const __half* vo_batch = ASYM_V ? (v_off_tok + (int64_t)b * seq_len * 8 + h_kv) : nullptr;

    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t = t_base + tok_lane;
        bool valid = (t < tok_end);

        uint2 kv = {0, 0};
        if (valid) {
            kv = *reinterpret_cast<const uint2*>(k_batch + (int64_t)t * kv_stride_tok);
        }

        uint32_t ke0 = kv.x & 0x0F0F0F0Fu;
        uint32_t ko0 = (kv.x >> 4) & 0x0F0F0F0Fu;
        uint32_t ke1 = kv.y & 0x0F0F0F0Fu;
        uint32_t ko1 = (kv.y >> 4) & 0x0F0F0F0Fu;

        int d0 = __dp4a((int)ke0, (int)q0.x, 0);
        d0 = __dp4a((int)ko0, (int)q0.y, d0);
        d0 = __dp4a((int)ke1, (int)q0.z, d0);
        d0 = __dp4a((int)ko1, (int)q0.w, d0);

        int d1 = __dp4a((int)ke0, (int)q1.x, 0);
        d1 = __dp4a((int)ko0, (int)q1.y, d1);
        d1 = __dp4a((int)ke1, (int)q1.z, d1);
        d1 = __dp4a((int)ko1, (int)q1.w, d1);

        int d2 = __dp4a((int)ke0, (int)q2.x, 0);
        d2 = __dp4a((int)ko0, (int)q2.y, d2);
        d2 = __dp4a((int)ke1, (int)q2.z, d2);
        d2 = __dp4a((int)ko1, (int)q2.w, d2);

        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffff, d0, off);
            d1 += __shfl_xor_sync(0xffffffff, d1, off);
            d2 += __shfl_xor_sync(0xffffffff, d2, off);
        }

        float s0 = valid ? ((float)d0 * qs0 - qb0) : -1e20f;
        float s1 = valid ? ((float)d1 * qs1 - qb1) : -1e20f;
        float s2 = valid ? ((float)d2 * qs2 - qb2) : -1e20f;

        float cm0 = fmaxf(s0, __shfl_xor_sync(0xffffffff, s0, 8));
        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 16));
        float cm1 = fmaxf(s1, __shfl_xor_sync(0xffffffff, s1, 8));
        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 16));
        float cm2 = fmaxf(s2, __shfl_xor_sync(0xffffffff, s2, 8));
        cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffff, cm2, 16));

        float nm0 = fmaxf(m0, cm0), nm1 = fmaxf(m1, cm1), nm2 = fmaxf(m2, cm2);
        float alpha0 = __expf(m0 - nm0), alpha1 = __expf(m1 - nm1), alpha2 = __expf(m2 - nm2);
        float p0 = valid ? __expf(s0 - nm0) : 0.0f;
        float p1 = valid ? __expf(s1 - nm1) : 0.0f;
        float p2 = valid ? __expf(s2 - nm2) : 0.0f;

        float ps0 = p0 + __shfl_xor_sync(0xffffffff, p0, 8); ps0 += __shfl_xor_sync(0xffffffff, ps0, 16);
        float ps1 = p1 + __shfl_xor_sync(0xffffffff, p1, 8); ps1 += __shfl_xor_sync(0xffffffff, ps1, 16);
        float ps2 = p2 + __shfl_xor_sync(0xffffffff, p2, 8); ps2 += __shfl_xor_sync(0xffffffff, ps2, 16);

        l0 = l0 * alpha0 + ps0; l1 = l1 * alpha1 + ps1; l2 = l2 * alpha2 + ps2;
        m0 = nm0; m1 = nm1; m2 = nm2;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc0[i] *= alpha0; acc1[i] *= alpha1; acc2[i] *= alpha2;
        }

        uint2 vv = {0, 0};
        float sv = 0.0f;
        float vo = 0.0f;
        if (valid) {
            vv = *reinterpret_cast<const uint2*>(v_batch + (int64_t)t * kv_stride_tok);
            sv = __half2float(sv_batch[(int64_t)t * 8]);
            if (ASYM_V) {
                vo = __half2float(vo_batch[(int64_t)t * 8]);
            }
        }

        float w0 = p0 * sv, w1 = p1 * sv, w2 = p2 * sv;
        if (ASYM_V) {
            vb0 = vb0 * alpha0 + p0 * vo;
            vb1 = vb1 * alpha1 + p1 * vo;
            vb2 = vb2 * alpha2 + p2 * vo;
        } else {
            vb0 = vb0 * alpha0 + w0;
            vb1 = vb1 * alpha1 + w1;
            vb2 = vb2 * alpha2 + w2;
        }

        float u0, u1, u2, u3, u4, u5, u6, u7;
        unpack_u4x8(vv.x, u0, u1, u2, u3, u4, u5, u6, u7);
        acc0[0] += w0 * u0; acc0[1] += w0 * u1; acc0[2] += w0 * u2; acc0[3] += w0 * u3;
        acc0[4] += w0 * u4; acc0[5] += w0 * u5; acc0[6] += w0 * u6; acc0[7] += w0 * u7;
        acc1[0] += w1 * u0; acc1[1] += w1 * u1; acc1[2] += w1 * u2; acc1[3] += w1 * u3;
        acc1[4] += w1 * u4; acc1[5] += w1 * u5; acc1[6] += w1 * u6; acc1[7] += w1 * u7;
        acc2[0] += w2 * u0; acc2[1] += w2 * u1; acc2[2] += w2 * u2; acc2[3] += w2 * u3;
        acc2[4] += w2 * u4; acc2[5] += w2 * u5; acc2[6] += w2 * u6; acc2[7] += w2 * u7;

        unpack_u4x8(vv.y, u0, u1, u2, u3, u4, u5, u6, u7);
        acc0[8]  += w0 * u0; acc0[9]  += w0 * u1; acc0[10] += w0 * u2; acc0[11] += w0 * u3;
        acc0[12] += w0 * u4; acc0[13] += w0 * u5; acc0[14] += w0 * u6; acc0[15] += w0 * u7;
        acc1[8]  += w1 * u0; acc1[9]  += w1 * u1; acc1[10] += w1 * u2; acc1[11] += w1 * u3;
        acc1[12] += w1 * u4; acc1[13] += w1 * u5; acc1[14] += w1 * u6; acc1[15] += w1 * u7;
        acc2[8]  += w2 * u0; acc2[9]  += w2 * u1; acc2[10] += w2 * u2; acc2[11] += w2 * u3;
        acc2[12] += w2 * u4; acc2[13] += w2 * u5; acc2[14] += w2 * u6; acc2[15] += w2 * u7;
    }

    float corr0 = ASYM_V ? vb0 : (-8.0f * vb0);
    float corr1 = ASYM_V ? vb1 : (-8.0f * vb1);
    float corr2 = ASYM_V ? vb2 : (-8.0f * vb2);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc0[i] += corr0;
        acc1[i] += corr1;
        acc2[i] += corr2;
        acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 8);
        acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 16);
        acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 8);
        acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 16);
        acc2[i] += __shfl_xor_sync(0xffffffff, acc2[i], 8);
        acc2[i] += __shfl_xor_sync(0xffffffff, acc2[i], 16);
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

template <bool ASYM_V>
__global__ void int4_dp4a_stage1_reg_prefetch_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const float* __restrict__ q_bias,
    const uint8_t* __restrict__ k_int4,
    const uint8_t* __restrict__ v_int4,
    const __half* __restrict__ s_v_tok,
    const __half* __restrict__ v_off_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len,
    int num_splits,
    int split_tokens
) {
    int pid = blockIdx.x;
    int split_idx = pid % num_splits;
    int rem = pid / num_splits;
    int h_kv = rem % 8;
    int b = rem / 8;

    int lane = threadIdx.x;
    int tok_lane = lane >> 3;
    int d_lane = lane & 7;

    int tok_start = split_idx * split_tokens;
    int tok_end = min(tok_start + split_tokens, seq_len);

    const uint4* q_base = reinterpret_cast<const uint4*>(q_int8 + ((int64_t)(b * 8 + h_kv) * 3) * 128);
    uint4 q0 = q_base[0 * 8 + d_lane];
    uint4 q1 = q_base[1 * 8 + d_lane];
    uint4 q2 = q_base[2 * 8 + d_lane];

    const float* qs_base = q_scale + (int64_t)(b * 8 + h_kv) * 3;
    const float* qb_base = q_bias + (int64_t)(b * 8 + h_kv) * 3;
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];
    float qb0 = qb_base[0], qb1 = qb_base[1], qb2 = qb_base[2];

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float vb0 = 0.0f, vb1 = 0.0f, vb2 = 0.0f;
    float acc0[16] = {0.0f}, acc1[16] = {0.0f}, acc2[16] = {0.0f};

    const int kv_stride_tok = 8 * 64;
    const uint8_t* k_batch = k_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const uint8_t* v_batch = v_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;
    const __half* vo_batch = ASYM_V ? (v_off_tok + (int64_t)b * seq_len * 8 + h_kv) : nullptr;

    uint2 cur_k = {0, 0}, cur_v = {0, 0};
    float cur_sv = 0.0f, cur_vo = 0.0f;
    bool cur_valid = (tok_start + tok_lane < tok_end);
    if (cur_valid) {
        int t0 = tok_start + tok_lane;
        cur_k = *reinterpret_cast<const uint2*>(k_batch + (int64_t)t0 * kv_stride_tok);
        cur_v = *reinterpret_cast<const uint2*>(v_batch + (int64_t)t0 * kv_stride_tok);
        cur_sv = __half2float(sv_batch[(int64_t)t0 * 8]);
        if (ASYM_V) {
            cur_vo = __half2float(vo_batch[(int64_t)t0 * 8]);
        }
    }

    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t_next = t_base + 4 + tok_lane;
        bool next_valid = (t_next < tok_end);
        uint2 nxt_k = {0, 0}, nxt_v = {0, 0};
        float nxt_sv = 0.0f, nxt_vo = 0.0f;
        if (next_valid) {
            nxt_k = *reinterpret_cast<const uint2*>(k_batch + (int64_t)t_next * kv_stride_tok);
            nxt_v = *reinterpret_cast<const uint2*>(v_batch + (int64_t)t_next * kv_stride_tok);
            nxt_sv = __half2float(sv_batch[(int64_t)t_next * 8]);
            if (ASYM_V) {
                nxt_vo = __half2float(vo_batch[(int64_t)t_next * 8]);
            }
        }

        uint32_t ke0 = cur_k.x & 0x0F0F0F0Fu;
        uint32_t ko0 = (cur_k.x >> 4) & 0x0F0F0F0Fu;
        uint32_t ke1 = cur_k.y & 0x0F0F0F0Fu;
        uint32_t ko1 = (cur_k.y >> 4) & 0x0F0F0F0Fu;

        int d0 = __dp4a((int)ke0, (int)q0.x, 0);
        d0 = __dp4a((int)ko0, (int)q0.y, d0);
        d0 = __dp4a((int)ke1, (int)q0.z, d0);
        d0 = __dp4a((int)ko1, (int)q0.w, d0);

        int d1 = __dp4a((int)ke0, (int)q1.x, 0);
        d1 = __dp4a((int)ko0, (int)q1.y, d1);
        d1 = __dp4a((int)ke1, (int)q1.z, d1);
        d1 = __dp4a((int)ko1, (int)q1.w, d1);

        int d2 = __dp4a((int)ke0, (int)q2.x, 0);
        d2 = __dp4a((int)ko0, (int)q2.y, d2);
        d2 = __dp4a((int)ke1, (int)q2.z, d2);
        d2 = __dp4a((int)ko1, (int)q2.w, d2);

        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffff, d0, off);
            d1 += __shfl_xor_sync(0xffffffff, d1, off);
            d2 += __shfl_xor_sync(0xffffffff, d2, off);
        }

        float s0 = cur_valid ? ((float)d0 * qs0 - qb0) : -1e20f;
        float s1 = cur_valid ? ((float)d1 * qs1 - qb1) : -1e20f;
        float s2 = cur_valid ? ((float)d2 * qs2 - qb2) : -1e20f;

        float cm0 = fmaxf(s0, __shfl_xor_sync(0xffffffff, s0, 8));
        cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 16));
        float cm1 = fmaxf(s1, __shfl_xor_sync(0xffffffff, s1, 8));
        cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 16));
        float cm2 = fmaxf(s2, __shfl_xor_sync(0xffffffff, s2, 8));
        cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffff, cm2, 16));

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
        if (ASYM_V) {
            vb0 = vb0 * alpha0 + p0 * cur_vo;
            vb1 = vb1 * alpha1 + p1 * cur_vo;
            vb2 = vb2 * alpha2 + p2 * cur_vo;
        } else {
            vb0 = vb0 * alpha0 + w0;
            vb1 = vb1 * alpha1 + w1;
            vb2 = vb2 * alpha2 + w2;
        }

        float u0, u1, u2, u3, u4, u5, u6, u7;
        unpack_u4x8(cur_v.x, u0, u1, u2, u3, u4, u5, u6, u7);
        acc0[0] += w0 * u0; acc0[1] += w0 * u1; acc0[2] += w0 * u2; acc0[3] += w0 * u3;
        acc0[4] += w0 * u4; acc0[5] += w0 * u5; acc0[6] += w0 * u6; acc0[7] += w0 * u7;
        acc1[0] += w1 * u0; acc1[1] += w1 * u1; acc1[2] += w1 * u2; acc1[3] += w1 * u3;
        acc1[4] += w1 * u4; acc1[5] += w1 * u5; acc1[6] += w1 * u6; acc1[7] += w1 * u7;
        acc2[0] += w2 * u0; acc2[1] += w2 * u1; acc2[2] += w2 * u2; acc2[3] += w2 * u3;
        acc2[4] += w2 * u4; acc2[5] += w2 * u5; acc2[6] += w2 * u6; acc2[7] += w2 * u7;

        unpack_u4x8(cur_v.y, u0, u1, u2, u3, u4, u5, u6, u7);
        acc0[8]  += w0 * u0; acc0[9]  += w0 * u1; acc0[10] += w0 * u2; acc0[11] += w0 * u3;
        acc0[12] += w0 * u4; acc0[13] += w0 * u5; acc0[14] += w0 * u6; acc0[15] += w0 * u7;
        acc1[8]  += w1 * u0; acc1[9]  += w1 * u1; acc1[10] += w1 * u2; acc1[11] += w1 * u3;
        acc1[12] += w1 * u4; acc1[13] += w1 * u5; acc1[14] += w1 * u6; acc1[15] += w1 * u7;
        acc2[8]  += w2 * u0; acc2[9]  += w2 * u1; acc2[10] += w2 * u2; acc2[11] += w2 * u3;
        acc2[12] += w2 * u4; acc2[13] += w2 * u5; acc2[14] += w2 * u6; acc2[15] += w2 * u7;

        cur_k = nxt_k; cur_v = nxt_v; cur_sv = nxt_sv; cur_vo = nxt_vo; cur_valid = next_valid;
    }

    float corr0 = ASYM_V ? vb0 : (-8.0f * vb0);
    float corr1 = ASYM_V ? vb1 : (-8.0f * vb1);
    float corr2 = ASYM_V ? vb2 : (-8.0f * vb2);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc0[i] += corr0;
        acc1[i] += corr1;
        acc2[i] += corr2;
        acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 8);
        acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 16);
        acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 8);
        acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 16);
        acc2[i] += __shfl_xor_sync(0xffffffff, acc2[i], 8);
        acc2[i] += __shfl_xor_sync(0xffffffff, acc2[i], 16);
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

extern "C" void launch_int4_q_prescale_raw(
    const void* q_in, const float* s_k,
    int8_t* q_int8_buf, float* q_scale_buf, float* q_bias_buf,
    int b, cudaStream_t stream
) {
    float sm_scale = 1.0f / sqrtf(128.0f);
    q_prescale_quant_int4_dp4a_kernel<<<b * 24, 32, 0, stream>>>(
        reinterpret_cast<const __half*>(q_in), s_k,
        reinterpret_cast<int32_t*>(q_int8_buf), q_scale_buf, q_bias_buf, sm_scale
    );
}

extern "C" void launch_int4_dp4a_stage1_raw(
    int variant, int asym_v,
    const int8_t* q_int8, const float* q_scale, const float* q_bias,
    const uint8_t* k_int4, const uint8_t* v_int4,
    const void* s_v_tok, const void* v_off_tok,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int seq_len, int num_splits, cudaStream_t stream
) {
    int split_tokens = (seq_len + num_splits - 1) / num_splits;
    int grid = b * 8 * num_splits;
    const __half* sv = reinterpret_cast<const __half*>(s_v_tok);
    const __half* vo = reinterpret_cast<const __half*>(v_off_tok);

    if (variant == 1) {
        if (asym_v) {
            int4_dp4a_stage1_reg_prefetch_kernel<true><<<grid, 32, 0, stream>>>(
                q_int8, q_scale, q_bias, k_int4, v_int4, sv, vo,
                mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
        } else {
            int4_dp4a_stage1_reg_prefetch_kernel<false><<<grid, 32, 0, stream>>>(
                q_int8, q_scale, q_bias, k_int4, v_int4, sv, vo,
                mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
        }
    } else {
        if (asym_v) {
            int4_dp4a_stage1_orig_kernel<true><<<grid, 32, 0, stream>>>(
                q_int8, q_scale, q_bias, k_int4, v_int4, sv, vo,
                mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
        } else {
            int4_dp4a_stage1_orig_kernel<false><<<grid, 32, 0, stream>>>(
                q_int8, q_scale, q_bias, k_int4, v_int4, sv, vo,
                mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
        }
    }
}