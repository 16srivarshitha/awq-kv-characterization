#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ void unpack_u4x8_l(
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

// rung 1: pure uint2 loads on k_int4, v_int4, and sv (zero unpack, zero math)
__global__ void int4_ladder_r1_load_only(
    const uint8_t* __restrict__ k_int4,
    const uint8_t* __restrict__ v_int4,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    int seq_len, int num_splits, int split_tokens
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

    const int kv_stride_tok = 8 * 64;
    const uint8_t* k_batch = k_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const uint8_t* v_batch = v_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    uint32_t chk0 = 0, chk1 = 0, sv_chk = 0;
    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t = t_base + tok_lane;
        if (t < tok_end) {
            uint2 kv = *reinterpret_cast<const uint2*>(k_batch + (int64_t)t * kv_stride_tok);
            uint2 vv = *reinterpret_cast<const uint2*>(v_batch + (int64_t)t * kv_stride_tok);
            uint16_t sv = *reinterpret_cast<const uint16_t*>(sv_batch + (int64_t)t * 8);
            chk0 ^= (kv.x ^ vv.x);
            chk1 ^= (kv.y ^ vv.y);
            sv_chk ^= sv;
        }
    }
    if (tok_lane == 0 && d_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128;
        mid_out[out_base] = (float)(chk0 ^ chk1 ^ sv_chk);
    }
}

// rung 2: uint2 loads + int4->float unpack on v
__global__ void int4_ladder_r2_load_unpack(
    const uint8_t* __restrict__ k_int4,
    const uint8_t* __restrict__ v_int4,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    int seq_len, int num_splits, int split_tokens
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

    const int kv_stride_tok = 8 * 64;
    const uint8_t* k_batch = k_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const uint8_t* v_batch = v_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    uint32_t k_chk = 0;
    float acc[16] = {0.0f};
    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t = t_base + tok_lane;
        if (t < tok_end) {
            uint2 kv = *reinterpret_cast<const uint2*>(k_batch + (int64_t)t * kv_stride_tok);
            uint2 vv = *reinterpret_cast<const uint2*>(v_batch + (int64_t)t * kv_stride_tok);
            float sv = __half2float(sv_batch[(int64_t)t * 8]);
            k_chk ^= (kv.x ^ kv.y);

            float u0, u1, u2, u3, u4, u5, u6, u7;
            unpack_u4x8_l(vv.x, u0, u1, u2, u3, u4, u5, u6, u7);
            acc[0] += u0 * sv; acc[1] += u1 * sv; acc[2] += u2 * sv; acc[3] += u3 * sv;
            acc[4] += u4 * sv; acc[5] += u5 * sv; acc[6] += u6 * sv; acc[7] += u7 * sv;
            unpack_u4x8_l(vv.y, u0, u1, u2, u3, u4, u5, u6, u7);
            acc[8]  += u0 * sv; acc[9]  += u1 * sv; acc[10] += u2 * sv; acc[11] += u3 * sv;
            acc[12] += u4 * sv; acc[13] += u5 * sv; acc[14] += u6 * sv; acc[15] += u7 * sv;
        }
    }
    if (tok_lane == 0 && d_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128;
        mid_out[out_base] = acc[0] + acc[15] + (float)k_chk;
    }
}

// rung 3: uint2 loads + k nibble unpack + dp4a(qk) + 3-step d_lane shuffle
__global__ void int4_ladder_r3_dp4a_qk(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const float* __restrict__ q_bias,
    const uint8_t* __restrict__ k_int4,
    const uint8_t* __restrict__ v_int4,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    int seq_len, int num_splits, int split_tokens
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
    uint4 q0 = q_base[0 * 8 + d_lane], q1 = q_base[1 * 8 + d_lane], q2 = q_base[2 * 8 + d_lane];
    const float* qs_base = q_scale + (int64_t)(b * 8 + h_kv) * 3;
    const float* qb_base = q_bias + (int64_t)(b * 8 + h_kv) * 3;
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];
    float qb0 = qb_base[0], qb1 = qb_base[1], qb2 = qb_base[2];

    const int kv_stride_tok = 8 * 64;
    const uint8_t* k_batch = k_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const uint8_t* v_batch = v_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    float s_acc0 = 0.0f, s_acc1 = 0.0f, s_acc2 = 0.0f;
    uint32_t v_chk = 0;
    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t = t_base + tok_lane;
        bool valid = (t < tok_end);
        uint2 kv = {0, 0};
        if (valid) {
            kv = *reinterpret_cast<const uint2*>(k_batch + (int64_t)t * kv_stride_tok);
            uint2 vv = *reinterpret_cast<const uint2*>(v_batch + (int64_t)t * kv_stride_tok);
            v_chk ^= (vv.x ^ vv.y ^ *reinterpret_cast<const uint16_t*>(sv_batch + (int64_t)t * 8));
        }

        uint32_t ke0 = kv.x & 0x0F0F0F0Fu;
        uint32_t ko0 = (kv.x >> 4) & 0x0F0F0F0Fu;
        uint32_t ke1 = kv.y & 0x0F0F0F0Fu;
        uint32_t ko1 = (kv.y >> 4) & 0x0F0F0F0Fu;

        int d0 = __dp4a((int)ke0, (int)q0.x, 0); d0 = __dp4a((int)ko0, (int)q0.y, d0);
        d0 = __dp4a((int)ke1, (int)q0.z, d0); d0 = __dp4a((int)ko1, (int)q0.w, d0);
        int d1 = __dp4a((int)ke0, (int)q1.x, 0); d1 = __dp4a((int)ko0, (int)q1.y, d1);
        d1 = __dp4a((int)ke1, (int)q1.z, d1); d1 = __dp4a((int)ko1, (int)q1.w, d1);
        int d2 = __dp4a((int)ke0, (int)q2.x, 0); d2 = __dp4a((int)ko0, (int)q2.y, d2);
        d2 = __dp4a((int)ke1, (int)q2.z, d2); d2 = __dp4a((int)ko1, (int)q2.w, d2);

        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffff, d0, off);
            d1 += __shfl_xor_sync(0xffffffff, d1, off);
            d2 += __shfl_xor_sync(0xffffffff, d2, off);
        }
        if (valid) {
            s_acc0 += (float)d0 * qs0 - qb0;
            s_acc1 += (float)d1 * qs1 - qb1;
            s_acc2 += (float)d2 * qs2 - qb2;
        }
    }
    if (tok_lane == 0 && d_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128;
        mid_out[out_base] = s_acc0 + s_acc1 + s_acc2 + (float)v_chk;
    }
}

// rung 4: + online softmax (tok_lane shuffles + __expf + acc rescaling, no v unpack/fma)
__global__ void int4_ladder_r4_softmax(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const float* __restrict__ q_bias,
    const uint8_t* __restrict__ k_int4,
    const uint8_t* __restrict__ v_int4,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len, int num_splits, int split_tokens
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
    uint4 q0 = q_base[0 * 8 + d_lane], q1 = q_base[1 * 8 + d_lane], q2 = q_base[2 * 8 + d_lane];
    const float* qs_base = q_scale + (int64_t)(b * 8 + h_kv) * 3;
    const float* qb_base = q_bias + (int64_t)(b * 8 + h_kv) * 3;
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];
    float qb0 = qb_base[0], qb1 = qb_base[1], qb2 = qb_base[2];

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float acc0[16] = {0.0f}, acc1[16] = {0.0f}, acc2[16] = {0.0f};

    const int kv_stride_tok = 8 * 64;
    const uint8_t* k_batch = k_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const uint8_t* v_batch = v_int4 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 64 + d_lane * 8;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    uint32_t v_chk = 0;
    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t = t_base + tok_lane;
        bool valid = (t < tok_end);
        uint2 kv = {0, 0};
        if (valid) {
            kv = *reinterpret_cast<const uint2*>(k_batch + (int64_t)t * kv_stride_tok);
            uint2 vv = *reinterpret_cast<const uint2*>(v_batch + (int64_t)t * kv_stride_tok);
            v_chk ^= (vv.x ^ vv.y ^ *reinterpret_cast<const uint16_t*>(sv_batch + (int64_t)t * 8));
        }

        uint32_t ke0 = kv.x & 0x0F0F0F0Fu;
        uint32_t ko0 = (kv.x >> 4) & 0x0F0F0F0Fu;
        uint32_t ke1 = kv.y & 0x0F0F0F0Fu;
        uint32_t ko1 = (kv.y >> 4) & 0x0F0F0F0Fu;

        int d0 = __dp4a((int)ke0, (int)q0.x, 0); d0 = __dp4a((int)ko0, (int)q0.y, d0);
        d0 = __dp4a((int)ke1, (int)q0.z, d0); d0 = __dp4a((int)ko1, (int)q0.w, d0);
        int d1 = __dp4a((int)ke0, (int)q1.x, 0); d1 = __dp4a((int)ko0, (int)q1.y, d1);
        d1 = __dp4a((int)ke1, (int)q1.z, d1); d1 = __dp4a((int)ko1, (int)q1.w, d1);
        int d2 = __dp4a((int)ke0, (int)q2.x, 0); d2 = __dp4a((int)ko0, (int)q2.y, d2);
        d2 = __dp4a((int)ke1, (int)q2.z, d2); d2 = __dp4a((int)ko1, (int)q2.w, d2);

        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffff, d0, off);
            d1 += __shfl_xor_sync(0xffffffff, d1, off);
            d2 += __shfl_xor_sync(0xffffffff, d2, off);
        }
        float s0 = valid ? ((float)d0 * qs0 - qb0) : -1e20f;
        float s1 = valid ? ((float)d1 * qs1 - qb1) : -1e20f;
        float s2 = valid ? ((float)d2 * qs2 - qb2) : -1e20f;

        float cm0 = fmaxf(s0, __shfl_xor_sync(0xffffffff, s0, 8)); cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffff, cm0, 16));
        float cm1 = fmaxf(s1, __shfl_xor_sync(0xffffffff, s1, 8)); cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffff, cm1, 16));
        float cm2 = fmaxf(s2, __shfl_xor_sync(0xffffffff, s2, 8)); cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffff, cm2, 16));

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
            acc0[i] = acc0[i] * alpha0 + p0;
            acc1[i] = acc1[i] * alpha1 + p1;
            acc2[i] = acc2[i] * alpha2 + p2;
        }
    }
    if (tok_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128 + d_lane * 16;
        mid_out[out_base] = acc0[0] + acc1[0] + acc2[0] + (float)v_chk;
    }
    if (lane == 0) {
        int64_t stat_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3;
        mid_lse[stat_base + 0] = m0; mid_lse[stat_base + 1] = m1; mid_lse[stat_base + 2] = m2;
        mid_sum[stat_base + 0] = l0; mid_sum[stat_base + 1] = l1; mid_sum[stat_base + 2] = l2;
    }
}

extern "C" void launch_int4_ladder_rung(
    int rung,
    const int8_t* q_int8,
    const float* q_scale,
    const float* q_bias,
    const uint8_t* k_int4,
    const uint8_t* v_int4,
    const void* s_v_tok,
    float* mid_out,
    float* mid_lse,
    float* mid_sum,
    int b, int seq_len, int num_splits, cudaStream_t stream
) {
    int split_tokens = (seq_len + num_splits - 1) / num_splits;
    int grid = b * 8 * num_splits;
    const __half* sv = reinterpret_cast<const __half*>(s_v_tok);
    if (rung == 1) {
        int4_ladder_r1_load_only<<<grid, 32, 0, stream>>>(k_int4, v_int4, sv, mid_out, seq_len, num_splits, split_tokens);
    } else if (rung == 2) {
        int4_ladder_r2_load_unpack<<<grid, 32, 0, stream>>>(k_int4, v_int4, sv, mid_out, seq_len, num_splits, split_tokens);
    } else if (rung == 3) {
        int4_ladder_r3_dp4a_qk<<<grid, 32, 0, stream>>>(q_int8, q_scale, q_bias, k_int4, v_int4, sv, mid_out, seq_len, num_splits, split_tokens);
    } else if (rung == 4) {
        int4_ladder_r4_softmax<<<grid, 32, 0, stream>>>(q_int8, q_scale, q_bias, k_int4, v_int4, sv, mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
    }
}