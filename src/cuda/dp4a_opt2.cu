#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <cstring>

__device__ __forceinline__ void unpack_s8x4_opt2(uint32_t w, float &v0, float &v1, float &v2, float &v3) {
    v0 = (float)((int8_t)(w & 0xFF));
    v1 = (float)((int8_t)((w >> 8) & 0xFF));
    v2 = (float)((int8_t)((w >> 16) & 0xFF));
    v3 = (float)((int8_t)((w >> 24) & 0xFF));
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t x) {
    __half2 h;
    memcpy(&h, &x, sizeof(x));
    return h;
}

__device__ __forceinline__ uint32_t h2_as_u32(__half2 h) {
    uint32_t x;
    memcpy(&x, &h, sizeof(h));
    return x;
}

// convert 4 signed int8 bytes in w into two half2 vectors via ieee-754 1024+u trick
__device__ __forceinline__ void unpack_s8x4_to_h2(uint32_t w, __half2 &h01, __half2 &h23) {
    uint32_t u = w ^ 0x80808080u;
    uint32_t lo = __byte_perm(u, 0x64006400u, 0x5150u);
    uint32_t hi = __byte_perm(u, 0x64006400u, 0x5352u);
    const __half2 c1152 = u32_as_h2(0x64806480u);
    h01 = __hsub2(u32_as_h2(lo), c1152);
    h23 = __hsub2(u32_as_h2(hi), c1152);
}

// variant a: lossless fp32 accumulators + exp2f + warp-uniform rescale skip
__global__ void dp4a_opt2_fp32_stage1_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len, int num_splits, int split_tokens
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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
    float qs0 = qs_base[0] * LOG2E;
    float qs1 = qs_base[1] * LOG2E;
    float qs2 = qs_base[2] * LOG2E;

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float acc0[16] = {0.0f}, acc1[16] = {0.0f}, acc2[16] = {0.0f};

    const int kv_stride_tok = 8 * 128;
    const int8_t* k_batch = k_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const int8_t* v_batch = v_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    uint4 cur_k = {0, 0, 0, 0}, cur_v = {0, 0, 0, 0};
    float cur_sv = 0.0f;
    bool cur_valid = (tok_start + tok_lane < tok_end);
    if (cur_valid) {
        int t0 = tok_start + tok_lane;
        cur_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t0 * kv_stride_tok);
        cur_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t0 * kv_stride_tok);
        cur_sv = __half2float(sv_batch[(int64_t)t0 * 8]);
    }

    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t_next = t_base + 4 + tok_lane;
        bool next_valid = (t_next < tok_end);
        uint4 nxt_k = {0, 0, 0, 0}, nxt_v = {0, 0, 0, 0};
        float nxt_sv = 0.0f;
        if (next_valid) {
            nxt_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t_next * kv_stride_tok);
            nxt_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t_next * kv_stride_tok);
            nxt_sv = __half2float(sv_batch[(int64_t)t_next * 8]);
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

        // warp-uniform rescale skip: cm <= m means alpha == 1.0f
        if (cm0 > m0) {
            float alpha0 = exp2f(m0 - cm0);
            l0 *= alpha0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc0[i] *= alpha0;
            m0 = cm0;
        }
        if (cm1 > m1) {
            float alpha1 = exp2f(m1 - cm1);
            l1 *= alpha1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc1[i] *= alpha1;
            m1 = cm1;
        }
        if (cm2 > m2) {
            float alpha2 = exp2f(m2 - cm2);
            l2 *= alpha2;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc2[i] *= alpha2;
            m2 = cm2;
        }

        float p0 = cur_valid ? exp2f(s0 - m0) : 0.0f;
        float p1 = cur_valid ? exp2f(s1 - m1) : 0.0f;
        float p2 = cur_valid ? exp2f(s2 - m2) : 0.0f;

        float ps0 = p0 + __shfl_xor_sync(0xffffffff, p0, 8); ps0 += __shfl_xor_sync(0xffffffff, ps0, 16);
        float ps1 = p1 + __shfl_xor_sync(0xffffffff, p1, 8); ps1 += __shfl_xor_sync(0xffffffff, ps1, 16);
        float ps2 = p2 + __shfl_xor_sync(0xffffffff, p2, 8); ps2 += __shfl_xor_sync(0xffffffff, ps2, 16);

        l0 += ps0; l1 += ps1; l2 += ps2;

        float w0 = p0 * cur_sv, w1 = p1 * cur_sv, w2 = p2 * cur_sv;
        uint32_t vw[4] = {cur_v.x, cur_v.y, cur_v.z, cur_v.w};
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            float v0, v1, v2, v3;
            unpack_s8x4_opt2(vw[word], v0, v1, v2, v3);
            int base = word * 4;
            acc0[base + 0] += w0 * v0; acc0[base + 1] += w0 * v1; acc0[base + 2] += w0 * v2; acc0[base + 3] += w0 * v3;
            acc1[base + 0] += w1 * v0; acc1[base + 1] += w1 * v1; acc1[base + 2] += w1 * v2; acc1[base + 3] += w1 * v3;
            acc2[base + 0] += w2 * v0; acc2[base + 1] += w2 * v1; acc2[base + 2] += w2 * v2; acc2[base + 3] += w2 * v3;
        }

        cur_k = nxt_k; cur_v = nxt_v; cur_sv = nxt_sv; cur_valid = next_valid;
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
        mid_lse[stat_base + 0] = m0 * LN2;
        mid_lse[stat_base + 1] = m1 * LN2;
        mid_lse[stat_base + 2] = m2 * LN2;
        mid_sum[stat_base + 0] = l0;
        mid_sum[stat_base + 1] = l1;
        mid_sum[stat_base + 2] = l2;
    }
}

// variant b: half2 accumulators + prmt s8->h2 unpack + exp2f + warp-uniform rescale skip
__global__ void dp4a_opt2_half2_stage1_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len, int num_splits, int split_tokens
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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
    float qs0 = qs_base[0] * LOG2E;
    float qs1 = qs_base[1] * LOG2E;
    float qs2 = qs_base[2] * LOG2E;

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;

    __half2 acc0[8], acc1[8], acc2[8];
    const __half2 z2 = u32_as_h2(0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = z2; acc1[i] = z2; acc2[i] = z2;
    }

    const int kv_stride_tok = 8 * 128;
    const int8_t* k_batch = k_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const int8_t* v_batch = v_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    uint4 cur_k = {0, 0, 0, 0}, cur_v = {0, 0, 0, 0};
    float cur_sv = 0.0f;
    bool cur_valid = (tok_start + tok_lane < tok_end);
    if (cur_valid) {
        int t0 = tok_start + tok_lane;
        cur_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t0 * kv_stride_tok);
        cur_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t0 * kv_stride_tok);
        cur_sv = __half2float(sv_batch[(int64_t)t0 * 8]);
    }

    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t_next = t_base + 4 + tok_lane;
        bool next_valid = (t_next < tok_end);
        uint4 nxt_k = {0, 0, 0, 0}, nxt_v = {0, 0, 0, 0};
        float nxt_sv = 0.0f;
        if (next_valid) {
            nxt_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t_next * kv_stride_tok);
            nxt_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t_next * kv_stride_tok);
            nxt_sv = __half2float(sv_batch[(int64_t)t_next * 8]);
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

        if (cm0 > m0) {
            float alpha0 = exp2f(m0 - cm0);
            l0 *= alpha0;
            __half2 a0_h2 = __float2half2_rn(alpha0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc0[i] = __hmul2(acc0[i], a0_h2);
            m0 = cm0;
        }
        if (cm1 > m1) {
            float alpha1 = exp2f(m1 - cm1);
            l1 *= alpha1;
            __half2 a1_h2 = __float2half2_rn(alpha1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = __hmul2(acc1[i], a1_h2);
            m1 = cm1;
        }
        if (cm2 > m2) {
            float alpha2 = exp2f(m2 - cm2);
            l2 *= alpha2;
            __half2 a2_h2 = __float2half2_rn(alpha2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc2[i] = __hmul2(acc2[i], a2_h2);
            m2 = cm2;
        }

        float p0 = cur_valid ? exp2f(s0 - m0) : 0.0f;
        float p1 = cur_valid ? exp2f(s1 - m1) : 0.0f;
        float p2 = cur_valid ? exp2f(s2 - m2) : 0.0f;

        float ps0 = p0 + __shfl_xor_sync(0xffffffff, p0, 8); ps0 += __shfl_xor_sync(0xffffffff, ps0, 16);
        float ps1 = p1 + __shfl_xor_sync(0xffffffff, p1, 8); ps1 += __shfl_xor_sync(0xffffffff, ps1, 16);
        float ps2 = p2 + __shfl_xor_sync(0xffffffff, p2, 8); ps2 += __shfl_xor_sync(0xffffffff, ps2, 16);

        l0 += ps0; l1 += ps1; l2 += ps2;

        __half2 w0_h2 = __float2half2_rn(p0 * cur_sv);
        __half2 w1_h2 = __float2half2_rn(p1 * cur_sv);
        __half2 w2_h2 = __float2half2_rn(p2 * cur_sv);

        uint32_t vw[4] = {cur_v.x, cur_v.y, cur_v.z, cur_v.w};
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            __half2 v01, v23;
            unpack_s8x4_to_h2(vw[word], v01, v23);
            acc0[word * 2 + 0] = __hfma2(w0_h2, v01, acc0[word * 2 + 0]);
            acc0[word * 2 + 1] = __hfma2(w0_h2, v23, acc0[word * 2 + 1]);
            acc1[word * 2 + 0] = __hfma2(w1_h2, v01, acc1[word * 2 + 0]);
            acc1[word * 2 + 1] = __hfma2(w1_h2, v23, acc1[word * 2 + 1]);
            acc2[word * 2 + 0] = __hfma2(w2_h2, v01, acc2[word * 2 + 0]);
            acc2[word * 2 + 1] = __hfma2(w2_h2, v23, acc2[word * 2 + 1]);
        }

        cur_k = nxt_k; cur_v = nxt_v; cur_sv = nxt_sv; cur_valid = next_valid;
    }

    float f0[16], f1[16], f2[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 p0 = __half22float2(acc0[i]); f0[i*2] = p0.x; f0[i*2+1] = p0.y;
        float2 p1 = __half22float2(acc1[i]); f1[i*2] = p1.x; f1[i*2+1] = p1.y;
        float2 p2 = __half22float2(acc2[i]); f2[i*2] = p2.x; f2[i*2+1] = p2.y;
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        f0[i] += __shfl_xor_sync(0xffffffff, f0[i], 8); f0[i] += __shfl_xor_sync(0xffffffff, f0[i], 16);
        f1[i] += __shfl_xor_sync(0xffffffff, f1[i], 8); f1[i] += __shfl_xor_sync(0xffffffff, f1[i], 16);
        f2[i] += __shfl_xor_sync(0xffffffff, f2[i], 8); f2[i] += __shfl_xor_sync(0xffffffff, f2[i], 16);
    }

    if (tok_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128 + d_lane * 16;
        float4* out0 = reinterpret_cast<float4*>(mid_out + out_base + 0 * 128);
        float4* out1 = reinterpret_cast<float4*>(mid_out + out_base + 1 * 128);
        float4* out2 = reinterpret_cast<float4*>(mid_out + out_base + 2 * 128);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            out0[w] = make_float4(f0[w*4], f0[w*4+1], f0[w*4+2], f0[w*4+3]);
            out1[w] = make_float4(f1[w*4], f1[w*4+1], f1[w*4+2], f1[w*4+3]);
            out2[w] = make_float4(f2[w*4], f2[w*4+1], f2[w*4+2], f2[w*4+3]);
        }
    }
    if (lane == 0) {
        int64_t stat_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3;
        mid_lse[stat_base + 0] = m0 * LN2;
        mid_lse[stat_base + 1] = m1 * LN2;
        mid_lse[stat_base + 2] = m2 * LN2;
        mid_sum[stat_base + 0] = l0;
        mid_sum[stat_base + 1] = l1;
        mid_sum[stat_base + 2] = l2;
    }
}

// variant c: branchless half2 accumulators + prmt s8->h2 unpack + exp2f
__global__ void dp4a_opt2_half2_branchless_stage1_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len, int num_splits, int split_tokens
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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
    float qs0 = qs_base[0] * LOG2E;
    float qs1 = qs_base[1] * LOG2E;
    float qs2 = qs_base[2] * LOG2E;

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;

    __half2 acc0[8], acc1[8], acc2[8];
    const __half2 z2 = u32_as_h2(0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = z2; acc1[i] = z2; acc2[i] = z2;
    }

    const int kv_stride_tok = 8 * 128;
    const int8_t* k_batch = k_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const int8_t* v_batch = v_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    uint4 cur_k = {0, 0, 0, 0}, cur_v = {0, 0, 0, 0};
    float cur_sv = 0.0f;
    bool cur_valid = (tok_start + tok_lane < tok_end);
    if (cur_valid) {
        int t0 = tok_start + tok_lane;
        cur_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t0 * kv_stride_tok);
        cur_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t0 * kv_stride_tok);
        cur_sv = __half2float(sv_batch[(int64_t)t0 * 8]);
    }

    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t_next = t_base + 4 + tok_lane;
        bool next_valid = (t_next < tok_end);
        uint4 nxt_k = {0, 0, 0, 0}, nxt_v = {0, 0, 0, 0};
        float nxt_sv = 0.0f;
        if (next_valid) {
            nxt_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t_next * kv_stride_tok);
            nxt_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t_next * kv_stride_tok);
            nxt_sv = __half2float(sv_batch[(int64_t)t_next * 8]);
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
        float alpha0 = exp2f(m0 - nm0), alpha1 = exp2f(m1 - nm1), alpha2 = exp2f(m2 - nm2);
        float p0 = cur_valid ? exp2f(s0 - nm0) : 0.0f;
        float p1 = cur_valid ? exp2f(s1 - nm1) : 0.0f;
        float p2 = cur_valid ? exp2f(s2 - nm2) : 0.0f;

        float ps0 = p0 + __shfl_xor_sync(0xffffffff, p0, 8); ps0 += __shfl_xor_sync(0xffffffff, ps0, 16);
        float ps1 = p1 + __shfl_xor_sync(0xffffffff, p1, 8); ps1 += __shfl_xor_sync(0xffffffff, ps1, 16);
        float ps2 = p2 + __shfl_xor_sync(0xffffffff, p2, 8); ps2 += __shfl_xor_sync(0xffffffff, ps2, 16);

        l0 = l0 * alpha0 + ps0; l1 = l1 * alpha1 + ps1; l2 = l2 * alpha2 + ps2;
        m0 = nm0; m1 = nm1; m2 = nm2;

        __half2 a0_h2 = __float2half2_rn(alpha0);
        __half2 a1_h2 = __float2half2_rn(alpha1);
        __half2 a2_h2 = __float2half2_rn(alpha2);
        __half2 w0_h2 = __float2half2_rn(p0 * cur_sv);
        __half2 w1_h2 = __float2half2_rn(p1 * cur_sv);
        __half2 w2_h2 = __float2half2_rn(p2 * cur_sv);

        uint32_t vw[4] = {cur_v.x, cur_v.y, cur_v.z, cur_v.w};
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            __half2 v01, v23;
            unpack_s8x4_to_h2(vw[word], v01, v23);
            int idx0 = word * 2 + 0, idx1 = word * 2 + 1;
            acc0[idx0] = __hfma2(w0_h2, v01, __hmul2(acc0[idx0], a0_h2));
            acc0[idx1] = __hfma2(w0_h2, v23, __hmul2(acc0[idx1], a0_h2));
            acc1[idx0] = __hfma2(w1_h2, v01, __hmul2(acc1[idx0], a1_h2));
            acc1[idx1] = __hfma2(w1_h2, v23, __hmul2(acc1[idx1], a1_h2));
            acc2[idx0] = __hfma2(w2_h2, v01, __hmul2(acc2[idx0], a2_h2));
            acc2[idx1] = __hfma2(w2_h2, v23, __hmul2(acc2[idx1], a2_h2));
        }

        cur_k = nxt_k; cur_v = nxt_v; cur_sv = nxt_sv; cur_valid = next_valid;
    }

    float f0[16], f1[16], f2[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 p0 = __half22float2(acc0[i]); f0[i*2] = p0.x; f0[i*2+1] = p0.y;
        float2 p1 = __half22float2(acc1[i]); f1[i*2] = p1.x; f1[i*2+1] = p1.y;
        float2 p2 = __half22float2(acc2[i]); f2[i*2] = p2.x; f2[i*2+1] = p2.y;
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        f0[i] += __shfl_xor_sync(0xffffffff, f0[i], 8); f0[i] += __shfl_xor_sync(0xffffffff, f0[i], 16);
        f1[i] += __shfl_xor_sync(0xffffffff, f1[i], 8); f1[i] += __shfl_xor_sync(0xffffffff, f1[i], 16);
        f2[i] += __shfl_xor_sync(0xffffffff, f2[i], 8); f2[i] += __shfl_xor_sync(0xffffffff, f2[i], 16);
    }

    if (tok_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128 + d_lane * 16;
        float4* out0 = reinterpret_cast<float4*>(mid_out + out_base + 0 * 128);
        float4* out1 = reinterpret_cast<float4*>(mid_out + out_base + 1 * 128);
        float4* out2 = reinterpret_cast<float4*>(mid_out + out_base + 2 * 128);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            out0[w] = make_float4(f0[w*4], f0[w*4+1], f0[w*4+2], f0[w*4+3]);
            out1[w] = make_float4(f1[w*4], f1[w*4+1], f1[w*4+2], f1[w*4+3]);
            out2[w] = make_float4(f2[w*4], f2[w*4+1], f2[w*4+2], f2[w*4+3]);
        }
    }
    if (lane == 0) {
        int64_t stat_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3;
        mid_lse[stat_base + 0] = m0 * LN2;
        mid_lse[stat_base + 1] = m1 * LN2;
        mid_lse[stat_base + 2] = m2 * LN2;
        mid_sum[stat_base + 0] = l0;
        mid_sum[stat_base + 1] = l1;
        mid_sum[stat_base + 2] = l2;
    }
}
// variant d (mode == 3): 2-step ahead register prefetch + half2 accumulators + prmt s8->h2 + exp2f + warp-uniform rescale skip
__global__ void dp4a_opt2_half2_pref2_stage1_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len, int num_splits, int split_tokens
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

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
    float qs0 = qs_base[0] * LOG2E;
    float qs1 = qs_base[1] * LOG2E;
    float qs2 = qs_base[2] * LOG2E;

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;

    __half2 acc0[8], acc1[8], acc2[8];
    const __half2 z2 = u32_as_h2(0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = z2; acc1[i] = z2; acc2[i] = z2;
    }

    const int kv_stride_tok = 8 * 128;
    const int8_t* k_batch = k_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const int8_t* v_batch = v_int8 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 16;
    const __half* sv_batch = s_v_tok + (int64_t)b * seq_len * 8 + h_kv;

    // Prologue: prime 2 stages ahead (step 0 and step +4)
    uint4 cur_k = {0, 0, 0, 0}, cur_v = {0, 0, 0, 0};
    float cur_sv = 0.0f;
    int t0 = tok_start + tok_lane;
    bool cur_valid = (t0 < tok_end);
    if (cur_valid) {
        cur_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t0 * kv_stride_tok);
        cur_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t0 * kv_stride_tok);
        cur_sv = __half2float(sv_batch[(int64_t)t0 * 8]);
    }

    uint4 nxt1_k = {0, 0, 0, 0}, nxt1_v = {0, 0, 0, 0};
    float nxt1_sv = 0.0f;
    int t1 = tok_start + 4 + tok_lane;
    bool nxt1_valid = (t1 < tok_end);
    if (nxt1_valid) {
        nxt1_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t1 * kv_stride_tok);
        nxt1_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t1 * kv_stride_tok);
        nxt1_sv = __half2float(sv_batch[(int64_t)t1 * 8]);
    }

    for (int t_base = tok_start; t_base < tok_end; t_base += 4) {
        int t_next2 = t_base + 8 + tok_lane;
        bool nxt2_valid = (t_next2 < tok_end);
        uint4 nxt2_k = {0, 0, 0, 0}, nxt2_v = {0, 0, 0, 0};
        float nxt2_sv = 0.0f;
        if (nxt2_valid) {
            nxt2_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t_next2 * kv_stride_tok);
            nxt2_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t_next2 * kv_stride_tok);
            nxt2_sv = __half2float(sv_batch[(int64_t)t_next2 * 8]);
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

        if (cm0 > m0) {
            float alpha0 = exp2f(m0 - cm0);
            l0 *= alpha0;
            __half2 a0_h2 = __float2half2_rn(alpha0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc0[i] = __hmul2(acc0[i], a0_h2);
            m0 = cm0;
        }
        if (cm1 > m1) {
            float alpha1 = exp2f(m1 - cm1);
            l1 *= alpha1;
            __half2 a1_h2 = __float2half2_rn(alpha1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = __hmul2(acc1[i], a1_h2);
            m1 = cm1;
        }
        if (cm2 > m2) {
            float alpha2 = exp2f(m2 - cm2);
            l2 *= alpha2;
            __half2 a2_h2 = __float2half2_rn(alpha2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc2[i] = __hmul2(acc2[i], a2_h2);
            m2 = cm2;
        }

        float p0 = cur_valid ? exp2f(s0 - m0) : 0.0f;
        float p1 = cur_valid ? exp2f(s1 - m1) : 0.0f;
        float p2 = cur_valid ? exp2f(s2 - m2) : 0.0f;

        float ps0 = p0 + __shfl_xor_sync(0xffffffff, p0, 8); ps0 += __shfl_xor_sync(0xffffffff, ps0, 16);
        float ps1 = p1 + __shfl_xor_sync(0xffffffff, p1, 8); ps1 += __shfl_xor_sync(0xffffffff, ps1, 16);
        float ps2 = p2 + __shfl_xor_sync(0xffffffff, p2, 8); ps2 += __shfl_xor_sync(0xffffffff, ps2, 16);

        l0 += ps0; l1 += ps1; l2 += ps2;

        __half2 w0_h2 = __float2half2_rn(p0 * cur_sv);
        __half2 w1_h2 = __float2half2_rn(p1 * cur_sv);
        __half2 w2_h2 = __float2half2_rn(p2 * cur_sv);

        uint32_t vw[4] = {cur_v.x, cur_v.y, cur_v.z, cur_v.w};
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            __half2 v01, v23;
            unpack_s8x4_to_h2(vw[word], v01, v23);
            acc0[word * 2 + 0] = __hfma2(w0_h2, v01, acc0[word * 2 + 0]);
            acc0[word * 2 + 1] = __hfma2(w0_h2, v23, acc0[word * 2 + 1]);
            acc1[word * 2 + 0] = __hfma2(w1_h2, v01, acc1[word * 2 + 0]);
            acc1[word * 2 + 1] = __hfma2(w1_h2, v23, acc1[word * 2 + 1]);
            acc2[word * 2 + 0] = __hfma2(w2_h2, v01, acc2[word * 2 + 0]);
            acc2[word * 2 + 1] = __hfma2(w2_h2, v23, acc2[word * 2 + 1]);
        }

        // Shift pipeline registers
        cur_k = nxt1_k; cur_v = nxt1_v; cur_sv = nxt1_sv; cur_valid = nxt1_valid;
        nxt1_k = nxt2_k; nxt1_v = nxt2_v; nxt1_sv = nxt2_sv; nxt1_valid = nxt2_valid;
    }

    float f0[16], f1[16], f2[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 p0 = __half22float2(acc0[i]); f0[i*2] = p0.x; f0[i*2+1] = p0.y;
        float2 p1 = __half22float2(acc1[i]); f1[i*2] = p1.x; f1[i*2+1] = p1.y;
        float2 p2 = __half22float2(acc2[i]); f2[i*2] = p2.x; f2[i*2+1] = p2.y;
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        f0[i] += __shfl_xor_sync(0xffffffff, f0[i], 8); f0[i] += __shfl_xor_sync(0xffffffff, f0[i], 16);
        f1[i] += __shfl_xor_sync(0xffffffff, f1[i], 8); f1[i] += __shfl_xor_sync(0xffffffff, f1[i], 16);
        f2[i] += __shfl_xor_sync(0xffffffff, f2[i], 8); f2[i] += __shfl_xor_sync(0xffffffff, f2[i], 16);
    }

    if (tok_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128 + d_lane * 16;
        float4* out0 = reinterpret_cast<float4*>(mid_out + out_base + 0 * 128);
        float4* out1 = reinterpret_cast<float4*>(mid_out + out_base + 1 * 128);
        float4* out2 = reinterpret_cast<float4*>(mid_out + out_base + 2 * 128);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            out0[w] = make_float4(f0[w*4], f0[w*4+1], f0[w*4+2], f0[w*4+3]);
            out1[w] = make_float4(f1[w*4], f1[w*4+1], f1[w*4+2], f1[w*4+3]);
            out2[w] = make_float4(f2[w*4], f2[w*4+1], f2[w*4+2], f2[w*4+3]);
        }
    }
    if (lane == 0) {
        int64_t stat_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3;
        mid_lse[stat_base + 0] = m0 * LN2;
        mid_lse[stat_base + 1] = m1 * LN2;
        mid_lse[stat_base + 2] = m2 * LN2;
        mid_sum[stat_base + 0] = l0;
        mid_sum[stat_base + 1] = l1;
        mid_sum[stat_base + 2] = l2;
    }
}
extern "C" void launch_dp4a_opt2_stage1_raw(
    int mode,
    const int8_t* q_int8, const float* q_scale,
    const int8_t* k_int8, const int8_t* v_int8, const void* s_v_tok,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int seq_len, int num_splits, cudaStream_t stream
) {
    int split_tokens = (seq_len + num_splits - 1) / num_splits;
    int grid = b * 8 * num_splits;
    const __half* sv = reinterpret_cast<const __half*>(s_v_tok);
    if (mode == 3) {
        dp4a_opt2_half2_pref2_stage1_kernel<<<grid, 32, 0, stream>>>(
            q_int8, q_scale, k_int8, v_int8, sv, mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
    } else if (mode == 2) {
        dp4a_opt2_half2_branchless_stage1_kernel<<<grid, 32, 0, stream>>>(
            q_int8, q_scale, k_int8, v_int8, sv, mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
    } else if (mode == 1) {
        dp4a_opt2_half2_stage1_kernel<<<grid, 32, 0, stream>>>(
            q_int8, q_scale, k_int8, v_int8, sv, mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
    } else {
        dp4a_opt2_fp32_stage1_kernel<<<grid, 32, 0, stream>>>(
            q_int8, q_scale, k_int8, v_int8, sv, mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
    }
}