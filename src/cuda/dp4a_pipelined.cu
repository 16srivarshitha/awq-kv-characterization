#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ void unpack_s8x4_p(uint32_t w, float &v0, float &v1, float &v2, float &v3) {
    v0 = (float)((int8_t)(w & 0xFF));
    v1 = (float)((int8_t)((w >> 8) & 0xFF));
    v2 = (float)((int8_t)((w >> 16) & 0xFF));
    v3 = (float)((int8_t)((w >> 24) & 0xFF));
}

__device__ __forceinline__ void cp_async_16_pred(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// 1. int8 dp4a with 2-tile register prefetching
__global__ void dp4a_reg_prefetch_stage1_kernel(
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
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];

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
            unpack_s8x4_p(vw[word], v0, v1, v2, v3);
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
        mid_lse[stat_base + 0] = m0; mid_lse[stat_base + 1] = m1; mid_lse[stat_base + 2] = m2;
        mid_sum[stat_base + 0] = l0; mid_sum[stat_base + 1] = l1; mid_sum[stat_base + 2] = l2;
    }
}

// 2. fp16 simt with 128-bit uint4 register prefetch (1 warp, 2 tokens/step)
__global__ void fp16_reg_prefetch_stage1_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ k_fp16,
    const __half* __restrict__ v_fp16,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int seq_len, int num_splits, int split_tokens, float sm_scale
) {
    int pid = blockIdx.x;
    int split_idx = pid % num_splits;
    int rem = pid / num_splits;
    int h_kv = rem % 8;
    int b = rem / 8;

    int lane = threadIdx.x;
    int tok_lane = lane >> 4;   // 0..1 (2 tokens per step)
    int d_lane = lane & 15;     // 0..15 (each handles 8 halfs via uint4 = 128 halfs)

    int tok_start = split_idx * split_tokens;
    int tok_end = min(tok_start + split_tokens, seq_len);

    const uint4* q_base = reinterpret_cast<const uint4*>(q_fp16 + ((int64_t)(b * 8 + h_kv) * 3) * 128);
    uint4 q0 = q_base[0 * 16 + d_lane];
    uint4 q1 = q_base[1 * 16 + d_lane];
    uint4 q2 = q_base[2 * 16 + d_lane];

    const half2* q0_h2 = reinterpret_cast<const half2*>(&q0);
    const half2* q1_h2 = reinterpret_cast<const half2*>(&q1);
    const half2* q2_h2 = reinterpret_cast<const half2*>(&q2);

    float m0 = -1e20f, m1 = -1e20f, m2 = -1e20f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float acc0[8] = {0.0f}, acc1[8] = {0.0f}, acc2[8] = {0.0f};

    const int kv_stride_tok = 8 * 128;
    const __half* k_batch = k_fp16 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 8;
    const __half* v_batch = v_fp16 + (int64_t)b * seq_len * kv_stride_tok + h_kv * 128 + d_lane * 8;

    uint4 cur_k = {0, 0, 0, 0}, cur_v = {0, 0, 0, 0};
    bool cur_valid = (tok_start + tok_lane < tok_end);
    if (cur_valid) {
        int t0 = tok_start + tok_lane;
        cur_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t0 * kv_stride_tok);
        cur_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t0 * kv_stride_tok);
    }

    for (int t_base = tok_start; t_base < tok_end; t_base += 2) {
        int t_next = t_base + 2 + tok_lane;
        bool next_valid = (t_next < tok_end);
        uint4 nxt_k = {0, 0, 0, 0}, nxt_v = {0, 0, 0, 0};
        if (next_valid) {
            nxt_k = *reinterpret_cast<const uint4*>(k_batch + (int64_t)t_next * kv_stride_tok);
            nxt_v = *reinterpret_cast<const uint4*>(v_batch + (int64_t)t_next * kv_stride_tok);
        }

        const half2* k_h2 = reinterpret_cast<const half2*>(&cur_k);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float kx = __half2float(k_h2[j].x), ky = __half2float(k_h2[j].y);
            d0 += kx * __half2float(q0_h2[j].x) + ky * __half2float(q0_h2[j].y);
            d1 += kx * __half2float(q1_h2[j].x) + ky * __half2float(q1_h2[j].y);
            d2 += kx * __half2float(q2_h2[j].x) + ky * __half2float(q2_h2[j].y);
        }

        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffff, d0, off);
            d1 += __shfl_xor_sync(0xffffffff, d1, off);
            d2 += __shfl_xor_sync(0xffffffff, d2, off);
        }

        float s0 = cur_valid ? (d0 * sm_scale) : -1e20f;
        float s1 = cur_valid ? (d1 * sm_scale) : -1e20f;
        float s2 = cur_valid ? (d2 * sm_scale) : -1e20f;

        float cm0 = fmaxf(s0, __shfl_xor_sync(0xffffffff, s0, 16));
        float cm1 = fmaxf(s1, __shfl_xor_sync(0xffffffff, s1, 16));
        float cm2 = fmaxf(s2, __shfl_xor_sync(0xffffffff, s2, 16));

        float nm0 = fmaxf(m0, cm0), nm1 = fmaxf(m1, cm1), nm2 = fmaxf(m2, cm2);
        float alpha0 = __expf(m0 - nm0), alpha1 = __expf(m1 - nm1), alpha2 = __expf(m2 - nm2);
        float p0 = cur_valid ? __expf(s0 - nm0) : 0.0f;
        float p1 = cur_valid ? __expf(s1 - nm1) : 0.0f;
        float p2 = cur_valid ? __expf(s2 - nm2) : 0.0f;

        float ps0 = p0 + __shfl_xor_sync(0xffffffff, p0, 16);
        float ps1 = p1 + __shfl_xor_sync(0xffffffff, p1, 16);
        float ps2 = p2 + __shfl_xor_sync(0xffffffff, p2, 16);

        l0 = l0 * alpha0 + ps0; l1 = l1 * alpha1 + ps1; l2 = l2 * alpha2 + ps2;
        m0 = nm0; m1 = nm1; m2 = nm2;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] *= alpha0; acc1[i] *= alpha1; acc2[i] *= alpha2;
        }

        const half2* v_h2 = reinterpret_cast<const half2*>(&cur_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float vx = __half2float(v_h2[j].x), vy = __half2float(v_h2[j].y);
            acc0[j*2+0] += p0 * vx; acc0[j*2+1] += p0 * vy;
            acc1[j*2+0] += p1 * vx; acc1[j*2+1] += p1 * vy;
            acc2[j*2+0] += p2 * vx; acc2[j*2+1] += p2 * vy;
        }

        cur_k = nxt_k; cur_v = nxt_v; cur_valid = next_valid;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] += __shfl_xor_sync(0xffffffff, acc0[i], 16);
        acc1[i] += __shfl_xor_sync(0xffffffff, acc1[i], 16);
        acc2[i] += __shfl_xor_sync(0xffffffff, acc2[i], 16);
    }

    if (tok_lane == 0) {
        int64_t out_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3 * 128 + d_lane * 8;
        float4* out0 = reinterpret_cast<float4*>(mid_out + out_base + 0 * 128);
        float4* out1 = reinterpret_cast<float4*>(mid_out + out_base + 1 * 128);
        float4* out2 = reinterpret_cast<float4*>(mid_out + out_base + 2 * 128);
        out0[0] = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        out0[1] = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
        out1[0] = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        out1[1] = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
        out2[0] = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
        out2[1] = make_float4(acc2[4], acc2[5], acc2[6], acc2[7]);
    }
    if (lane == 0) {
        int64_t stat_base = ((int64_t)(b * 8 + h_kv) * num_splits + split_idx) * 3;
        mid_lse[stat_base + 0] = m0; mid_lse[stat_base + 1] = m1; mid_lse[stat_base + 2] = m2;
        mid_sum[stat_base + 0] = l0; mid_sum[stat_base + 1] = l1; mid_sum[stat_base + 2] = l2;
    }
}

extern "C" void launch_dp4a_pipelined_raw(
    int mode,
    const int8_t* q_int8, const float* q_scale,
    const int8_t* k_int8, const int8_t* v_int8, const void* s_v_tok,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int seq_len, int num_splits, cudaStream_t stream
) {
    int split_tokens = (seq_len + num_splits - 1) / num_splits;
    int grid = b * 8 * num_splits;
    const __half* sv = reinterpret_cast<const __half*>(s_v_tok);
    if (mode == 1) {
        dp4a_reg_prefetch_stage1_kernel<<<grid, 32, 0, stream>>>(
            q_int8, q_scale, k_int8, v_int8, sv, mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens);
    }
}

extern "C" void launch_fp16_reg_prefetch_stage1(
    const void* q_fp16, const void* k_fp16, const void* v_fp16,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int seq_len, int num_splits, float sm_scale, cudaStream_t stream
) {
    int split_tokens = (seq_len + num_splits - 1) / num_splits;
    int grid = b * 8 * num_splits;
    fp16_reg_prefetch_stage1_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __half*>(q_fp16),
        reinterpret_cast<const __half*>(k_fp16),
        reinterpret_cast<const __half*>(v_fp16),
        mid_out, mid_lse, mid_sum, seq_len, num_splits, split_tokens, sm_scale);
}
// 3. int8 dp4a reg-prefetch with fused last-warp parallel stage 2 merge
__global__ void dp4a_reg_prefetch_fused_kernel(
    const int8_t* __restrict__ q_int8,
    const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const __half* __restrict__ s_v_tok,
    float* __restrict__ mid_out,
    float* __restrict__ mid_lse,
    float* __restrict__ mid_sum,
    int32_t* __restrict__ counters,
    __half* __restrict__ final_out,
    int seq_len, int num_splits, int split_tokens
) {
    __shared__ float smem_w[3][256];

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
    float qs0 = qs_base[0], qs1 = qs_base[1], qs2 = qs_base[2];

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
            unpack_s8x4_p(vw[word], v0, v1, v2, v3);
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
        mid_lse[stat_base + 0] = m0; mid_lse[stat_base + 1] = m1; mid_lse[stat_base + 2] = m2;
        mid_sum[stat_base + 0] = l0; mid_sum[stat_base + 1] = l1; mid_sum[stat_base + 2] = l2;
    }

    __syncwarp();
    __threadfence();

    int old = 0;
    if (lane == 0) {
        old = atomicAdd(&counters[b * 8 + h_kv], 1);
    }
    old = __shfl_sync(0xffffffff, old, 0);
    if (old != num_splits - 1) {
        return;
    }
    // reset counter in last warp so cuda graphs need no separate memset
    if (lane == 0) {
        counters[b * 8 + h_kv] = 0;
    }

    // parallel warp-level max and sum across splits (using __ldcg to bypass stale l1 lines)
    int64_t bh_stat_base = (int64_t)(b * 8 + h_kv) * num_splits * 3;
    float m_loc0 = -1e20f, m_loc1 = -1e20f, m_loc2 = -1e20f;
    for (int s = lane; s < num_splits; s += 32) {
        int64_t sb = bh_stat_base + (int64_t)s * 3;
        m_loc0 = fmaxf(m_loc0, __ldcg(&mid_lse[sb + 0]));
        m_loc1 = fmaxf(m_loc1, __ldcg(&mid_lse[sb + 1]));
        m_loc2 = fmaxf(m_loc2, __ldcg(&mid_lse[sb + 2]));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        m_loc0 = fmaxf(m_loc0, __shfl_xor_sync(0xffffffff, m_loc0, off));
        m_loc1 = fmaxf(m_loc1, __shfl_xor_sync(0xffffffff, m_loc1, off));
        m_loc2 = fmaxf(m_loc2, __shfl_xor_sync(0xffffffff, m_loc2, off));
    }
    float m_glob0 = m_loc0, m_glob1 = m_loc1, m_glob2 = m_loc2;

    float l_loc0 = 0.0f, l_loc1 = 0.0f, l_loc2 = 0.0f;
    for (int s = lane; s < num_splits; s += 32) {
        int64_t sb = bh_stat_base + (int64_t)s * 3;
        float w0 = __expf(__ldcg(&mid_lse[sb + 0]) - m_glob0);
        float w1 = __expf(__ldcg(&mid_lse[sb + 1]) - m_glob1);
        float w2 = __expf(__ldcg(&mid_lse[sb + 2]) - m_glob2);
        l_loc0 += __ldcg(&mid_sum[sb + 0]) * w0;
        l_loc1 += __ldcg(&mid_sum[sb + 1]) * w1;
        l_loc2 += __ldcg(&mid_sum[sb + 2]) * w2;
        if (s < 256) {
            smem_w[0][s] = w0;
            smem_w[1][s] = w1;
            smem_w[2][s] = w2;
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        l_loc0 += __shfl_xor_sync(0xffffffff, l_loc0, off);
        l_loc1 += __shfl_xor_sync(0xffffffff, l_loc1, off);
        l_loc2 += __shfl_xor_sync(0xffffffff, l_loc2, off);
    }
    __syncwarp();

    float inv_l0 = 1.0f / l_loc0;
    float inv_l1 = 1.0f / l_loc1;
    float inv_l2 = 1.0f / l_loc2;

    // each lane merges 4 contiguous channels across splits via independent float4 loads
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int64_t bh_out_base = (int64_t)(b * 8 + h_kv) * num_splits * 3 * 128 + lane * 4;

    if (num_splits <= 256) {
        #pragma unroll 4
        for (int s = 0; s < num_splits; ++s) {
            float w0 = smem_w[0][s];
            float w1 = smem_w[1][s];
            float w2 = smem_w[2][s];
            int64_t off = bh_out_base + (int64_t)s * 3 * 128;
            float4 a0 = __ldcg(reinterpret_cast<const float4*>(mid_out + off + 0 * 128));
            float4 a1 = __ldcg(reinterpret_cast<const float4*>(mid_out + off + 1 * 128));
            float4 a2 = __ldcg(reinterpret_cast<const float4*>(mid_out + off + 2 * 128));
            o0.x += a0.x * w0; o0.y += a0.y * w0; o0.z += a0.z * w0; o0.w += a0.w * w0;
            o1.x += a1.x * w1; o1.y += a1.y * w1; o1.z += a1.z * w1; o1.w += a1.w * w1;
            o2.x += a2.x * w2; o2.y += a2.y * w2; o2.z += a2.z * w2; o2.w += a2.w * w2;
        }
    } else {
        for (int s = 0; s < num_splits; ++s) {
            int64_t sb = bh_stat_base + (int64_t)s * 3;
            float w0 = __expf(__ldcg(&mid_lse[sb + 0]) - m_glob0);
            float w1 = __expf(__ldcg(&mid_lse[sb + 1]) - m_glob1);
            float w2 = __expf(__ldcg(&mid_lse[sb + 2]) - m_glob2);
            int64_t off = bh_out_base + (int64_t)s * 3 * 128;
            float4 a0 = __ldcg(reinterpret_cast<const float4*>(mid_out + off + 0 * 128));
            float4 a1 = __ldcg(reinterpret_cast<const float4*>(mid_out + off + 1 * 128));
            float4 a2 = __ldcg(reinterpret_cast<const float4*>(mid_out + off + 2 * 128));
            o0.x += a0.x * w0; o0.y += a0.y * w0; o0.z += a0.z * w0; o0.w += a0.w * w0;
            o1.x += a1.x * w1; o1.y += a1.y * w1; o1.z += a1.z * w1; o1.w += a1.w * w1;
            o2.x += a2.x * w2; o2.y += a2.y * w2; o2.z += a2.z * w2; o2.w += a2.w * w2;
        }
    }

    int64_t fout_base = (int64_t)(b * 24 + h_kv * 3) * 128 + lane * 4;
    *reinterpret_cast<half2*>(final_out + fout_base + 0 * 128 + 0) = __floats2half2_rn(o0.x * inv_l0, o0.y * inv_l0);
    *reinterpret_cast<half2*>(final_out + fout_base + 0 * 128 + 2) = __floats2half2_rn(o0.z * inv_l0, o0.w * inv_l0);
    *reinterpret_cast<half2*>(final_out + fout_base + 1 * 128 + 0) = __floats2half2_rn(o1.x * inv_l1, o1.y * inv_l1);
    *reinterpret_cast<half2*>(final_out + fout_base + 1 * 128 + 2) = __floats2half2_rn(o1.z * inv_l1, o1.w * inv_l1);
    *reinterpret_cast<half2*>(final_out + fout_base + 2 * 128 + 0) = __floats2half2_rn(o2.x * inv_l2, o2.y * inv_l2);
    *reinterpret_cast<half2*>(final_out + fout_base + 2 * 128 + 2) = __floats2half2_rn(o2.z * inv_l2, o2.w * inv_l2);
}

extern "C" void launch_dp4a_fused_raw(
    const int8_t* q_int8, const float* q_scale,
    const int8_t* k_int8, const int8_t* v_int8, const void* s_v_tok,
    float* mid_out, float* mid_lse, float* mid_sum,
    int32_t* counters, void* final_out,
    int b, int seq_len, int num_splits, cudaStream_t stream
) {
    int split_tokens = (seq_len + num_splits - 1) / num_splits;
    int grid = b * 8 * num_splits;
    dp4a_reg_prefetch_fused_kernel<<<grid, 32, 0, stream>>>(
        q_int8, q_scale, k_int8, v_int8, reinterpret_cast<const __half*>(s_v_tok),
        mid_out, mid_lse, mid_sum, counters, reinterpret_cast<__half*>(final_out),
        seq_len, num_splits, split_tokens
    );
}