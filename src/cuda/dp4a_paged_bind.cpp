#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

extern "C" void launch_quant_write_paged_kv_raw(
    const void* key, const void* value, const float* s_k, const int64_t* slot_mapping,
    int8_t* k_cache, int8_t* v_cache, float* sv_cache,
    int num_tokens, int64_t key_stride_tok, int64_t key_stride_h,
    int64_t val_stride_tok, int64_t val_stride_h,
    int64_t blk_kv_stride, int64_t blk_sv_stride,
    bool is_bf16, cudaStream_t stream
);

extern "C" void launch_dp4a_paged_raw(
    const int8_t* q_int8, const float* q_scale,
    const int8_t* k_cache, const int8_t* v_cache, const float* sv_cache,
    const int32_t* block_table, const int32_t* seq_lens,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int64_t blk_kv_stride, int64_t blk_sv_stride, int64_t bt_stride,
    int num_splits, cudaStream_t stream
);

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
);

void quantize_and_write_paged_kv(
    torch::Tensor key, torch::Tensor value, torch::Tensor s_k, torch::Tensor slot_mapping,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor sv_cache
) {
    auto dtype = key.scalar_type();
    TORCH_CHECK(dtype == at::ScalarType::Half || dtype == at::ScalarType::BFloat16,
                "key/value must be float16 or bfloat16");
    TORCH_CHECK(value.scalar_type() == dtype, "key and value dtypes must match");
    TORCH_CHECK(sv_cache.scalar_type() == at::ScalarType::Float, "sv_cache must be float32");
    TORCH_CHECK(key.stride(2) == 1 && value.stride(2) == 1, "key/value last dim must be contiguous");

    int num_tokens = std::min((int)key.size(0), (int)slot_mapping.size(0));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_quant_write_paged_kv_raw(
        key.data_ptr(), value.data_ptr(), s_k.data_ptr<float>(), slot_mapping.data_ptr<int64_t>(),
        k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), sv_cache.data_ptr<float>(),
        num_tokens, key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        k_cache.stride(0), sv_cache.stride(0), (dtype == at::ScalarType::BFloat16), stream
    );
}

void launch_dp4a_paged_stage1(
    torch::Tensor q_int8, torch::Tensor q_scale,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor sv_cache,
    torch::Tensor block_table, torch::Tensor seq_lens,
    torch::Tensor mid_out, torch::Tensor mid_lse, torch::Tensor mid_sum,
    int num_splits
) {
    TORCH_CHECK(sv_cache.scalar_type() == at::ScalarType::Float, "sv_cache must be float32");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_dp4a_paged_raw(
        q_int8.data_ptr<int8_t>(), q_scale.data_ptr<float>(),
        k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), sv_cache.data_ptr<float>(),
        block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
        mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(), mid_sum.data_ptr<float>(),
        (int)q_int8.size(0), k_cache.stride(0), sv_cache.stride(0), block_table.stride(0),
        num_splits, stream
    );
}

void launch_dp4a_paged_decode(
    torch::Tensor q_in, torch::Tensor s_k,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor sv_cache,
    torch::Tensor block_table, torch::Tensor seq_lens,
    torch::Tensor q_int8_buf, torch::Tensor q_scale_buf,
    torch::Tensor mid_out, torch::Tensor mid_lse, torch::Tensor mid_sum,
    torch::Tensor final_out, int num_splits, double sm_scale
) {
    auto dtype = q_in.scalar_type();
    TORCH_CHECK(dtype == at::ScalarType::Half || dtype == at::ScalarType::BFloat16,
                "q_in must be float16 or bfloat16");
    TORCH_CHECK(final_out.scalar_type() == dtype, "final_out dtype must match q_in");
    TORCH_CHECK(sv_cache.scalar_type() == at::ScalarType::Float, "sv_cache must be float32");
    TORCH_CHECK(q_in.dim() == 3 && final_out.dim() == 3, "q_in and final_out must be 3D [b, 24, 128]");
    TORCH_CHECK(q_in.stride(2) == 1 && final_out.stride(2) == 1, "q_in and final_out last dim must be contiguous");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_dp4a_paged_decode_raw(
        q_in.data_ptr(), s_k.data_ptr<float>(),
        k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), sv_cache.data_ptr<float>(),
        block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
        q_int8_buf.data_ptr<int8_t>(), q_scale_buf.data_ptr<float>(),
        mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(), mid_sum.data_ptr<float>(),
        final_out.data_ptr(), (int)q_in.size(0),
        k_cache.stride(0), sv_cache.stride(0), block_table.stride(0), num_splits,
        q_in.stride(0), q_in.stride(1), final_out.stride(0), final_out.stride(1),
        (float)sm_scale, (dtype == at::ScalarType::BFloat16), stream
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_and_write_paged_kv", &quantize_and_write_paged_kv, "quantize fp16/bf16 kv and scatter into paged int8 caches");
    m.def("launch_dp4a_paged_stage1", &launch_dp4a_paged_stage1, "paged int8 dp4a reg-prefetch stage 1");
    m.def("launch_dp4a_paged_decode", &launch_dp4a_paged_decode, "full paged int8 dp4a decode (q_prescale + stage1 + stage2)");
}