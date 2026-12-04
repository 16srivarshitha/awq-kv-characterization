#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" void launch_int4_q_prescale_raw(
    const void* q_in, const float* s_k,
    int8_t* q_int8_buf, float* q_scale_buf, float* q_bias_buf,
    int b, cudaStream_t stream
);

extern "C" void launch_int4_dp4a_stage1_raw(
    int variant, int asym_v,
    const int8_t* q_int8, const float* q_scale, const float* q_bias,
    const uint8_t* k_int4, const uint8_t* v_int4,
    const void* s_v_tok, const void* v_off_tok,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int seq_len, int num_splits, cudaStream_t stream
);

void launch_int4_q_prescale(
    torch::Tensor q_in, torch::Tensor s_k,
    torch::Tensor q_int8_buf, torch::Tensor q_scale_buf, torch::Tensor q_bias_buf
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_int4_q_prescale_raw(
        q_in.data_ptr(), s_k.data_ptr<float>(),
        q_int8_buf.data_ptr<int8_t>(), q_scale_buf.data_ptr<float>(), q_bias_buf.data_ptr<float>(),
        q_in.size(0), stream
    );
}

void launch_int4_dp4a_stage1(
    int variant,
    torch::Tensor q_int8, torch::Tensor q_scale, torch::Tensor q_bias,
    torch::Tensor k_int4, torch::Tensor v_int4, torch::Tensor s_v_tok,
    c10::optional<torch::Tensor> v_off_tok,
    torch::Tensor mid_out, torch::Tensor mid_lse, torch::Tensor mid_sum,
    int num_splits
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int asym_v = v_off_tok.has_value() ? 1 : 0;
    const void* vo_ptr = asym_v ? v_off_tok.value().data_ptr() : nullptr;
    launch_int4_dp4a_stage1_raw(
        variant, asym_v,
        q_int8.data_ptr<int8_t>(), q_scale.data_ptr<float>(), q_bias.data_ptr<float>(),
        k_int4.data_ptr<uint8_t>(), v_int4.data_ptr<uint8_t>(),
        s_v_tok.data_ptr(), vo_ptr,
        mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(), mid_sum.data_ptr<float>(),
        q_int8.size(0), k_int4.size(1), num_splits, stream
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_int4_q_prescale", &launch_int4_q_prescale, "int4 prescale and permute q to int8");
    m.def("launch_int4_dp4a_stage1", &launch_int4_dp4a_stage1, "int4 dp4a stage 1 (0=orig, 1=reg_prefetch)");
}