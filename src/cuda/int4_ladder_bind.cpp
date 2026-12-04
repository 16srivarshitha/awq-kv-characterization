#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" void launch_int4_ladder_rung(
    int rung,
    const int8_t* q_int8, const float* q_scale, const float* q_bias,
    const uint8_t* k_int4, const uint8_t* v_int4, const void* s_v_tok,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int seq_len, int num_splits, cudaStream_t stream
);

void run_int4_ladder_rung(
    int rung,
    torch::Tensor q_int8, torch::Tensor q_scale, torch::Tensor q_bias,
    torch::Tensor k_int4, torch::Tensor v_int4, torch::Tensor s_v_tok,
    torch::Tensor mid_out, torch::Tensor mid_lse, torch::Tensor mid_sum,
    int num_splits
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_int4_ladder_rung(
        rung,
        q_int8.data_ptr<int8_t>(), q_scale.data_ptr<float>(), q_bias.data_ptr<float>(),
        k_int4.data_ptr<uint8_t>(), v_int4.data_ptr<uint8_t>(), s_v_tok.data_ptr(),
        mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(), mid_sum.data_ptr<float>(),
        q_int8.size(0), k_int4.size(1), num_splits, stream
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_int4_ladder_rung", &run_int4_ladder_rung, "int4 stage 1 diagnostic ladder");
}