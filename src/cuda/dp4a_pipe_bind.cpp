#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" void launch_dp4a_pipelined_raw(
    int mode, const int8_t* q_int8, const float* q_scale,
    const int8_t* k_int8, const int8_t* v_int8, const void* s_v_tok,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int seq_len, int num_splits, cudaStream_t stream
);

void launch_dp4a_pipe_stage1(
    int mode, torch::Tensor q_int8, torch::Tensor q_scale,
    torch::Tensor k_int8, torch::Tensor v_int8, torch::Tensor s_v_tok,
    torch::Tensor mid_out, torch::Tensor mid_lse, torch::Tensor mid_sum,
    int num_splits
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_dp4a_pipelined_raw(
        mode, q_int8.data_ptr<int8_t>(), q_scale.data_ptr<float>(),
        k_int8.data_ptr<int8_t>(), v_int8.data_ptr<int8_t>(), s_v_tok.data_ptr(),
        mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(), mid_sum.data_ptr<float>(),
        q_int8.size(0), k_int8.size(1), num_splits, stream
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_dp4a_pipe_stage1", &launch_dp4a_pipe_stage1, "dp4a reg-prefetch and 1-warp cp.async kernels");
}
