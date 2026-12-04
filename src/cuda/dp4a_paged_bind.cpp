#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" void launch_dp4a_paged_raw(
    const int8_t* q_int8, const float* q_scale,
    const int8_t* k_cache, const int8_t* v_cache, const void* sv_cache,
    const int32_t* block_table, const int32_t* seq_lens,
    float* mid_out, float* mid_lse, float* mid_sum,
    int b, int bt_stride, int num_splits, cudaStream_t stream
);

void launch_dp4a_paged_stage1(
    torch::Tensor q_int8, torch::Tensor q_scale,
    torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor sv_cache,
    torch::Tensor block_table, torch::Tensor seq_lens,
    torch::Tensor mid_out, torch::Tensor mid_lse, torch::Tensor mid_sum,
    int num_splits
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    launch_dp4a_paged_raw(
        q_int8.data_ptr<int8_t>(), q_scale.data_ptr<float>(),
        k_cache.data_ptr<int8_t>(), v_cache.data_ptr<int8_t>(), sv_cache.data_ptr(),
        block_table.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
        mid_out.data_ptr<float>(), mid_lse.data_ptr<float>(), mid_sum.data_ptr<float>(),
        q_int8.size(0), block_table.size(1), num_splits, stream
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_dp4a_paged_stage1", &launch_dp4a_paged_stage1, "paged int8 dp4a reg-prefetch stage 1");
}