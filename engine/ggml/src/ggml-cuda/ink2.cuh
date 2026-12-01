#include "common.cuh"

void ggml_cuda_op_ink2_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_ink2_rel_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_ink2_rht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_ink2_rht_mixed_supported(const ggml_tensor * dst);
void ggml_cuda_op_ink2_glue(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ink2_rht_router_launch(const float * x, const float * Bt, const float * si, float scale, float * y,
                            const float * w, const float * xw, float * dst, int ncols, int stride_row, int rows,
                            cudaStream_t stream);

// the decode producers' element forms, shared by their kernels and the ggml_ink2_rht_pro bridges (bitwise the same):
// the unary/chain kernels' sigmoid and k_ink2_swiglu's soft-capped SwiGLU, softcap(g, 4) * sigmoid(g) * softcap(u, 25)
static __device__ __forceinline__ float ink2_sigmoid1(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float ink2_swiglu1(float g, float u) {
    const float gc = tanhf(g * 0.25f) * 4.0f;
    const float uc = tanhf(u * (1.0f / 25.0f)) * 25.0f;
    return (gc * ink2_sigmoid1(g)) * uc;
}
