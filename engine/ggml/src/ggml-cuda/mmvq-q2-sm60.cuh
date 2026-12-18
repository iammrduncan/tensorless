#pragma once

#include "common.cuh"

// sm_60 Q2_0 GEMV (1-8 columns) with exact-integer fp16 (HFMA2) dot products, see mmvq-q2-sm60.cu.
// Returns false when the shape is not covered; the caller then runs the stock MMVQ path.
// pw_staged (3+ columns): the staged activations of this vy_q8_1 from ggml_cuda_mmv_q2_0_sm60_stage or _quantize_stage,
// or nullptr to build them here in pool memory.
bool ggml_cuda_mmv_q2_0_sm60(
        const void * vx, const void * vy_q8_1, float * dst,
        int64_t ncols_x, int64_t nrows_x, int64_t ncols_dst,
        int64_t stride_row_x, int64_t stride_col_y, int64_t stride_col_dst, ggml_cuda_pool & pool, cudaStream_t stream,
        const void * pw_staged);

// The staged layout of 3-8 columns of ncols_x weights (a multiple of 1024): its size in bytes, the pre-pass that
// builds it from a q8_1 buffer, and the quantize that writes the q8_1 buffer and the layout in one launch (x: f32
// src1 with s01 floats between columns; the q8_1 buffer has ncols_x/32 blocks a column).
bool   ggml_cuda_mmv_q2_0_sm60_stage_ok(int64_t ncols_x, int64_t ncols_dst);
size_t ggml_cuda_mmv_q2_0_sm60_pre_bytes(int64_t ncols_x, int64_t ncols_dst);
void   ggml_cuda_mmv_q2_0_sm60_stage(const void * vy_q8_1, void * pw, int64_t ncols_x, int64_t ncols_dst,
        int64_t stride_col_y, cudaStream_t stream);
void   ggml_cuda_mmv_q2_0_sm60_quantize_stage(const float * x, int64_t s01, void * vy_q8_1, void * pw,
        int64_t ncols_x, int64_t ncols_dst, cudaStream_t stream);

// One-time scan (cached per data pointer): true when the Q2_0 tensor holds no code 3, which the kernel's exact
// fp16 sums do not cover. Only for tensors whose data does not change (weights).
bool ggml_cuda_mmv_q2_0_sm60_ternary(const void * vx, int64_t nblocks, cudaStream_t stream);

// GGML_CUDA_Q2_SM60=0 turns the kernel off (on by default for cc 6.0).
bool ggml_cuda_mmv_q2_0_sm60_enabled(int cc);
