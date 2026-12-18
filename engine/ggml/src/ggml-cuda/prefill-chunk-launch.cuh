#pragma once

#include <cstdint>

#include <cublas_v2.h>
#include <cuda_runtime.h>

// Full-chunk launch for the chunked F32 GEMM of ggml-cuda.cu (GGML_CUDA_PREFILL_CHUNK_GEMM): a square product
// (M == K <= 256) whose columns are issued as n_full chunks of chunk_n. Returns true when it has issued those
// chunks, either by the cuBLAS calls it makes itself on a first use or by one relaunch of the captured kernel.
// Returns false when the caller must run its own chunk loop.
bool ggml_cuda_prefill_chunks_launch(cudaStream_t stream, cublasHandle_t handle, int64_t M, int64_t K, int64_t n_full,
                                     int64_t chunk_n, const float * alpha, const float * A, int64_t lda, const float * B,
                                     int64_t ldb, const float * beta, float * C, int64_t ldc);
