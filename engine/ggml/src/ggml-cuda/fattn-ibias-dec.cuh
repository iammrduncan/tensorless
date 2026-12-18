#pragma once

#include "common.cuh"

// One-query decode flash attention with the indexed bias, f16 K/V, D = 128, GQA 1..4 (fattn-ibias-dec.cu).
bool ggml_cuda_fattn_ibias_dec_applicable(const ggml_tensor * dst);
void ggml_cuda_fattn_ibias_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
