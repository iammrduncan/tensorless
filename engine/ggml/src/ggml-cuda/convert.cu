#include "convert.cuh"
#include "dequantize.cuh"
#include "pn-gemm-sm60.cuh"
#include "turbo-quant.cuh"

#include <cstdint>
#include <type_traits>

#define CUDA_Q8_0_NE_ALIGN 2048

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 2 * (int64_t(blockDim.x)*blockIdx.x + threadIdx.x);

    if (i00 >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

            const int64_t ib = ibx0 + i00/qk; // block index
            const int64_t iqs = (i00%qk)/qr; // quant index
            const int64_t iybs = i00 - i00%qk; // y block start index
            const int64_t y_offset = qr == 1 ? 1 : qk/2;

            // dequantize
            float2 v;
            dequantize_kernel(vx, ib, iqs, v);

            const int64_t iy0 = (i0203*ne01 + i01)*ne00 + iybs + iqs;
            y[iy0 + 0]        = ggml_cuda_cast<dst_t>(v.x);
            y[iy0 + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

template <bool need_check>
static __global__ void dequantize_block_q8_0_f16(const void * __restrict__ vx, half * __restrict__ y, const int64_t k) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    constexpr int nint = CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    const int64_t   i0 = CUDA_Q8_0_NE_ALIGN*blockIdx.x;
    const int * x0 = ((int *) vx) + blockIdx.x * nint;
    half2 * y2 = (half2 *) (y + i0);

    __shared__ int vals[nint];

#pragma unroll
    for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
        if (need_check && i0*sizeof(block_q8_0)/QK8_0 + sizeof(int)*(ix0 + threadIdx.x) >= k*sizeof(block_q8_0)/QK8_0) {
            break;
        }

        const int ix = ix0 + threadIdx.x;
        vals[ix] = x0[ix];
    }

    __syncthreads();

#pragma unroll
    for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
        if (need_check && i0 + iy + 2*threadIdx.x >= k) {
            return;
        }

        const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
        const half    d = *b0;
        const char2  qs = ((const char2 *) (b0 + 1))[threadIdx.x % (QK8_0/2)];

        y2[iy/2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
    }
#else
    GGML_UNUSED_VARS(vx, y, k);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

template<typename dst_t>
static __global__ void dequantize_block_q4_0(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_0 * x = (const block_q4_0 *)vx + ib;
    const float d = __half2float(x->d);
    const float dm = -8*d;

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d * (q[l] & 0xF) + dm);
        y[l+16] = ggml_cuda_cast<dst_t>(d * (q[l] >>  4) + dm);
    }
}

template<typename dst_t>
static __global__ void dequantize_block_q4_1(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_1 * x = (const block_q4_1 *)vx + ib;
    const float2 d = __half22float2(x->dm);

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d.x * (q[l] & 0xF) + d.y);
        y[l+16] = ggml_cuda_cast<dst_t>(d.x * (q[l] >>  4) + d.y);
    }
}

#if !defined(GGML_USE_HIP)
template <typename dst_t>
static __device__
__forceinline__ void dequantize_ptq1_0_qs4(uint32_t packed, float d, dst_t * __restrict__ y, int base, int stride) {
    uint32_t v_lo = __byte_perm(packed, 0, 0x4140);
    uint32_t v_hi = __byte_perm(packed, 0, 0x4342);

#    pragma unroll
    for (int t = 0; t < 5; ++t) {
        const uint32_t w_lo = v_lo * 3;
        const uint32_t w_hi = v_hi * 3;
        v_lo                = w_lo & 0x00FF00FF;
        v_hi                = w_hi & 0x00FF00FF;

        const uint32_t q = __vsub4(__byte_perm(w_lo, w_hi, 0x7531), 0x01010101);
#    pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int trit           = (int8_t) (q >> (8 * b));
            y[base + t * stride + b] = ggml_cuda_cast<dst_t>(d * trit);
        }
    }
}

template <typename dst_t>
static __global__ void dequantize_block_ptq1_0(const block_ptq1_0 * __restrict__ x,
                                               dst_t * __restrict__ y,
                                               int64_t nb) {
    constexpr int    threads_per_quant_block     = 8;
    constexpr int    quant_blocks_per_cuda_block = CUDA_DEQUANTIZE_BLOCK_SIZE / threads_per_quant_block;
    // The shared transpose keeps packed-byte ownership while making the CTA stores contiguous.
    __shared__ dst_t dequantized[quant_blocks_per_cuda_block * QK_PTQ1_0];

    const int64_t ib0   = int64_t(blockIdx.x) * quant_blocks_per_cuda_block;
    const int64_t ib    = ib0 + threadIdx.x / threads_per_quant_block;
    const int     lane  = threadIdx.x % threads_per_quant_block;
    const bool    valid = ib < nb;

    const block_ptq1_0 * bq = valid ? x + ib : x;
    float                d  = valid && lane == 7 ? (float) bq->d : 0.0f;
    d                       = __shfl_sync(__activemask(), d, 7, threads_per_quant_block);

    dst_t * out = dequantized + (threadIdx.x / threads_per_quant_block) * QK_PTQ1_0;
    if (valid && lane < 4) {
        const uint32_t packed = ((const uint32_t *) bq->qs)[lane];
        dequantize_ptq1_0_qs4(packed, d, out, 4 * lane, 16);
    } else if (valid && lane < 6) {
        const int      g      = lane - 4;
        const uint32_t packed = ((const uint32_t *) (bq->qs + 16))[g];
        dequantize_ptq1_0_qs4(packed, d, out, 80 + 4 * g, 8);
    } else if (valid && lane == 6) {
        uint32_t v = (uint32_t) bq->qh[0] | ((uint32_t) bq->qh[1] << 16);
#    pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w     = v * 3;
            v                    = w & 0x00FF00FF;
            out[120 + 2 * t + 0] = ggml_cuda_cast<dst_t>(d * ((int) ((w >> 8) & 0xFF) - 1));
            out[120 + 2 * t + 1] = ggml_cuda_cast<dst_t>(d * ((int) ((w >> 24) & 0xFF) - 1));
        }
    }

    __syncthreads();
    const int nblocks   = nb - ib0 < quant_blocks_per_cuda_block ? nb - ib0 : quant_blocks_per_cuda_block;
    const int nelements = nblocks * QK_PTQ1_0;
    for (int i = threadIdx.x; i < nelements; i += CUDA_DEQUANTIZE_BLOCK_SIZE) {
        y[ib0 * QK_PTQ1_0 + i] = dequantized[i];
    }
}

template <typename dst_t>
static void dequantize_row_ptq1_0_cuda(const void * __restrict__ vx,
                                       dst_t * __restrict__ y,
                                       const int64_t k,
                                       cudaStream_t  stream) {
    GGML_ASSERT(k % QK_PTQ1_0 == 0);
    constexpr int quant_blocks_per_cuda_block = CUDA_DEQUANTIZE_BLOCK_SIZE / 8;
    const int64_t nb                          = k / QK_PTQ1_0;
    const int     num_blocks                  = (nb + quant_blocks_per_cuda_block - 1) / quant_blocks_per_cuda_block;
    dequantize_block_ptq1_0<<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>((const block_ptq1_0 *) vx, y, nb);
}
#endif

//================================== k-quants

template<typename dst_t>
static __global__ void dequantize_block_q2_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q2_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q3_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q3_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q4_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q4_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q5_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q5_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q6_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_cr(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    __shared__ float buf[2][QK8_CR];
    dequantize_q6_K(vx, i, buf[0], threadIdx.x);
    __syncthreads();

    float * rd = buf[0];
    float * wr = buf[1];

    for (int len = 4; len <= QK8_CR; len *= 4) {
        const int half = len/4;
        for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
            const int base = j & ~(len - 1);
            const int row  = (j/half) & 3;
            const int col  = j & (half - 1);

            const float a = rd[base + col];
            const float b = rd[base + half + col];
            const float c = rd[base + 2*half + col];
            const float d = rd[base + 3*half + col];

            wr[j] = row == 0 ?  a + b + c - d :
                    row == 1 ?  a + b - c + d :
                    row == 2 ?  a - b + c + d :
                                -a + b + c + d;
        }
        __syncthreads();
        float * tmp = rd;
        rd = wr;
        wr = tmp;
    }

    constexpr float scale = 1.0f/16.0f;
    for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
        yy[i*QK8_CR + j] = ggml_cuda_cast<dst_t>(rd[j]*scale);
    }
}

template<int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block_cr(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    const int i00 = 2*threadIdx.x;
    const int ib = i*(QK8_CR/qk) + i00/qk;
    const int iqs = (i00%qk)/qr;
    const int iybs = i00 - i00%qk;
    const int y_offset = qr == 1 ? 1 : qk/2;

    __shared__ float buf[2][QK8_CR];
    float2 v;
    dequantize_kernel(vx, ib, iqs, v);
    buf[0][iybs + iqs] = v.x;
    buf[0][iybs + iqs + y_offset] = v.y;
    __syncthreads();

    float * rd = buf[0];
    float * wr = buf[1];

    for (int len = 4; len <= QK8_CR; len *= 4) {
        const int half = len/4;
        for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
            const int base = j & ~(len - 1);
            const int row  = (j/half) & 3;
            const int col  = j & (half - 1);

            const float a = rd[base + col];
            const float b = rd[base + half + col];
            const float c = rd[base + 2*half + col];
            const float d = rd[base + 3*half + col];

            wr[j] = row == 0 ?  a + b + c - d :
                    row == 1 ?  a + b - c + d :
                    row == 2 ?  a - b + c + d :
                                -a + b + c + d;
        }
        __syncthreads();
        float * tmp = rd;
        rd = wr;
        wr = tmp;
    }

    constexpr float scale = 1.0f/16.0f;
    for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
        yy[i*QK8_CR + j] = ggml_cuda_cast<dst_t>(rd[j]*scale);
    }
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_m(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_m(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq4_nl(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq4_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_mxfp4(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_mxfp4(vx, i, yy + i*QK_K, threadIdx.x);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + 2*CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / (2*CUDA_DEQUANTIZE_BLOCK_SIZE), (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    dequantize_block<qk, qr, dequantize_kernel><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cont_cuda(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k, cudaStream_t stream) {
    dequantize_block_cuda<qk, qr, dequantize_kernel, dst_t>(vx, y, k, 1, 1, 1, k/qk, k/qk, k/qk, stream);
}

// Fast warp-cooperative TQ4_1S dequant: one warp per 32-element block.
// WHT via __shfl_xor_sync — 16× less compute than the per-element generic template.
template <typename dst_t>
static __global__ void k_dequantize_tq4_1s_warp(
        const block_tq4_1s * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t n_elements) {
    const int64_t block_idx = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (block_idx * 32 + lane >= n_elements) return;

    const block_tq4_1s * blk = &vx[block_idx];
    const float d = (lane < 16) ? __half2float(blk->d0) : __half2float(blk->d1);
    const uint8_t idx = (blk->qs[lane / 2] >> ((lane & 1) * 4)) & 0xF;
    float val = TQ4_CENTROIDS_WEIGHT[idx] * d;

    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float o = __shfl_xor_sync(0xffffffff, val, h);
        val = (lane & h) ? (o - val) : (val + o);
    }
    val *= 0.17677669529663688f * TQ_WEIGHT_SIGNS[lane];

    y[block_idx * 32 + lane] = (dst_t)val;
}

template <typename dst_t>
static void dequantize_tq4_1s_warp_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % 32 == 0);
    const int64_t n_blocks = k / 32;
    const int wpb = 4;
    const dim3 block(32, wpb);
    const dim3 grid((n_blocks + wpb - 1) / wpb);
    k_dequantize_tq4_1s_warp<<<grid, block, 0, stream>>>((const block_tq4_1s *)vx, y, k);
}

// Non-contiguous version for general tensor layouts
template <typename dst_t>
static void dequantize_tq4_1s_warp_nc_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    // For non-contiguous, fall back to generic per-element (rare path)
    dequantize_block_cuda<QK_TQ4_1S, QR_TQ4_1S, dequantize_tq4_1s, dst_t>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, stream);
}

static void dequantize_block_q8_0_f16_cuda(const void * __restrict__ vx, half * __restrict__ y, const int64_t k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if (k % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k);
    }
}

template<typename dst_t>
static void dequantize_row_q2_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q2_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q3_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q3_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_0<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_1_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_1<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q4_K<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q5_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q6_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_cr_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK8_CR;
    dequantize_block_q6_cr<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_cr_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK8_CR;
    dequantize_block_cr<QK5_0, QR5_0, dequantize_q5_0><<<nb, 128, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q8_cr_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK8_CR;
    dequantize_block_cr<QK8_0, QR8_0, dequantize_q8_0><<<nb, 128, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

// In-place repack (opt-in): the 100-byte rep record is [8 x {qs 2xu32, gas 1xu32} = 96][d(2)][pad(2)] per 256
// weights, against the original 98-byte block [d(2)][qs 8x8][gas 8x4]. Reconstruct the ORIGINAL block in
// shared memory and call the same dequantize_iq3_xxs, so byte-identity is structural rather than tested for.
template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs_rep(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    __shared__ uint8_t blk[98];
    if (threadIdx.x < 8) {
        const uint8_t * r = (const uint8_t *) vx + i*100 + 12*threadIdx.x;
        for (int j = 0; j < 8; ++j) { blk[2 + 8*threadIdx.x + j]      = r[j]; }
        for (int j = 0; j < 4; ++j) { blk[2 + 64 + 4*threadIdx.x + j] = r[8 + j]; }
    } else if (threadIdx.x == 8) {
        const uint8_t * r = (const uint8_t *) vx + i*100;
        blk[0] = r[96]; blk[1] = r[97];
    }
    __syncthreads();
    dequantize_iq3_xxs(blk, 0, yy + i*QK_K, threadIdx.x);
}

// Direct decode from the rep record (no smem reconstruction, no barrier): same integers and op order
// as dequantize_iq3_xxs, so the output is bitwise-identical (proven in kernels/repdirect, 2026-10-03).
// Opt in with GGML_CUDA_PREFILL_REP_DIRECT=1.
static bool prefill_rep_direct_on() {
    static const bool on = getenv("GGML_CUDA_PREFILL_REP_DIRECT") != nullptr &&
                           atoi(getenv("GGML_CUDA_PREFILL_REP_DIRECT")) != 0;
    return on;
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs_rep_direct(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t il = tid/8;
    const int64_t ib = tid%8;
    dst_t * y = yy + i*QK_K + 32*ib + 8*il;
    const uint8_t * r = (const uint8_t *) vx + i*100 + 12*ib;
    const uint32_t w = il < 2 ? *(const uint32_t *)(r) : *(const uint32_t *)(r + 4);
    const int sh = (2*il & 3) * 8;
    const uint8_t q0 = (w >> sh) & 0xff;
    const uint8_t q1 = (w >> (sh + 8)) & 0xff;
    const uint32_t aux32 = *(const uint32_t *)(r + 8);
    const uint8_t  * grid1 = (const uint8_t *)(iq3xxs_grid + q0);
    const uint8_t  * grid2 = (const uint8_t *)(iq3xxs_grid + q1);
    const float d = __half2float(*reinterpret_cast<const __half *>((const uint8_t *) vx + i*100 + 96)) * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

// V3-04 DEQUANT-BW: one thread per 4-weight group g (0..63) of the super-block, one float4
// store, tables in shared memory (kernels/repdirect/deq_f4.cu: bitwise, 346/272 GB/s vs 84/92
// for the scalar direct decode at the 17408x5120 shape). Opt in with GGML_CUDA_PREFILL_DEQ_F4=1.
// Float dst only; k must be a multiple of 256*SPB so the grid divides exactly.
static bool prefill_deq_f4_on() {
    static const bool on = getenv("GGML_CUDA_PREFILL_DEQ_F4") != nullptr &&
                           atoi(getenv("GGML_CUDA_PREFILL_DEQ_F4")) != 0;
    return on;
}

// V3-04c: kmask-free sign test (kmask_iq2xs[j] == 1<<j) plus SPT super-blocks per thread.
// The table kmask issues 4 per-lane-indexed LDC.U8 per group (serialized constant replays in the
// SASS); a shift is bit-exact and removes them. SPT=2 doubles per-thread work and was fastest at
// every real shape (deq_f4.cu: XXS 1.46x, S 1.92x over SPB-only).
template<int SPB, int SPT>
static __global__ void dequantize_block_iq3_xxs_rep_f4(const uint8_t * __restrict__ vx, float4 * __restrict__ yy) {
    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t s_signs[128];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_grid[i] = iq3xxs_grid[i];
    for (int i = threadIdx.x; i < 128; i += blockDim.x) s_signs[i] = ksigns_iq2xs[i];
    __syncthreads();
    const int g0 = threadIdx.x % 64;
    const int sg0 = threadIdx.x / 64;
    #pragma unroll
    for (int rr = 0; rr < SPT; ++rr) {
        const int64_t sb = (int64_t) blockIdx.x * (SPB * SPT) + sg0 * SPT + rr;
        const int g = g0;
        const int ib = g >> 3, il = (g & 7) >> 1, half = g & 1;
        const uint8_t * r = vx + sb*100 + 12*ib;
        const uint32_t w = *(const uint32_t *)(r + (il < 2 ? 0 : 4));
        const int sh = (2*il & 3) * 8;
        const uint8_t q = (w >> (sh + 8*half)) & 0xff;
        const uint32_t aux32 = *(const uint32_t *)(r + 8);
        const float d = __half2float(*reinterpret_cast<const __half *>(vx + sb*100 + 96)) * (0.5f + (aux32 >> 28)) * 0.5f;
        const uint8_t signs = s_signs[(aux32 >> 7*il) & 127] >> (4*half);
        const uint8_t * grid = (const uint8_t *)(s_grid + q);
        float4 v;
        v.x = d * grid[0] * (signs & 1 ? -1.f : 1.f);
        v.y = d * grid[1] * (signs & 2 ? -1.f : 1.f);
        v.z = d * grid[2] * (signs & 4 ? -1.f : 1.f);
        v.w = d * grid[3] * (signs & 8 ? -1.f : 1.f);
        yy[sb*(QK_K/4) + g] = v;
    }
}

template<int SPB, int SPT>
static __global__ void dequantize_block_iq3_s_rep_f4(const uint8_t * __restrict__ vx, float4 * __restrict__ yy) {
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
    __syncthreads();
    const int g0 = threadIdx.x % 64;
    const int sg0 = threadIdx.x / 64;
    #pragma unroll
    for (int rr = 0; rr < SPT; ++rr) {
        const int64_t sb = (int64_t) blockIdx.x * (SPB * SPT) + sg0 * SPT + rr;
        const int g = g0;
        const int ib = g >> 3, il = (g & 7) >> 1, half = g & 1;
        const uint8_t * r = vx + sb*112 + 12*ib;
        const uint32_t w = *(const uint32_t *)(r + (il < 2 ? 0 : 4));
        const int sh = (2*il & 3) * 8;
        const uint8_t q0 = (w >> sh) & 0xff, q1 = (w >> (sh + 8)) & 0xff;
        const uint8_t qh = *((const uint8_t *) vx + sb*112 + 96 + ib);
        const uint8_t sg = *(r + 8 + il) >> (4*half);
        const uint8_t sc = *((const uint8_t *) vx + sb*112 + 104 + ib/2);
        const int q = half == 0 ? (q0 | ((qh << (8-2*il)) & 256)) : (q1 | ((qh << (7-2*il)) & 256));
        const float d = __half2float(*reinterpret_cast<const __half *>((const uint8_t *) vx + sb*112 + 108)) * (1 + 2*((sc >> 4*(ib%2)) & 0xf));
        const uint8_t * grid = (const uint8_t *)(s_grid + q);
        float4 v;
        v.x = d * grid[0] * (sg & 1 ? -1.f : 1.f);
        v.y = d * grid[1] * (sg & 2 ? -1.f : 1.f);
        v.z = d * grid[2] * (sg & 4 ? -1.f : 1.f);
        v.w = d * grid[3] * (sg & 8 ? -1.f : 1.f);
        yy[sb*(QK_K/4) + g] = v;
    }
}

template<typename dst_t>
static void dequantize_row_iq3_xxs_rep_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if (prefill_rep_direct_on()) {
        if (prefill_deq_f4_on() && std::is_same_v<dst_t, float>) {
            if (k % (8*QK_K) == 0) { dequantize_block_iq3_xxs_rep_f4<4, 2><<<nb/8, 256, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
            if (k % (4*QK_K) == 0) { dequantize_block_iq3_xxs_rep_f4<2, 2><<<nb/4, 128, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
            if (k % (2*QK_K) == 0) { dequantize_block_iq3_xxs_rep_f4<1, 2><<<nb/2, 64, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
            if (k % QK_K == 0)     { dequantize_block_iq3_xxs_rep_f4<1, 1><<<nb, 64, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
        }
        dequantize_block_iq3_xxs_rep_direct<dst_t><<<nb, 32, 0, stream>>>(vx, y);
        return;
    }
    dequantize_block_iq3_xxs_rep<<<nb, 32, 0, stream>>>(vx, y);
}

// Rep-aware converter dispatch: used by the cuBLAS prefill path for tensors that are in-place repacked.
// One entry point per destination type, because the pointer types differ and the prefill can run any of them.
// In-place IQ3_S repack (opt-in, GGML_CUDA_MMV_SM60_INPLACE_IQ3S): the 112-byte rep record is [8 x {qs 8B,
// signs 4B} = 96][qh 8 at 96][scales as two u16 at 104/106][d at 108][pad 2] per 256 weights, against the
// original 110-byte block [d 2][qs 8x8][qh 8][signs 8x4][scales 4]. Reconstruct the ORIGINAL block in shared
// memory and call the same dequantize_iq3_s, so byte-identity is structural rather than tested for.
template<typename dst_t>
static __global__ void dequantize_block_iq3_s_rep(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    __shared__ uint8_t blk[110];
    if (threadIdx.x < 8) {
        const uint8_t * r = (const uint8_t *) vx + i*112 + 12*threadIdx.x;
        for (int j = 0; j < 8; ++j) { blk[2 + 8*threadIdx.x + j]         = r[j]; }
        for (int j = 0; j < 4; ++j) { blk[2 + 64 + 8 + 4*threadIdx.x + j] = r[8 + j]; }
    } else if (threadIdx.x == 8) {
        const uint8_t * r = (const uint8_t *) vx + i*112;
        for (int j = 0; j < 8; ++j) { blk[2 + 64 + j] = r[96 + j]; }
    } else if (threadIdx.x == 9) {
        const uint8_t * r = (const uint8_t *) vx + i*112;
        blk[106] = r[104]; blk[107] = r[105]; blk[108] = r[106]; blk[109] = r[107];
    } else if (threadIdx.x == 10) {
        const uint8_t * r = (const uint8_t *) vx + i*112;
        blk[0] = r[108]; blk[1] = r[109];
    }
    __syncthreads();
    dequantize_iq3_s(blk, 0, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_s_rep_direct(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t il = tid/8;
    const int64_t ib = tid%8;
    dst_t * y = yy + i*QK_K + 32*ib + 8*il;
    const uint8_t * r = (const uint8_t *) vx + i*112 + 12*ib;
    const uint32_t w = il < 2 ? *(const uint32_t *)(r) : *(const uint32_t *)(r + 4);
    const int sh = (2*il & 3) * 8;
    const uint8_t q0 = (w >> sh) & 0xff;
    const uint8_t q1 = (w >> (sh + 8)) & 0xff;
    const uint8_t qh  = *((const uint8_t *) vx + i*112 + 96 + ib);
    const uint8_t sg  = *(r + 8 + il);
    const uint8_t sc  = *((const uint8_t *) vx + i*112 + 104 + ib/2);
    const uint8_t  * grid1 = (const uint8_t *)(iq3s_grid + (q0 | ((qh << (8-2*il)) & 256)));
    const uint8_t  * grid2 = (const uint8_t *)(iq3s_grid + (q1 | ((qh << (7-2*il)) & 256)));
    const float d = __half2float(*reinterpret_cast<const __half *>((const uint8_t *) vx + i*112 + 108)) * (1 + 2*((sc >> 4*(ib%2)) & 0xf));
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (sg & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (sg & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static void dequantize_row_iq3_s_rep_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    if (prefill_rep_direct_on()) {
        if (prefill_deq_f4_on() && std::is_same_v<dst_t, float>) {
            if (k % (8*QK_K) == 0) { dequantize_block_iq3_s_rep_f4<4, 2><<<nb/8, 256, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
            if (k % (4*QK_K) == 0) { dequantize_block_iq3_s_rep_f4<2, 2><<<nb/4, 128, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
            if (k % (2*QK_K) == 0) { dequantize_block_iq3_s_rep_f4<1, 2><<<nb/2, 64, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
            if (k % QK_K == 0)     { dequantize_block_iq3_s_rep_f4<1, 1><<<nb, 64, 0, stream>>>((const uint8_t *) vx, (float4 *) y); return; }
        }
        dequantize_block_iq3_s_rep_direct<dst_t><<<nb, 32, 0, stream>>>(vx, y);
        return;
    }
    dequantize_block_iq3_s_rep<<<nb, 32, 0, stream>>>(vx, y);
}

to_fp16_cuda_t ggml_get_to_fp16_cuda_rep(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: return dequantize_row_iq3_xxs_rep_cuda<half>;
        case GGML_TYPE_IQ3_S:   return dequantize_row_iq3_s_rep_cuda<half>;
        default:                return nullptr;
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda_rep(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: return dequantize_row_iq3_xxs_rep_cuda<float>;
        case GGML_TYPE_IQ3_S:   return dequantize_row_iq3_s_rep_cuda<float>;
        default:                return nullptr;
    }
}

to_bf16_cuda_t ggml_get_to_bf16_cuda_rep(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS: return dequantize_row_iq3_xxs_rep_cuda<nv_bfloat16>;
        case GGML_TYPE_IQ3_S:   return dequantize_row_iq3_s_rep_cuda<nv_bfloat16>;
        default:                return nullptr;
    }
}

template<typename dst_t>
static void dequantize_row_iq3_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq1_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_nl_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_nl<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq1_m_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_m<<<nb, 32, 0, stream>>>(vx, y);
}

// V3-04b: the float4-store form for IQ4_XS (deq_f4.cu: bitwise, 469 GB/s vs 147 scalar),
// V3-04c: SPT=2 super-blocks per thread (479 GB/s).
template<int SPB, int SPT>
static __global__ void dequantize_block_iq4_xs_f4(const uint8_t * __restrict__ vx, float4 * __restrict__ yy) {
    __shared__ int8_t s_kv[16];
    for (int i = threadIdx.x; i < 16; i += blockDim.x) s_kv[i] = kvalues_iq4nl[i];
    __syncthreads();
    const int g0 = threadIdx.x % 64;
    const int sg0 = threadIdx.x / 64;
    #pragma unroll
    for (int rr = 0; rr < SPT; ++rr) {
        const int64_t sb = (int64_t) blockIdx.x * (SPB * SPT) + sg0 * SPT + rr;
        const int g = g0;
        const int ib = g >> 3, il4 = g & 7;
        const bool low = il4 < 4;
        const block_iq4_xs * x = (const block_iq4_xs *) vx;
        const uint8_t * q4 = x[sb].qs + 16*ib + 4*(il4 & 3);
        const float d = (float) x[sb].d * ((((x[sb].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x[sb].scales_h >> 2*ib) & 3) << 4)) - 32);
        float4 v;
        if (low) {
            v.x = d * s_kv[q4[0] & 0xf];
            v.y = d * s_kv[q4[1] & 0xf];
            v.z = d * s_kv[q4[2] & 0xf];
            v.w = d * s_kv[q4[3] & 0xf];
        } else {
            v.x = d * s_kv[q4[0] >> 4];
            v.y = d * s_kv[q4[1] >> 4];
            v.z = d * s_kv[q4[2] >> 4];
            v.w = d * s_kv[q4[3] >> 4];
        }
        yy[sb*(QK_K/4) + g] = v;
    }
}

template<typename dst_t>
static void dequantize_row_iq4_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    if (prefill_deq_f4_on() && std::is_same_v<dst_t, float> && k % (8*QK_K) == 0) {
        dequantize_block_iq4_xs_f4<4, 2><<<nb/8, 256, 0, stream>>>((const uint8_t *) vx, (float4 *) y);
        return;
    }
    if (prefill_deq_f4_on() && std::is_same_v<dst_t, float> && k % (4*QK_K) == 0) {
        dequantize_block_iq4_xs_f4<2, 2><<<nb/4, 128, 0, stream>>>((const uint8_t *) vx, (float4 *) y);
        return;
    }
    if (prefill_deq_f4_on() && std::is_same_v<dst_t, float> && k % (2*QK_K) == 0) {
        dequantize_block_iq4_xs_f4<1, 2><<<nb/2, 64, 0, stream>>>((const uint8_t *) vx, (float4 *) y);
        return;
    }
    if (prefill_deq_f4_on() && std::is_same_v<dst_t, float> && k % QK_K == 0) {
        dequantize_block_iq4_xs_f4<1, 1><<<nb, 64, 0, stream>>>((const uint8_t *) vx, (float4 *) y);
        return;
    }
    dequantize_block_iq4_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_mxfp4_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_mxfp4<<<nb, 32, 0, stream>>>(vx, y);
}

template <typename dst_t>
static __global__ void dequantize_block_nvfp4(
        const void * __restrict__ vx,
        dst_t * __restrict__ yy,
        const int64_t ne) {
    const int64_t i = blockIdx.x;
    const int     tid = threadIdx.x;

    const int64_t base = i * QK_NVFP4;
    if (base >= ne) {
        return;
    }

    const block_nvfp4 * x = (const block_nvfp4 *) vx;
    const block_nvfp4 & xb = x[i];

    const int sub = tid / (QK_NVFP4_SUB / 2);
    const int j = tid % (QK_NVFP4_SUB / 2);

    const float d = ggml_cuda_ue4m3_to_fp32(xb.d[sub]);
    const uint8_t q = xb.qs[sub * (QK_NVFP4_SUB / 2) + j];

    const int64_t y0 = base + sub * QK_NVFP4_SUB + j;
    const int64_t y1 = y0 + QK_NVFP4_SUB / 2;

    yy[y0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q & 0x0F]);
    yy[y1] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q >> 4]);
}

template <typename dst_t>
static void dequantize_row_nvfp4_cuda(
        const void * vx,
        dst_t * y,
        const int64_t k,
        cudaStream_t stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    dequantize_block_nvfp4<<<nb, 32, 0, stream>>>(vx, y, k);
}
template <typename src_t, typename dst_t>
static __global__ void convert_unary(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i00 >= ne00) {
        return;
    }

    const src_t * x = (const src_t *) vx;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ix = i03*s03 + i02*s02 + i01*s01 + i00;
            const int64_t iy = (i0203*ne01 + i01)*ne00 + i00;
            y[iy] = ggml_cuda_cast<dst_t>(x[ix]);
        }
    }
}

template <typename src_t, typename dst_t>
static void convert_unary_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE, (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    convert_unary<src_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <typename src_t, typename dst_t>
static void convert_unary_cont_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    convert_unary_cuda<src_t>(vx, y, k, 1, 1, 1, k, k, k, stream);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cont_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
#if !defined(GGML_USE_HIP)
            return dequantize_row_ptq1_0_cuda;
#else
            return dequantize_block_cont_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
#endif
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_Q5_CR:
            return dequantize_row_q5_cr_cuda;
        case GGML_TYPE_Q6_CR:
            return dequantize_row_q6_cr_cuda;
        case GGML_TYPE_Q8_CR:
            return dequantize_row_q8_cr_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        default:
            return nullptr;
    }
}

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cont_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
#if !defined(GGML_USE_HIP)
            return dequantize_row_ptq1_0_cuda;
#else
            return dequantize_block_cont_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
#endif
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            if (fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                return dequantize_block_q8_0_f16_cuda;
            }
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_Q5_CR:
            return dequantize_row_q5_cr_cuda;
        case GGML_TYPE_Q6_CR:
            return dequantize_row_q6_cr_cuda;
        case GGML_TYPE_Q8_CR:
            return dequantize_row_q8_cr_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_TURBO3_0:
            return dequantize_block_cont_cuda<QK_TURBO3, QR_TURBO3, dequantize_turbo3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cont_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_block_cont_cuda<QK_TURBO4, QR_TURBO4, dequantize_turbo4_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_tq4_1s_warp_cuda<half>;  // fast warp-cooperative WHT
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cont_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

// PN to fp32, vectorized: one 16-byte store is four consecutive weights, and each thread writes one such slot. A block
// of 80 (pn3t) or 64 (pn4t) weights is 20 or 16 consecutive slots, so a warp's stores are contiguous in memory (the
// earlier layout wrote slot pairs p and p + slots/2 from one thread, a warp's stores then covered gaps). Every weight is
// the same d * (code - zero) as dequantize_pn3t / dequantize_pn4t, so the output is bit-identical to the generic path.
// The block starts 2-byte aligned (34 bytes), so each word is two 16-bit loads.
static __device__ __forceinline__ uint32_t pn_ld_word2(const uint8_t * qs, int w) {
    const uint16_t * p = (const uint16_t *) (qs + 4*w);
    return (uint32_t) p[0] | ((uint32_t) p[1] << 16);
}

static __device__ __forceinline__ float4 pn3t_dequant4(const block_pn3t * x, const int s) {
    const float d = __half2float(x->d);
    // weights 4s..4s+3 are code pairs j = 2s, 2s+1: word j/5, 3-bit fields, the odd weight of a pair in the high half
    const int j0 = 2*s;
    const int j1 = 2*s + 1;
    const uint32_t w0 = pn_ld_word2(x->qs, j0 / 5);
    const uint32_t w1 = pn_ld_word2(x->qs, j1 / 5);
    const int b0 = 3 * (j0 % 5);
    const int b1 = 3 * (j1 % 5);
    return make_float4(
        d * ((float)((w0 >>        b0) & 0x7) - 4.0f),
        d * ((float)((w0 >> (16 + b0)) & 0x7) - 4.0f),
        d * ((float)((w1 >>        b1) & 0x7) - 4.0f),
        d * ((float)((w1 >> (16 + b1)) & 0x7) - 4.0f));
}

static __device__ __forceinline__ float4 pn4t_dequant4(const block_pn4t * x, const int s) {
    const float d = __half2float(x->d);
    // weights 4s..4s+3 are code pairs j = 2s, 2s+1: word j/4, 4-bit fields, the odd weight of a pair in the high half
    const int j0 = 2*s;
    const int j1 = 2*s + 1;
    const uint32_t w0 = pn_ld_word2(x->qs, j0 / 4);
    const uint32_t w1 = pn_ld_word2(x->qs, j1 / 4);
    const int b0 = 4 * (j0 % 4);
    const int b1 = 4 * (j1 % 4);
    return make_float4(
        d * ((float)((w0 >>        b0) & 0xF) - 8.0f),
        d * ((float)((w0 >> (16 + b0)) & 0xF) - 8.0f),
        d * ((float)((w1 >>        b1) & 0xF) - 8.0f),
        d * ((float)((w1 >> (16 + b1)) & 0xF) - 8.0f));
}

template <int qk>
static __global__ void dequantize_pn_f32_vec4(const void * __restrict__ vx, float4 * __restrict__ y, const uint32_t nslot) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nslot) {
        return;
    }
    constexpr uint32_t slots = qk / 4;    // 16-byte stores per block
    const uint32_t ib = g / slots;
    const uint32_t s  = g % slots;
    if constexpr (qk == QK_PN3T) {
        y[g] = pn3t_dequant4((const block_pn3t *) vx + ib, s);
    } else {
        static_assert(qk == QK_PN4T, "unexpected PN block size");
        y[g] = pn4t_dequant4((const block_pn4t *) vx + ib, s);
    }
}

template <int qk>
static void dequantize_pn_f32_vec4_cuda(const void * vx, float * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % qk == 0);
    GGML_ASSERT(k/4 <= UINT32_MAX);
    GGML_ASSERT(((uintptr_t) y & 15) == 0);
    const uint32_t nslot   = (uint32_t) (k/4);
    const uint32_t nblocks = (nslot + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
    dequantize_pn_f32_vec4<qk><<<nblocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, (float4 *) y, nslot);
}

// PN to fp16 for the depth-gated h2 GEMM (ggml_cuda_pn_h2_sm60_f16): the same slots as the fp32 kernel above, each
// weight rounded once with round-to-nearest, which is the rounding that GEMM applied when it staged fp32 weights.
// The GEMM therefore reads the same half values from half the bytes, and the side stream writes half as many.
static __device__ __forceinline__ uint2 pn_pack_f16x4(const float4 v) {
    const __half2 lo = __floats2half2_rn(v.x, v.y);
    const __half2 hi = __floats2half2_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<const uint32_t *>(&lo), *reinterpret_cast<const uint32_t *>(&hi));
}

// One thread writes 8 consecutive halves (slots 2p and 2p+1 of its block) as one 16-byte store: a warp's stores cover
// 512 contiguous bytes instead of two 256-byte runs. The values and the positions are those of the two-store layout.
template <int qk>
static __global__ void dequantize_pn_f16_vec8(const void * __restrict__ vx, uint4 * __restrict__ y, const uint32_t n8) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n8) {
        return;
    }
    constexpr uint32_t hslots = qk / 8;    // 16-byte stores per block
    const uint32_t ib = g / hslots;
    const uint32_t p  = g % hslots;
    uint4 * out = y + (size_t) ib * hslots;
    if constexpr (qk == QK_PN3T) {
        const block_pn3t * x = (const block_pn3t *) vx + ib;
        const uint2 lo = pn_pack_f16x4(pn3t_dequant4(x, 2*p));
        const uint2 hi = pn_pack_f16x4(pn3t_dequant4(x, 2*p + 1));
        out[p] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        static_assert(qk == QK_PN4T, "unexpected PN block size");
        const block_pn4t * x = (const block_pn4t *) vx + ib;
        const uint2 lo = pn_pack_f16x4(pn4t_dequant4(x, 2*p));
        const uint2 hi = pn_pack_f16x4(pn4t_dequant4(x, 2*p + 1));
        out[p] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

template <int qk>
static void dequantize_pn_f16_vec8_cuda(const void * vx, half * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % qk == 0);
    GGML_ASSERT(k/8 <= UINT32_MAX);
    GGML_ASSERT(((uintptr_t) y & 15) == 0);
    const uint32_t n8     = (uint32_t) (k/8);
    const uint32_t nblocks = (n8 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
    dequantize_pn_f16_vec8<qk><<<nblocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, (uint4 *) y, n8);
}

// Q2_0 to fp16 for the same h2 GEMM: the values dequantize_q2_0 gives, (c - 1) * d in fp32, rounded once to half (exact: a
// code times an fp16 scale). One thread writes the 8 halves of weights 8p..8p+7 of its block, whose codes are qs bytes 2p and
// 2p + 1 (weight 8p + j is bits 2j, 2j + 1): one 16-byte store, as in dequantize_pn_f16_vec8.
static __global__ void dequantize_q2_0_f16_vec8(const void * __restrict__ vx, uint4 * __restrict__ y, const uint32_t n8) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n8) {
        return;
    }
    constexpr uint32_t hslots = QK2_0 / 8;    // 16-byte stores per block
    const uint32_t ib = g / hslots;
    const uint32_t p  = g % hslots;
    const block_q2_0 * x = (const block_q2_0 *) vx + ib;
    const float    d = __half2float(x->d);
    const uint32_t w = x->qs[2*p] | ((uint32_t) x->qs[2*p + 1] << 8);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = (float) ((int) ((w >> (2*j)) & 3) - 1) * d;
    }
    const uint2 lo = pn_pack_f16x4(make_float4(v[0], v[1], v[2], v[3]));
    const uint2 hi = pn_pack_f16x4(make_float4(v[4], v[5], v[6], v[7]));
    y[ib * hslots + p] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

static void dequantize_q2_0_f16_vec8_cuda(const void * vx, half * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % QK2_0 == 0);
    GGML_ASSERT(k/8 <= UINT32_MAX);
    GGML_ASSERT(((uintptr_t) y & 15) == 0);
    const uint32_t n8     = (uint32_t) (k/8);
    const uint32_t nblocks = (n8 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
    dequantize_q2_0_f16_vec8<<<nblocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, (uint4 *) y, n8);
}

void ggml_cuda_pn_to_fp16(ggml_type type, const void * x, half * y, int64_t k, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_PN3T:
            dequantize_pn_f16_vec8_cuda<QK_PN3T>(x, y, k, stream);
            break;
        case GGML_TYPE_PN4T:
            dequantize_pn_f16_vec8_cuda<QK_PN4T>(x, y, k, stream);
            break;
        case GGML_TYPE_Q2_0:
            dequantize_q2_0_f16_vec8_cuda(x, y, k, stream);
            break;
        default:
            GGML_ABORT("ggml_cuda_pn_to_fp16: unsupported type %s", ggml_type_name(type));
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_PN3T:
            return dequantize_pn_f32_vec4_cuda<QK_PN3T>;
        case GGML_TYPE_PN4T:
            return dequantize_pn_f32_vec4_cuda<QK_PN4T>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cont_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
#if !defined(GGML_USE_HIP)
            return dequantize_row_ptq1_0_cuda;
#else
            return dequantize_block_cont_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
#endif
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_Q5_CR:
            return dequantize_row_q5_cr_cuda;
        case GGML_TYPE_Q6_CR:
            return dequantize_row_q6_cr_cuda;
        case GGML_TYPE_Q8_CR:
            return dequantize_row_q8_cr_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_TURBO3_0:
            return dequantize_block_cont_cuda<QK_TURBO3, QR_TURBO3, dequantize_turbo3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cont_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_block_cont_cuda<QK_TURBO4, QR_TURBO4, dequantize_turbo4_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_tq4_1s_warp_cuda<float>;  // fast warp-cooperative WHT
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cont_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
            return dequantize_block_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_TURBO3_0:
            return dequantize_block_cuda<QK_TURBO3, QR_TURBO3, dequantize_turbo3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_block_cuda<QK_TURBO4, QR_TURBO4, dequantize_turbo4_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_block_cuda<QK_TQ4_1S, QR_TQ4_1S, dequantize_tq4_1s>;
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float, nv_bfloat16>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
            return dequantize_block_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_PQ2_0:
            return dequantize_block_cuda<QK_PQ2_0, QR_PQ2_0, dequantize_pq2_0>;
        case GGML_TYPE_PTQ1_0:
            return dequantize_block_cuda<QK_PTQ1_0, QR_PTQ1_0, dequantize_ptq1_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_TURBO3_0:
            return dequantize_block_cuda<QK_TURBO3, QR_TURBO3, dequantize_turbo3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_block_cuda<QK_TURBO4, QR_TURBO4, dequantize_turbo4_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_block_cuda<QK_TQ4_1S, QR_TQ4_1S, dequantize_tq4_1s>;
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16, float>;
        default:
            return nullptr;
    }
}
