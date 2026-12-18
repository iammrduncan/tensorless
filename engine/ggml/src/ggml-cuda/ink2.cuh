#include "common.cuh"
#include "ggml-inkling2.h"

struct ink2_args {
    const uint8_t * codes;
    const uint8_t * scales;
    const void    * table;
    const float   * e4m3;
    const float   * x;
    const int32_t * ids;
    const int16_t * map;
    float         * y;
    const int32_t * row_map;
    int M_out;
    int64_t codes_nb_e, scales_nb_e; // byte strides between the experts of a slab
    int M, K, R;
    int N, n_used, n_xs, n_exp;
};

#define INK2_TILE_MIN_N 32 // ink2_mul_mat takes products with more columns than this through the prefill tile path

// the prefill tile path for one format (ink2-tile.cu); false when the shapes fall outside it
bool ink2_tile_launch(ggml_backend_cuda_context & ctx, const ink2_args & a, int fmt, int n_slab, cudaStream_t stream);

void ggml_cuda_op_ink2_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_ink2_rel_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_ink2_rht(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_ink2_rht_mixed_supported(const ggml_tensor * dst);
void ggml_cuda_op_ink2_glue(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ink2_rht_router_launch(const float * x, const float * Bt, const float * si, float scale, float * y,
                            const float * w, const float * xw, float * dst, int ncols, int stride_row, int rows,
                            cudaStream_t stream);
// INK2_GLUE_SCALE_SIGN (ink2-pf.cu): y[r, j] = (x[r, j] * scale if do_scale) * s[j] for rows rows of n values
void ink2_pf_scale_sign_launch(const float * x, const float * s, float * y, int n, int64_t rows, float scale,
                               int do_scale, cudaStream_t stream);
// INK2_GLUE_CTL_PF and INK2_GLUE_SLOTSUM_PF (ink2-pf.cu): control()'s elementwise tail, and the MoE slot sum
void ink2_pf_ctl_launch(const float * cur, const float * msg, const float * gp, const float * fp, float * y, int64_t ne,
                        cudaStream_t stream);
void ink2_pf_slotsum_launch(const float * dn, const float * w, float * y, int n, int n_used, int64_t T,
                            cudaStream_t stream);
// INK2_GLUE_TPERM_SCALE (ink2-pf.cu): y[bi + b*ai, c] = z[ai + a*bi, c] * scale for cnt blocks of a*b values
void ink2_pf_tperm_scale_launch(const float * z, float * y, int a, int b, int64_t cnt, float scale, cudaStream_t stream);
// INK2_GLUE_TPERM_RSWAP[_SIGN] (ink2-pf.cu): y[bi + b*ai, c] = z[ai + a*(c + cnt*bi)] * scale (* s[bi + b*ai] when s), cnt blocks
void ink2_pf_tperm_rswap_launch(const float * z, const float * s, float * y, int a, int b, int64_t cnt, float scale,
                                cudaStream_t stream);
// INK2_GLUE_DN_ROT_LIVE (ink2-pf.cu): the MoE down input rotation for the slots of non-NVFP4 experts (rows of fmt_skip are left unwritten)
void ink2_pf_dn_rot_live_launch(const float * x, const int32_t * ids, const int16_t * map, int fmt_skip, const float * s,
                                const float * Bm, const float * Am, float * y, int64_t rows, float scale,
                                cudaStream_t stream);
// INK2_GLUE_NORM2_PF (ink2-pf.cu): y[t, h*n + c] = rms_norm(x_h[t, c]) for h = 0 (a, row stride sa) and 1 (b, sb), T rows
void ink2_pf_norm2_launch(const float * a, int64_t sa, const float * b, int64_t sb, float * y, int n, int64_t T, float eps,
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

// the chunk's 16 code-table values (NVFP4: the e2m1 values; the block scale is applied to the chunk's sum)
// TH (trellis only): the table sits in shared memory as its f16 bits, each value widened on read (exact, so the same
// f32 as the f32 table holds)
// PH (ht only): the table is indexed by the 12-bit state itself (entry s holds entry hash(s)), so the hash is skipped
template <int FMT, bool TH = false, bool PH = false>
static __device__ __forceinline__ void ink2_chunk_decode(const uint4 raw, const float * tab, const float * e2m1, int K,
                                                         int kq, float * w) {
    if constexpr (FMT <= INK2_RTR4) {
        constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                           FMT == INK2_RTR4 ? 4 : 3;
        constexpr int g  = FMT == INK2_HT1 || FMT == INK2_HT2 ? 4 : FMT == INK2_HT3 ? 2 : 1;
        constexpr int l2 = FMT == INK2_HT1 || FMT == INK2_HT2 ? 9 : FMT == INK2_HT3 ? 10 : 12;
        // the windows start at bit (15 - j - g + 1) kb past the chunk's lowest position, which lies at bit 0 or 16 of
        // the first word (16 kb divides it): shift that out so every window offset below is a constant
        uint32_t w0 = raw.x, w1 = raw.y, w2 = raw.z;
        if constexpr (kb % 2 == 1) {
            if (((K - 1 - (kq + 15)) * kb) & 16) {
                w0 = __funnelshift_r(w0, w1, 16);
                w1 = __funnelshift_r(w1, w2, 16);
                w2 = w2 >> 16;
            }
        }
#pragma unroll
        for (int j = 0; j < 16; j += g) {
            const int o = (15 - (j + g - 1)) * kb;
            const uint32_t wl = o < 32 ? w0 : o < 64 ? w1 : w2;
            const uint32_t wh = o < 32 ? w1 : w2;
            const int sh = o & 31;
            uint32_t idx = (sh + 12 <= 32 ? wl >> sh : __funnelshift_r(wl, wh, sh)) & 4095u;
            if constexpr (FMT <= INK2_HT3 && !PH) {
                idx = (uint32_t) (idx * 0x9E3779B1u) >> (32 - l2);
            }
            if constexpr (TH && g == 4) {
                const uint2 h = ((const uint2 *) tab)[idx];
                w[j + 0] = __half2float(__ushort_as_half((unsigned short) (h.x & 0xFFFFu)));
                w[j + 1] = __half2float(__ushort_as_half((unsigned short) (h.x >> 16)));
                w[j + 2] = __half2float(__ushort_as_half((unsigned short) (h.y & 0xFFFFu)));
                w[j + 3] = __half2float(__ushort_as_half((unsigned short) (h.y >> 16)));
            } else if constexpr (TH && g == 2) {
                const uint32_t h = ((const uint32_t *) tab)[idx];
                w[j + 0] = __half2float(__ushort_as_half((unsigned short) (h & 0xFFFFu)));
                w[j + 1] = __half2float(__ushort_as_half((unsigned short) (h >> 16)));
            } else if constexpr (TH) {
                w[j] = __half2float(__ushort_as_half(((const unsigned short *) tab)[idx]));
            } else {
#pragma unroll
                for (int t = 0; t < g; ++t) {
                    w[j + t] = tab[idx * g + t];
                }
            }
        }
    } else if constexpr (FMT == INK2_NVFP4) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            w[j] = e2m1[((j < 8 ? raw.x : raw.y) >> ((j & 7) * 4)) & 0xF];
        }
    } else if constexpr (FMT == INK2_LM8) {
        const uint32_t cw[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            w[j] = tab[(cw[j / 4] >> ((j % 4) * 8)) & 0xFF];
        }
    } else {
        const uint64_t lo = (uint64_t) raw.x | ((uint64_t) raw.y << 32);
        const uint64_t hi = (uint64_t) raw.y | ((uint64_t) raw.z << 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int b = 6 * j;
            w[j] = tab[(b < 32 ? lo >> b : hi >> (b - 32)) & 63u];
        }
    }
}
