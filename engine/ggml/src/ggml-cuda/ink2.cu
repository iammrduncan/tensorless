// Inkling-2 packed matrix products (GGML_OP_INK2_MUL_MAT): each block decodes a few rows of one matrix to float32
// in shared memory, exactly as ggml-inkling2.h (formats.py) defines them, and dots them with every activation
// column routed to that matrix. Correctness first: no tensor cores, no FP16 math.

#include "ink2.cuh"
#include "ggml-inkling2.h"

#include <mutex>
#include <unordered_map>

#define INK2_THREADS 256
#define INK2_RMAX    8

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

template <int FMT>
static __device__ void ink2_decode_row_par(const ink2_args & a, const uint8_t * codes, const uint8_t * scales, float outer,
                                           int r, float * out) {
    const int K = a.K;
    if constexpr (FMT <= INK2_RTR4) {
        const ink2_trellis_params p = ink2_trellis(FMT);
        const int64_t wpr = (int64_t) K * p.k / 32;
        const uint32_t * words = (const uint32_t *) codes + r * wpr;
        const float s = ink2_f16_to_f32(((const uint16_t *) scales)[r]);
        const uint16_t * lut = (const uint16_t *) a.table;
        for (int j = threadIdx.x; j < K / p.g; j += blockDim.x) {
            const uint32_t idx = ink2_trellis_index(words, K, j * p.g + p.g - 1, p);
#pragma unroll
            for (int t = 0; t < p.g; ++t) {
                out[j * p.g + t] = ink2_f16_to_f32(lut[idx * p.g + t]) * s;
            }
        }
    } else if constexpr (FMT == INK2_LM6 || FMT == INK2_LM8) {
        constexpr int k = FMT == INK2_LM6 ? 6 : 8;
        const uint8_t * row = codes + ((int64_t) r * K * k) / 8;
        const float s = ink2_f16_to_f32(((const uint16_t *) scales)[r]);
        const float * levels = (const float *) a.table;
        for (int j = threadIdx.x; j < K; j += blockDim.x) {
            out[j] = levels[ink2_lm_index(row, k, j)] * s;
        }
    } else {
        const float e2m1[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
        const uint8_t * crow = codes + (int64_t) r * (K / 2);
        const uint8_t * srow = scales + (int64_t) r * (K / 16);
        for (int j = threadIdx.x; j < K; j += blockDim.x) {
            const uint8_t c = crow[j >> 1];
            const float v = e2m1[(j & 1) ? (c >> 4) : (c & 0xF)];
            out[j] = (v * a.e4m3[srow[j >> 4]]) * outer;
        }
    }
}

template <int FMT>
static __global__ void ink2_mul_mat_kernel(const ink2_args a) {
    extern __shared__ float smem[];
    float * rows = smem;
    int   * list = (int *) (smem + a.R * a.K);
    __shared__ int s_e, s_cnt;

    const bool experts = a.ids != nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    int cnt = a.N;

    if (experts) {
        const int slab = blockIdx.y;
        if (threadIdx.x == 0) {
            s_e = -1;
            s_cnt = 0;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < a.n_exp; e += blockDim.x) {
            if (a.map[2 * e] == FMT && a.map[2 * e + 1] == slab) {
                s_e = e;
            }
        }
        __syncthreads();
        const int e = s_e;
        if (e < 0) {
            return;
        }
        for (int i = threadIdx.x; i < a.n_used * a.N; i += blockDim.x) {
            if (a.ids[i] == e) {
                list[atomicAdd(&s_cnt, 1)] = i;
            }
        }
        __syncthreads();
        cnt = s_cnt;
        if (cnt == 0) {
            return;
        }
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
        if constexpr (FMT == INK2_NVFP4) {
            outer = ((const float *) a.table)[slab];
        }
    }

    const int r0 = blockIdx.x * a.R;
    const int nr = min(a.R, a.M - r0);
    for (int rr = 0; rr < nr; ++rr) {
        ink2_decode_row_par<FMT>(a, codes, scales, outer, r0 + rr, rows + rr * a.K);
    }
    __syncthreads();

    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int n_warps = blockDim.x / WARP_SIZE;
    for (int j = warp; j < cnt; j += n_warps) {
        int64_t out_col, x_col;
        if (experts) {
            const int i = list[j];
            const int t = i / a.n_used, s = i % a.n_used;
            out_col = i;
            x_col = (int64_t) t * a.n_xs + (a.n_xs > 1 ? s : 0);
        } else {
            out_col = j;
            x_col = j;
        }
        const float * xt = a.x + x_col * a.K;
        float acc[INK2_RMAX];
#pragma unroll
        for (int rr = 0; rr < INK2_RMAX; ++rr) {
            acc[rr] = 0.0f;
        }
        for (int k = lane; k < a.K; k += WARP_SIZE) {
            const float xv = xt[k];
#pragma unroll
            for (int rr = 0; rr < INK2_RMAX; ++rr) {
                if (rr < nr) {
                    acc[rr] += rows[rr * a.K + k] * xv;
                }
            }
        }
#pragma unroll
        for (int rr = 0; rr < INK2_RMAX; ++rr) {
            if (rr < nr) {
                const float v = warp_reduce_sum(acc[rr]);
                if (lane == 0) {
                    const int row = a.row_map ? a.row_map[r0 + rr] : r0 + rr;
                    a.y[out_col * a.M_out + row] = v;
                }
            }
        }
    }
}

// Small-N path (decode): one warp per row. The warp stages the row's code bytes (and NVFP4 block scales) in shared
// memory with coalesced 16-byte loads, prefetching its next row into registers while it computes the current one;
// the code table sits in shared memory as f32. Every column's sum runs in the same order as ink2_mul_mat_kernel's
// (lane k = lane + 32 t ascending, then the warp butterfly) and each weight is the same f32 value, so the two kernels
// agree bitwise. Experts: blockIdx.y is a routed (token, slot) pair; blocks whose expert is in another format leave
// at once.

#define INK2_VEC_NC    8  // most columns of the dense small-N path
#define INK2_VEC_WARPS 8
#define INK2_VEC_V4    6  // most 16-byte code loads per lane and row (lm8, 3072 columns)
#define INK2_VEC_S4    3  // most 4-byte NVFP4 scale loads per lane and row (2304 columns: 36 words)

template <int FMT>
static __device__ __forceinline__ float ink2_vec_weight(const uint8_t * buf, const uint8_t * sbuf, const float * tab,
                                                        float s, float outer, int K, int k) {
    if constexpr (FMT <= INK2_RTR4) {
        constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                           FMT == INK2_RTR4 ? 4 : 3;
        constexpr int g  = FMT == INK2_HT1 || FMT == INK2_HT2 ? 4 : FMT == INK2_HT3 ? 2 : 1;
        constexpr int l2 = FMT == INK2_HT1 || FMT == INK2_HT2 ? 9 : FMT == INK2_HT3 ? 10 : 12;
        const uint32_t * words = (const uint32_t *) buf; // one zero word past the row: bits past the end read as 0
        const int last = (k / g) * g + g - 1;
        const int bp = (K - 1 - last) * kb;
        const int wi = bp >> 5, off = bp & 31;
        const uint64_t lo = words[wi];
        const uint64_t hi = words[wi + 1];
        uint32_t idx = (uint32_t) (((lo | (hi << 32)) >> off) & 4095u);
        if constexpr (FMT <= INK2_HT3) {
            idx = (uint32_t) (idx * 0x9E3779B1u) >> (32 - l2);
        }
        return tab[idx * g + (k % g)] * s;
    } else if constexpr (FMT == INK2_LM8) {
        return tab[buf[k]] * s;
    } else if constexpr (FMT == INK2_LM6) {
        const uint8_t * t = buf + (k >> 2) * 3;
        const uint32_t v = (uint32_t) t[0] | ((uint32_t) t[1] << 8) | ((uint32_t) t[2] << 16);
        return tab[(v >> (6 * (k & 3))) & 63u] * s;
    } else {
        // e2m1: twice the magnitudes 0 1 2 3 4 6 8 12 as nibbles of one word, the sign bit OR-ed in (-0.0 for 8)
        const uint32_t nib = ((uint32_t) buf[k >> 1] >> ((k & 1) * 4)) & 0xF;
        const float mag = (float) ((0xC8643210u >> ((nib & 7) * 4)) & 0xF) * 0.5f;
        const float v = __int_as_float(__float_as_int(mag) | (int) ((nib & 8) << 28));
        return (v * tab[sbuf[k >> 4]]) * outer;
    }
}

template <int FMT, int NC>
static __global__ void __launch_bounds__(INK2_VEC_WARPS * WARP_SIZE)
ink2_mul_mat_vec_kernel(const ink2_args a, const int rpb, const int n_tab, const int x_floats, const int row_bytes,
                        const int sc_bytes) {
    extern __shared__ float smem[];
    float * tab = smem;

    const bool experts = a.ids != nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    int ncols = a.N;
    int64_t x_col0 = 0, out_col0 = 0;

    if (experts) {
        const int i = blockIdx.y;
        const int e = a.ids[i];
        if (a.map[2 * e] != FMT) {
            return;
        }
        const int slab = a.map[2 * e + 1];
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
        if constexpr (FMT == INK2_NVFP4) {
            outer = ((const float *) a.table)[slab];
        }
        const int t = i / a.n_used, s = i % a.n_used;
        ncols = 1;
        out_col0 = i;
        x_col0 = (int64_t) t * a.n_xs + (a.n_xs > 1 ? s : 0);
    }

    // the code table as f32 (the same values ink2_decode_row_par makes per weight)
    for (int j = threadIdx.x; j < n_tab; j += blockDim.x) {
        if constexpr (FMT <= INK2_RTR4) {
            tab[j] = ink2_f16_to_f32(((const uint16_t *) a.table)[j]);
        } else if constexpr (FMT == INK2_NVFP4) {
            tab[j] = a.e4m3[j];
        } else {
            tab[j] = ((const float *) a.table)[j];
        }
    }

    // the block's activation columns
    const int K = a.K;
    float * xs = smem + n_tab;
    {
        const float4 * src = (const float4 *) (a.x + x_col0 * K);
        for (int j = threadIdx.x; j < ncols * K / 4; j += blockDim.x) {
            ((float4 *) xs)[j] = __ldg(src + j);
        }
    }

    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int buf_bytes = (row_bytes + 16 + sc_bytes + 15) / 16 * 16; // 16-byte aligned per warp
    uint8_t * buf  = (uint8_t *) (xs + x_floats) + warp * buf_bytes;
    uint8_t * sbuf = buf + row_bytes + 16;
    if (lane < 4) {
        ((uint32_t *) (buf + row_bytes))[lane] = 0;
    }
    __syncthreads();

    const int nv = row_bytes / 16, ns = sc_bytes / 4;
    const int r_end = min(a.M, (int) (blockIdx.x + 1) * rpb);
    int r = blockIdx.x * rpb + warp;

    uint4 pre[INK2_VEC_V4];
    uint32_t spre[INK2_VEC_S4];
    uint16_t s_pre = 0;
#define INK2_VEC_LOAD(rr)                                                                                 \
    do {                                                                                                  \
        const uint4 * src = (const uint4 *) (codes + (int64_t) (rr) * row_bytes);                          \
        _Pragma("unroll") for (int q = 0; q < INK2_VEC_V4; ++q) {                                         \
            if (lane + 32 * q < nv) pre[q] = __ldg(src + lane + 32 * q);                                  \
        }                                                                                                 \
        if constexpr (FMT == INK2_NVFP4) {                                                                \
            const uint32_t * ssrc = (const uint32_t *) (scales + (int64_t) (rr) * sc_bytes);              \
            _Pragma("unroll") for (int q = 0; q < INK2_VEC_S4; ++q) {                                     \
                if (lane + 32 * q < ns) spre[q] = __ldg(ssrc + lane + 32 * q);                            \
            }                                                                                             \
        } else {                                                                                          \
            s_pre = __ldg((const unsigned short *) scales + (rr));                                        \
        }                                                                                                 \
    } while (0)

    if (r < r_end) {
        INK2_VEC_LOAD(r);
    }
    for (; r < r_end; r += INK2_VEC_WARPS) {
        __syncwarp();
#pragma unroll
        for (int q = 0; q < INK2_VEC_V4; ++q) {
            if (lane + 32 * q < nv) ((uint4 *) buf)[lane + 32 * q] = pre[q];
        }
        if constexpr (FMT == INK2_NVFP4) {
#pragma unroll
            for (int q = 0; q < INK2_VEC_S4; ++q) {
                if (lane + 32 * q < ns) ((uint32_t *) sbuf)[lane + 32 * q] = spre[q];
            }
        }
        const float s = FMT == INK2_NVFP4 ? 1.0f : ink2_f16_to_f32(s_pre);
        __syncwarp();
        if (r + INK2_VEC_WARPS < r_end) {
            INK2_VEC_LOAD(r + INK2_VEC_WARPS);
        }

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            acc[c] = 0.0f;
        }
#pragma unroll 4
        for (int k = lane; k < K; k += WARP_SIZE) {
            const float wv = ink2_vec_weight<FMT>(buf, sbuf, tab, s, outer, K, k);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (NC == 1 || c < ncols) {
                    acc[c] += wv * xs[c * K + k];
                }
            }
        }
        const int row = a.row_map ? a.row_map[r] : r;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (NC == 1 || c < ncols) {
                const float v = warp_reduce_sum(acc[c]);
                if (lane == 0) {
                    a.y[(out_col0 + c) * a.M_out + row] = v;
                }
            }
        }
    }
#undef INK2_VEC_LOAD
}

// false when the matrix does not fit the small-N kernel's staging (alignment, row size); the caller falls back
template <int FMT>
static bool ink2_launch_vec(const ink2_args & a, int n_pairs, cudaStream_t stream) {
    int n_tab, row_bytes, sc_bytes = 0;
    if constexpr (FMT <= INK2_RTR4) {
        const ink2_trellis_params p = ink2_trellis(FMT);
        n_tab = (1 << p.log2K) * p.g;
        row_bytes = a.K * p.k / 8;
    } else if constexpr (FMT == INK2_LM6) {
        n_tab = 64;
        row_bytes = a.K * 6 / 8;
    } else if constexpr (FMT == INK2_LM8) {
        n_tab = 256;
        row_bytes = a.K;
    } else {
        n_tab = 256;
        row_bytes = a.K / 2;
        sc_bytes = a.K / 16;
    }
    const bool fits = a.K % 32 == 0 && row_bytes % 16 == 0 && row_bytes <= INK2_VEC_V4 * 32 * 16 &&
                      sc_bytes % 4 == 0 && sc_bytes <= INK2_VEC_S4 * 32 * 4 &&
                      (uintptr_t) a.codes % 16 == 0 && (uintptr_t) a.x % 16 == 0 &&
                      (FMT != INK2_NVFP4 || (uintptr_t) a.scales % 4 == 0) &&
                      (!a.ids || (a.codes_nb_e % 16 == 0 && (FMT != INK2_NVFP4 || a.scales_nb_e % 4 == 0)));
    if (!fits) {
        return false;
    }
    // aim at about four blocks per SM of useful work; experts: about half the routed pairs land in one format
    const int n_eff = a.ids ? std::max(1, n_pairs / 2) : 1;
    int rpb = (int) (((int64_t) a.M * n_eff + 223) / 224);
    rpb = std::max(INK2_VEC_WARPS, std::min(64, (rpb + INK2_VEC_WARPS - 1) / INK2_VEC_WARPS * INK2_VEC_WARPS));
    const int x_floats = (a.ids ? 1 : a.N) * a.K;
    const size_t smem = n_tab * sizeof(float) + x_floats * sizeof(float) +
                        (size_t) INK2_VEC_WARPS * ((row_bytes + 16 + sc_bytes + 15) / 16 * 16);
    if (smem > 48 * 1024) {
        return false;
    }
    const dim3 grid((a.M + rpb - 1) / rpb, n_pairs, 1);
    if (x_floats == a.K) {
        ink2_mul_mat_vec_kernel<FMT, 1><<<grid, INK2_VEC_WARPS * WARP_SIZE, smem, stream>>>(
            a, rpb, n_tab, x_floats, row_bytes, sc_bytes);
    } else {
        ink2_mul_mat_vec_kernel<FMT, INK2_VEC_NC><<<grid, INK2_VEC_WARPS * WARP_SIZE, smem, stream>>>(
            a, rpb, n_tab, x_floats, row_bytes, sc_bytes);
    }
    return true;
}

// One-column decode path (dense N == 1, and every routed expert pair): one warp per row, each lane owning whole
// 16-weight chunks (k = 16 c .. 16 c + 15, c = lane, lane + 32, ...) read straight from global memory (trellis: the three
// words holding the chunk's windows; NVFP4: one uint2 of nibbles and the chunk's E4M3 byte; Lloyd-Max: 16 or 12 bytes).
// Each chunk's dot runs in f32 on the code table's value; NVFP4 multiplies the chunk sum by its E4M3 block scale
// (LookAtMyQuant's gemv.py order); the row's f16 scale, or the expert's outer scale, multiplies the warp's sum.

#define INK2_CHUNK_MAXC 6 // most chunks per lane and row (3072 columns)

// the chunk's raw codes: trellis the three words from the lowest bit position (that of column kq + 15), NVFP4 the
// nibbles in x, y and the E4M3 byte in z, lm8 16 bytes, lm6 12 bytes
template <int FMT>
static __device__ __forceinline__ uint4 ink2_chunk_load(const uint8_t * crow, const uint8_t * srow, int K, int row_bytes,
                                                        int kq) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (FMT <= INK2_RTR4) {
        constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                           FMT == INK2_RTR4 ? 4 : 3;
        const uint32_t * words = (const uint32_t *) crow;
        const int wpr = row_bytes / 4;
        const int w0i = ((K - 1 - (kq + 15)) * kb) >> 5;
        v.x = __ldg(words + w0i);
        v.y = w0i + 1 < wpr ? __ldg(words + w0i + 1) : 0u; // bits past the end read as zero
        v.z = w0i + 2 < wpr ? __ldg(words + w0i + 2) : 0u;
    } else if constexpr (FMT == INK2_NVFP4) {
        const uint2 c = __ldg((const uint2 *) (crow + kq / 2));
        v.x = c.x;
        v.y = c.y;
        v.z = __ldg(srow + kq / 16);
    } else if constexpr (FMT == INK2_LM8) {
        v = __ldg((const uint4 *) (crow + kq));
    } else {
        const uint32_t * cp = (const uint32_t *) (crow + kq * 6 / 8);
        v.x = __ldg(cp);
        v.y = __ldg(cp + 1);
        v.z = __ldg(cp + 2);
    }
    return v;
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

// x sits in shared memory chunk by chunk, xst floats apart (20: lane c's float4 reads at 20 c land on distinct banks
// within each quarter warp; 16, the dense layout, puts them 64 B apart, a 4-way conflict)
template <int FMT, int NR, bool TH, bool PH = false>
static __global__ void __launch_bounds__(INK2_VEC_WARPS * WARP_SIZE)
ink2_mul_mat_chunk_kernel(const ink2_args a, const int rpb, const int n_tab, const int row_bytes, const int xst) {
    extern __shared__ float smem[];
    __shared__ float e2m1[16];
    float * tab = smem;
    float * xs  = smem + (TH ? n_tab / 2 : n_tab); // TH: n_tab f16 values, n_tab % 8 == 0

    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    int64_t x_col = 0, out_col = 0;
    if (a.ids) {
        const int i = blockIdx.y;
        const int e = a.ids[i];
        if (a.map[2 * e] != FMT) {
            return;
        }
        const int slab = a.map[2 * e + 1];
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
        if constexpr (FMT == INK2_NVFP4) {
            outer = ((const float *) a.table)[slab];
        }
        const int t = i / a.n_used, s = i % a.n_used;
        out_col = i;
        x_col = (int64_t) t * a.n_xs + (a.n_xs > 1 ? s : 0);
    }
    const int K = a.K;
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int r_end = min(a.M, (int) (blockIdx.x + 1) * rpb);
    const int n_chunks = K / 16;
    // the f16 row scales of ht*, rtr* and lm6 (not nvfp4, not lm8): lane i < NR holds row i's scale of the warp's current
    // pass, loaded at the top of each pass, the first before the table and x staging so its DRAM round trip overlaps
    // them; the epilogue reads them by shuffle (the same values, loaded earlier)
    constexpr bool ES = FMT != INK2_NVFP4 && FMT != INK2_LM8;
    const int r0 = blockIdx.x * rpb + warp;
    auto load_sc = [&](int r) {
        const int ri = r + lane * INK2_VEC_WARPS < r_end ? r + lane * INK2_VEC_WARPS : r;
        return ink2_f16_to_f32(__ldg((const unsigned short *) scales + ri));
    };
    float sc_pre = 1.0f;
    if constexpr (ES) {
        if (lane < NR && r0 < r_end) {
            sc_pre = load_sc(r0);
        }
    }
    if constexpr (TH) {
        for (int j = threadIdx.x; j < n_tab / 8; j += blockDim.x) {
            ((uint4 *) tab)[j] = __ldg((const uint4 *) a.table + j);
        }
    } else {
        for (int j = threadIdx.x; j < n_tab; j += blockDim.x) {
            if constexpr (FMT <= INK2_RTR4) {
                tab[j] = ink2_f16_to_f32(((const uint16_t *) a.table)[j]);
            } else if constexpr (FMT == INK2_NVFP4) {
                tab[j] = a.e4m3[j];
            } else {
                tab[j] = ((const float *) a.table)[j];
            }
        }
    }
    if (FMT == INK2_NVFP4 && threadIdx.x < 16) {
        const int nib = threadIdx.x;
        const float mag = (float) ((0xC8643210u >> ((nib & 7) * 4)) & 0xF) * 0.5f;
        e2m1[nib] = __int_as_float(__float_as_int(mag) | (int) ((nib & 8) << 28));
    }
    {
        const float4 * src = (const float4 *) (a.x + x_col * K);
        for (int j = threadIdx.x; j < K / 4; j += blockDim.x) {
            *(float4 *) (xs + (j >> 2) * xst + (j & 3) * 4) = __ldg(src + j);
        }
    }
    __syncthreads();

    // NR rows per pass (r + i INK2_VEC_WARPS) share each activation load; each row's sums run in the same order
    // whatever the pass width
    for (int r = r0; r < r_end; r += NR * INK2_VEC_WARPS) {
        if constexpr (ES) {
            if (r != r0 && lane < NR) {
                sc_pre = load_sc(r);
            }
        }
        int rr[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            rr[i] = r + i * INK2_VEC_WARPS < r_end ? r + i * INK2_VEC_WARPS : r;
        }
        float acc[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            acc[i] = 0.0f;
        }
        // ht3 and lm6: the next chunk's codes are loaded before this chunk is decoded (more bytes in flight); the sums
        // keep their order. Slower for nvfp4 and rtr, no faster for lm8 (nvprof, dev P100): they load each chunk in turn
        constexpr bool PF = FMT == INK2_HT3 || FMT == INK2_LM6;
        uint4 nxt[NR];
        if (PF && lane < n_chunks) {
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                nxt[i] = ink2_chunk_load<FMT>(codes + (int64_t) rr[i] * row_bytes, nullptr, K, row_bytes, lane * 16);
            }
        }
        for (int c = lane; c < n_chunks; c += WARP_SIZE) {
            const int kq = c * 16;
            uint4 raw[NR];
            if constexpr (PF) {
#pragma unroll
                for (int i = 0; i < NR; ++i) {
                    raw[i] = nxt[i];
                }
                if (c + WARP_SIZE < n_chunks) {
#pragma unroll
                    for (int i = 0; i < NR; ++i) {
                        nxt[i] = ink2_chunk_load<FMT>(codes + (int64_t) rr[i] * row_bytes, nullptr, K, row_bytes,
                                                      kq + WARP_SIZE * 16);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < NR; ++i) {
                    raw[i] = ink2_chunk_load<FMT>(codes + (int64_t) rr[i] * row_bytes,
                                                  FMT == INK2_NVFP4 ? scales + (int64_t) rr[i] * (K / 16) : nullptr,
                                                  K, row_bytes, kq);
                }
            }
            float w[NR][16];
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                ink2_chunk_decode<FMT, TH, PH>(raw[i], tab, e2m1, K, kq, w[i]);
            }
            const float4 * x4 = (const float4 *) (xs + c * xst);
            float sm[NR];
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                sm[i] = 0.0f;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = x4[q];
#pragma unroll
                for (int i = 0; i < NR; ++i) {
                    sm[i] += w[i][4 * q + 0] * xv.x;
                    sm[i] += w[i][4 * q + 1] * xv.y;
                    sm[i] += w[i][4 * q + 2] * xv.z;
                    sm[i] += w[i][4 * q + 3] * xv.w;
                }
            }
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                if constexpr (FMT == INK2_NVFP4) {
                    sm[i] *= tab[raw[i].z];
                }
                acc[i] += sm[i];
            }
        }
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            acc[i] = warp_reduce_sum(acc[i]);
        }
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            float sc = outer;
            if constexpr (ES) {
                sc = __shfl_sync(0xffffffffu, sc_pre, i);
            }
            if (lane == 0 && (i == 0 || rr[i] != r)) {
                if constexpr (FMT != INK2_NVFP4 && !ES) {
                    sc = ink2_f16_to_f32(__ldg((const unsigned short *) scales + rr[i]));
                }
                a.y[out_col * a.M_out + (a.row_map ? a.row_map[rr[i]] : rr[i])] = acc[i] * sc;
            }
        }
    }
}

// ht3's table re-indexed by the 12-bit state: entry s holds the g = 2 f16 values of entry hash(s), the same bits
static __global__ void ink2_prehash_ht3_kernel(const uint32_t * src, uint32_t * dst) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < 4096u) {
        dst[s] = src[(uint32_t) (s * 0x9E3779B1u) >> (32 - 10)];
    }
}

// one copy per (device, source table), built on the stream of its first use and kept for the life of the process
// (the trellis tables are the pack's global luts: one ht3 table per model); nullptr if it cannot be made
static const void * ink2_prehash_ht3(const void * table, cudaStream_t stream) {
    static std::mutex mtx;
    static std::unordered_map<uint64_t, std::unordered_map<const void *, void *>> cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mtx);
    auto & m = cache[(uint64_t) dev];
    auto it = m.find(table);
    if (it != m.end()) {
        return it->second;
    }
    void * dst = nullptr;
    if (cudaMalloc(&dst, 4096 * sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        dst = nullptr;
    } else {
        ink2_prehash_ht3_kernel<<<16, 256, 0, stream>>>((const uint32_t *) table, (uint32_t *) dst);
        // once: let any later stream that finds it in the cache read it complete
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFree(dst);
            dst = nullptr;
        }
    }
    m[table] = dst;
    return dst;
}

template <int FMT>
static bool ink2_launch_chunk(const ink2_args & a, int n_pairs, cudaStream_t stream) {
    int n_tab, row_bytes;
    if constexpr (FMT <= INK2_RTR4) {
        const ink2_trellis_params p = ink2_trellis(FMT);
        n_tab = (1 << p.log2K) * p.g;
        row_bytes = a.K * p.k / 8;
    } else if constexpr (FMT == INK2_LM6) {
        n_tab = 64;
        row_bytes = a.K * 6 / 8;
    } else if constexpr (FMT == INK2_LM8) {
        n_tab = 256;
        row_bytes = a.K;
    } else {
        n_tab = 256;
        row_bytes = a.K / 2;
    }
    const int64_t nb_e = a.ids ? a.codes_nb_e : 0;
    if (a.K % 16 != 0 || a.K > INK2_CHUNK_MAXC * WARP_SIZE * 16 || (uintptr_t) a.x % 16 != 0 || row_bytes % 4 != 0 ||
        (uintptr_t) a.codes % 16 != 0 || nb_e % 16 != 0 || (FMT == INK2_LM8 && row_bytes % 16 != 0) ||
        (FMT == INK2_NVFP4 && row_bytes % 8 != 0)) {
        return false;
    }
    // trellis tables as f16 in shared memory: half the bytes, so more blocks fit an SM (rtr: 16 KiB -> 8 KiB)
    static const int tab16 = getenv("GGML_INK2_TAB16") ? atoi(getenv("GGML_INK2_TAB16")) : 3;
    const bool th = FMT <= INK2_RTR4 && ((uintptr_t) a.table % 16 == 0) && n_tab % 8 == 0 &&
                    (tab16 & (ink2_trellis(FMT).hashed ? 2 : 1));
    // x padded to 20 floats per 16-weight chunk (conflict-free float4 reads)
    static const bool xpad = !getenv("GGML_INK2_XPAD") || atoi(getenv("GGML_INK2_XPAD")) != 0;
    const int xst = xpad ? 20 : 16;
    // ht3 experts: the state-indexed copy of the table (4096 x 2 f16 in shared memory), no hash per lookup
    static const bool prehash = !getenv("GGML_INK2_PREHASH") || atoi(getenv("GGML_INK2_PREHASH")) != 0;
    ink2_args ap = a;
    bool ph = false;
    if constexpr (FMT == INK2_HT3) {
        if (th && prehash && a.ids && n_tab == 1024 * 2 && ink2_trellis(FMT).log2K == 10) {
            const void * t = ink2_prehash_ht3(a.table, stream);
            if (t) {
                ap.table = t;
                n_tab    = 4096 * 2;
                ph       = true;
            }
        }
    }
    const size_t smem = (size_t) ((th ? n_tab / 2 : n_tab) + a.K / 16 * xst) * sizeof(float);
    if (smem > 48 * 1024) {
        return false;
    }
    const int n_eff = a.ids ? std::max(1, n_pairs / 2) : 1;
    static const int rows_div = getenv("GGML_INK2_CHUNK_DIV") ? atoi(getenv("GGML_INK2_CHUNK_DIV")) : 448;
    int rpb = (int) (((int64_t) a.M * n_eff + rows_div - 1) / rows_div);
    // experts: four rows per warp pass; dense matrices (one launch, few rows): two, for more blocks
    static const int nr_dense = getenv("GGML_INK2_CHUNK_NR_DENSE") ? atoi(getenv("GGML_INK2_CHUNK_NR_DENSE")) : 2;
    // nvfp4 experts: two (its 9-byte chunk loads gain from more blocks more than from the shared activation reads;
    // nvprof on the dev P100: 51.7 -> 49.7 us a call, the same 32 rows a block)
    // the output head's buckets (dense, tens of thousands of rows): four, enough blocks either way (rtr2 bucket
    // 350 -> 328 us a token)
    const int nr = a.ids ? (FMT == INK2_NVFP4 ? 2 : 4) : a.M >= 32768 ? 4 : nr_dense;
    const int pass = nr * INK2_VEC_WARPS;
    rpb = std::max(pass, std::min(std::max(64, pass), (rpb + pass - 1) / pass * pass));
    const dim3 grid((a.M + rpb - 1) / rpb, n_pairs, 1);
    const int nt = INK2_VEC_WARPS * WARP_SIZE;
    if (ph) {
        if constexpr (FMT == INK2_HT3) {
            switch (nr) {
                case 1:  ink2_mul_mat_chunk_kernel<FMT, 1, true, true><<<grid, nt, smem, stream>>>(ap, rpb, n_tab, row_bytes, xst); break;
                case 2:  ink2_mul_mat_chunk_kernel<FMT, 2, true, true><<<grid, nt, smem, stream>>>(ap, rpb, n_tab, row_bytes, xst); break;
                default: ink2_mul_mat_chunk_kernel<FMT, 4, true, true><<<grid, nt, smem, stream>>>(ap, rpb, n_tab, row_bytes, xst); break;
            }
        }
        return true;
    }
    if (th) {
        if constexpr (FMT <= INK2_RTR4) {
            switch (nr) {
                case 1:  ink2_mul_mat_chunk_kernel<FMT, 1, true><<<grid, nt, smem, stream>>>(a, rpb, n_tab, row_bytes, xst); break;
                case 2:  ink2_mul_mat_chunk_kernel<FMT, 2, true><<<grid, nt, smem, stream>>>(a, rpb, n_tab, row_bytes, xst); break;
                default: ink2_mul_mat_chunk_kernel<FMT, 4, true><<<grid, nt, smem, stream>>>(a, rpb, n_tab, row_bytes, xst); break;
            }
        }
        return true;
    }
    switch (nr) {
        case 1:  ink2_mul_mat_chunk_kernel<FMT, 1, false><<<grid, nt, smem, stream>>>(a, rpb, n_tab, row_bytes, xst); break;
        case 2:  ink2_mul_mat_chunk_kernel<FMT, 2, false><<<grid, nt, smem, stream>>>(a, rpb, n_tab, row_bytes, xst); break;
        default: ink2_mul_mat_chunk_kernel<FMT, 4, false><<<grid, nt, smem, stream>>>(a, rpb, n_tab, row_bytes, xst); break;
    }
    return true;
}

// Dense one-column products of up to INK2_MULTI matrices that read the same step's inputs (GGML_OP_INK2_MUL_MAT with
// several sets: q, rel and og, or k and v), each with its own activation and output, in one launch. Blocks
// [blk[i], blk[i + 1]) run set i as ink2_mul_mat_chunk_kernel<FMT, 2, TH> runs that matrix alone: the same rows
// per block, the same x stride, the same chunks per lane and the same per-row summation order, so every output is
// bitwise the single launch's. Formats: the dense ones of LookAtMyQuant's pack (rtr4, ht2, ht3 with f16 tables; lm6,
// lm8). Under __launch_bounds__(256, 4) (REG 62, STACK 0; the plain bound gives REG 48): +0.6-0.8% decode on the dev
// P100; GGML_INK2_MULTI_LB=0 runs the plain-bound copy.

#define INK2_MULTI 3

struct ink2_multi_args {
    const uint8_t * codes[INK2_MULTI];
    const uint8_t * scales[INK2_MULTI];
    const void    * table[INK2_MULTI];
    const float   * x[INK2_MULTI];
    float         * y[INK2_MULTI];
    int fmt[INK2_MULTI], M[INK2_MULTI], rpb[INK2_MULTI], n_tab[INK2_MULTI], row_bytes[INK2_MULTI];
    int blk[INK2_MULTI + 1];
    int K, xcs;
};

template <int FMT, bool TH>
static __device__ __forceinline__ void ink2_multi_body(const uint8_t * codes, const uint8_t * scales, const void * table,
                                                       const float * x, float * y, const int M, const int K,
                                                       const int rpb, const int n_tab, const int row_bytes,
                                                       const int xcs, const int bx, float * smem) {
    constexpr int NR = 2;
    float * tab = smem;
    float * xs  = smem + (TH ? n_tab / 2 : n_tab);
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int r_end = min(M, (bx + 1) * rpb);
    const int n_chunks = K / 16;
    if constexpr (TH) {
        for (int j = threadIdx.x; j < n_tab / 8; j += blockDim.x) {
            ((uint4 *) tab)[j] = __ldg((const uint4 *) table + j);
        }
    } else {
        for (int j = threadIdx.x; j < n_tab; j += blockDim.x) {
            tab[j] = ((const float *) table)[j];
        }
    }
    {
        const float4 * src = (const float4 *) x;
        for (int j = threadIdx.x; j < K / 4; j += blockDim.x) {
            *(float4 *) (xs + (j >> 2) * xcs + (j & 3) * 4) = __ldg(src + j);
        }
    }
    __syncthreads();

    for (int r = bx * rpb + warp; r < r_end; r += NR * INK2_VEC_WARPS) {
        int rr[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            rr[i] = r + i * INK2_VEC_WARPS < r_end ? r + i * INK2_VEC_WARPS : r;
        }
        float acc[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            acc[i] = 0.0f;
        }
        for (int c = lane; c < n_chunks; c += WARP_SIZE) {
            const int kq = c * 16;
            uint4 raw[NR];
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                raw[i] = ink2_chunk_load<FMT>(codes + (int64_t) rr[i] * row_bytes, nullptr, K, row_bytes, kq);
            }
            float w[NR][16];
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                ink2_chunk_decode<FMT, TH, false>(raw[i], tab, nullptr, K, kq, w[i]);
            }
            const float4 * x4 = (const float4 *) (xs + c * xcs);
            float sm[NR];
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                sm[i] = 0.0f;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = x4[q];
#pragma unroll
                for (int i = 0; i < NR; ++i) {
                    sm[i] += w[i][4 * q + 0] * xv.x;
                    sm[i] += w[i][4 * q + 1] * xv.y;
                    sm[i] += w[i][4 * q + 2] * xv.z;
                    sm[i] += w[i][4 * q + 3] * xv.w;
                }
            }
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                acc[i] += sm[i];
            }
        }
#pragma unroll
        for (int i = 0; i < NR; ++i) {
            acc[i] = warp_reduce_sum(acc[i]);
        }
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < NR; ++i) {
                if (i == 0 || rr[i] != r) {
                    const float sc = ink2_f16_to_f32(__ldg((const unsigned short *) scales + rr[i]));
                    y[rr[i]] = acc[i] * sc;
                }
            }
        }
    }
}

static __device__ __forceinline__ void ink2_mul_mat_multi_body(const ink2_multi_args & A) {
    extern __shared__ float smem[];
    const int b = blockIdx.x;
    const int set = b >= A.blk[2] ? 2 : b >= A.blk[1] ? 1 : 0;
    // each field picked from its own parameter slot (an indexed read would copy the struct to local memory)
#define INK2_SEL(f) (set == 2 ? A.f[2] : set == 1 ? A.f[1] : A.f[0])
    const uint8_t * codes  = INK2_SEL(codes);
    const uint8_t * scales = INK2_SEL(scales);
    const void    * table  = INK2_SEL(table);
    const float   * x      = INK2_SEL(x);
    float         * y      = INK2_SEL(y);
    const int fmt = INK2_SEL(fmt), M = INK2_SEL(M), rpb = INK2_SEL(rpb), n_tab = INK2_SEL(n_tab);
    const int row_bytes = INK2_SEL(row_bytes);
    const int bx = b - INK2_SEL(blk);
#undef INK2_SEL
    switch (fmt) {
        case INK2_HT2:  ink2_multi_body<INK2_HT2,  true> (codes, scales, table, x, y, M, A.K, rpb, n_tab, row_bytes, A.xcs, bx, smem); break;
        case INK2_HT3:  ink2_multi_body<INK2_HT3,  true> (codes, scales, table, x, y, M, A.K, rpb, n_tab, row_bytes, A.xcs, bx, smem); break;
        case INK2_RTR4: ink2_multi_body<INK2_RTR4, true> (codes, scales, table, x, y, M, A.K, rpb, n_tab, row_bytes, A.xcs, bx, smem); break;
        case INK2_LM6:  ink2_multi_body<INK2_LM6,  false>(codes, scales, table, x, y, M, A.K, rpb, n_tab, row_bytes, A.xcs, bx, smem); break;
        case INK2_LM8:  ink2_multi_body<INK2_LM8,  false>(codes, scales, table, x, y, M, A.K, rpb, n_tab, row_bytes, A.xcs, bx, smem); break;
        default: break;
    }
}

static __global__ void __launch_bounds__(INK2_VEC_WARPS * WARP_SIZE, 4) ink2_mul_mat_multi_kernel(const ink2_multi_args A) {
    ink2_mul_mat_multi_body(A);
}

static __global__ void __launch_bounds__(INK2_VEC_WARPS * WARP_SIZE) ink2_mul_mat_multi_plain_kernel(const ink2_multi_args A) {
    ink2_mul_mat_multi_body(A);
}

// false when a set's format or layout is outside the merged kernel (or the chunk path's switches would not run it as
// ink2_mul_mat_chunk_kernel<FMT, 2, TH>): the caller runs the sets one by one
static bool ink2_launch_multi(ink2_multi_args & A, int n, cudaStream_t stream) {
    static const bool off = getenv("INK2_MULTI_OFF") != nullptr;
    static const bool no_chunk = getenv("GGML_INK2_NO_CHUNK") != nullptr;
    static const int tab16 = getenv("GGML_INK2_TAB16") ? atoi(getenv("GGML_INK2_TAB16")) : 3;
    static const bool xpad = !getenv("GGML_INK2_XPAD") || atoi(getenv("GGML_INK2_XPAD")) != 0;
    static const int rows_div = getenv("GGML_INK2_CHUNK_DIV") ? atoi(getenv("GGML_INK2_CHUNK_DIV")) : 448;
    static const int nr_dense = getenv("GGML_INK2_CHUNK_NR_DENSE") ? atoi(getenv("GGML_INK2_CHUNK_NR_DENSE")) : 2;
    if (off || no_chunk || nr_dense != 2 || n < 1 || n > INK2_MULTI) {
        return false;
    }
    const int K = A.K;
    A.xcs = xpad ? 20 : 16;
    const int x_floats = K / 16 * A.xcs;
    if (K % 16 != 0 || K > INK2_CHUNK_MAXC * WARP_SIZE * 16) {
        return false;
    }
    size_t smem = 0;
    int blocks = 0;
    for (int i = 0; i < n; ++i) {
        const int fmt = A.fmt[i];
        int n_tab, row_bytes;
        bool th = false;
        if (fmt == INK2_HT2 || fmt == INK2_HT3 || fmt == INK2_RTR4) {
            const ink2_trellis_params p = ink2_trellis(fmt);
            n_tab = (1 << p.log2K) * p.g;
            row_bytes = K * p.k / 8;
            th = (uintptr_t) A.table[i] % 16 == 0 && n_tab % 8 == 0 && (tab16 & (p.hashed ? 2 : 1));
            if (!th) {
                return false;
            }
        } else if (fmt == INK2_LM6) {
            n_tab = 64;
            row_bytes = K * 6 / 8;
        } else if (fmt == INK2_LM8) {
            n_tab = 256;
            row_bytes = K;
        } else {
            return false;
        }
        if ((uintptr_t) A.x[i] % 16 != 0 || row_bytes % 4 != 0 || (uintptr_t) A.codes[i] % 16 != 0 ||
            (fmt == INK2_LM8 && row_bytes % 16 != 0)) {
            return false;
        }
        smem = std::max(smem, (size_t) ((th ? n_tab / 2 : n_tab) + x_floats) * sizeof(float));
        // the rows per block of ink2_launch_chunk's dense path
        const int pass = 2 * INK2_VEC_WARPS;
        int rpb = (int) (((int64_t) A.M[i] + rows_div - 1) / rows_div);
        rpb = std::max(pass, std::min(std::max(64, pass), (rpb + pass - 1) / pass * pass));
        A.n_tab[i] = n_tab;
        A.row_bytes[i] = row_bytes;
        A.rpb[i] = rpb;
        A.blk[i] = blocks;
        blocks += (A.M[i] + rpb - 1) / rpb;
    }
    if (smem > 48 * 1024) {
        return false;
    }
    for (int i = n; i <= INK2_MULTI; ++i) {
        A.blk[i] = blocks;
    }
    // GGML_INK2_MULTI_LB=0: under the plain bound
    static const bool multi_lb = !getenv("GGML_INK2_MULTI_LB") || atoi(getenv("GGML_INK2_MULTI_LB")) != 0;
    if (multi_lb) {
        ink2_mul_mat_multi_kernel<<<blocks, INK2_VEC_WARPS * WARP_SIZE, smem, stream>>>(A);
    } else {
        ink2_mul_mat_multi_plain_kernel<<<blocks, INK2_VEC_WARPS * WARP_SIZE, smem, stream>>>(A);
    }
    return true;
}

// Prefill path (N > INK2_TILE_MIN_N columns): a tiled GEMM. Each block owns BM rows x BN routed columns (experts: the
// (token, slot) pairs of one slab, listed once per op by ink2_route_kernel) and walks K in steps of BK: the block
// decodes the BM x BK weight tile into shared memory as the code table's f32 value (NVFP4: e2m1 x E4M3 block scale),
// stages the BK x BN activation tile, and each thread accumulates a 4 x 4 register tile in f32. The row's f16 scale
// (NVFP4: the expert's outer scale) multiplies the sum after the K loop. Not bitwise equal to ink2_mul_mat_kernel
// (which scales each weight before the dot): rounding-level differences only.

#define INK2_TILE_BM      128
#define INK2_TILE_BN      32
#define INK2_TILE_BK      32
#define INK2_TILE_THREADS 256
#define INK2_TILE_MIN_N   32

static __global__ void ink2_route_kernel(const int32_t * ids, const int16_t * map, int fmt, int n_exp, int n_pairs,
                                         int cap, int * list, int * counts) {
    __shared__ int s_e, s_cnt;
    const int slab = blockIdx.x;
    if (threadIdx.x == 0) {
        s_e = -1;
        s_cnt = 0;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) {
        if (map[2 * e] == fmt && map[2 * e + 1] == slab) {
            s_e = e;
        }
    }
    __syncthreads();
    const int e = s_e;
    if (e >= 0) {
        for (int i = threadIdx.x; i < n_pairs; i += blockDim.x) {
            if (ids[i] == e) {
                const int j = atomicAdd(&s_cnt, 1);
                if (j < cap) {
                    list[(int64_t) slab * cap + j] = i;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        counts[slab] = min(s_cnt, cap);
    }
}

template <int FMT>
static __global__ void __launch_bounds__(INK2_TILE_THREADS)
ink2_mul_mat_tile_kernel(const ink2_args a, const int * list, const int * counts, const int cap, const int n_tab,
                         const int row_bytes) {
    extern __shared__ float smem[];
    float * tab = smem;
    float * Ws  = tab + n_tab;                                  // [BK][BM + 4]
    float * Xs  = Ws + INK2_TILE_BK * (INK2_TILE_BM + 4);      // [BK][BN + 4]
    __shared__ int s_x[INK2_TILE_BN], s_o[INK2_TILE_BN];

    const bool experts = a.ids != nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    const int c0 = blockIdx.y * INK2_TILE_BN;
    int cnt = a.N;
    const int * lst = nullptr;
    if (experts) {
        const int slab = blockIdx.z;
        cnt = counts[slab];
        if (c0 >= cnt) {
            return;
        }
        lst = list + (int64_t) slab * cap;
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
        if constexpr (FMT == INK2_NVFP4) {
            outer = ((const float *) a.table)[slab];
        }
    } else if (c0 >= cnt) {
        return;
    }
    const int K = a.K;
    const int tid = threadIdx.x;
    if (tid < INK2_TILE_BN) {
        const int c = c0 + tid;
        if (c < cnt) {
            if (experts) {
                const int i = lst[c];
                const int t = i / a.n_used, s = i % a.n_used;
                s_o[tid] = i;
                s_x[tid] = t * a.n_xs + (a.n_xs > 1 ? s : 0);
            } else {
                s_o[tid] = c;
                s_x[tid] = c;
            }
        } else {
            s_o[tid] = -1;
            s_x[tid] = -1;
        }
    }
    for (int j = tid; j < n_tab; j += blockDim.x) {
        if constexpr (FMT <= INK2_RTR4) {
            tab[j] = ink2_f16_to_f32(((const uint16_t *) a.table)[j]);
        } else if constexpr (FMT == INK2_NVFP4) {
            tab[j] = a.e4m3[j];
        } else {
            tab[j] = ((const float *) a.table)[j];
        }
    }
    __syncthreads();

    const int r0 = blockIdx.x * INK2_TILE_BM;
    // decode role: one row, 16 consecutive k of the BK step
    const int dr = tid % INK2_TILE_BM, dk = (tid / INK2_TILE_BM) * 16;
    const bool row_ok = r0 + dr < a.M;
    const uint8_t * crow = codes + (int64_t) (r0 + dr) * row_bytes;
    // activation role: one column, 4 consecutive k
    const int xc = tid / 8, xk = (tid % 8) * 4;
    const int xcol = s_x[xc];
    const float * xsrc = xcol >= 0 ? a.x + (int64_t) xcol * K : nullptr;
    // compute role: 4 rows x 4 columns
    const int tx = tid % 8, ty = tid / 8;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += INK2_TILE_BK) {
        // weights
        if (row_ok) {
            float * wdst = Ws + dk * (INK2_TILE_BM + 4) + dr;
            const int kq = k0 + dk; // a multiple of 16
            if constexpr (FMT <= INK2_RTR4) {
                constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                                   FMT == INK2_RTR4 ? 4 : 3;
                constexpr int g  = FMT == INK2_HT1 || FMT == INK2_HT2 ? 4 : FMT == INK2_HT3 ? 2 : 1;
                constexpr int l2 = FMT == INK2_HT1 || FMT == INK2_HT2 ? 9 : FMT == INK2_HT3 ? 10 : 12;
                const uint32_t * words = (const uint32_t *) crow;
                const int wpr = row_bytes / 4;
                // the 16 weights' windows lie in 3 words from the lowest bit position (that of column kq + 15)
                const int bp0 = (K - 1 - (kq + 15)) * kb;
                const int w0i = bp0 >> 5;
                const uint32_t w0 = __ldg(words + w0i);
                const uint32_t w1 = w0i + 1 < wpr ? __ldg(words + w0i + 1) : 0u; // bits past the end read as zero
                const uint32_t w2 = w0i + 2 < wpr ? __ldg(words + w0i + 2) : 0u;
                const uint64_t lo = (uint64_t) w0 | ((uint64_t) w1 << 32);
                const uint64_t hi = (uint64_t) w1 | ((uint64_t) w2 << 32);
#pragma unroll
                for (int j = 0; j < 16; j += g) {
                    const int rel = (K - 1 - (kq + j + g - 1)) * kb - w0i * 32;
                    uint32_t idx = (uint32_t) ((rel < 32 ? lo >> rel : hi >> (rel - 32)) & 4095u);
                    if constexpr (FMT <= INK2_HT3) {
                        idx = (uint32_t) (idx * 0x9E3779B1u) >> (32 - l2);
                    }
#pragma unroll
                    for (int t = 0; t < g; ++t) {
                        wdst[(j + t) * (INK2_TILE_BM + 4)] = tab[idx * g + t];
                    }
                }
            } else if constexpr (FMT == INK2_NVFP4) {
                const uint2 c = __ldg((const uint2 *) (crow + kq / 2));
                const float bs = tab[__ldg(scales + (int64_t) (r0 + dr) * (K / 16) + kq / 16)];
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t nib = ((j < 8 ? c.x : c.y) >> ((j & 7) * 4)) & 0xF;
                    const float mag = (float) ((0xC8643210u >> ((nib & 7) * 4)) & 0xF) * 0.5f;
                    const float v = __int_as_float(__float_as_int(mag) | (int) ((nib & 8) << 28));
                    wdst[j * (INK2_TILE_BM + 4)] = v * bs;
                }
            } else if constexpr (FMT == INK2_LM8) {
                const uint4 c = __ldg((const uint4 *) (crow + kq));
                const uint32_t cw[4] = { c.x, c.y, c.z, c.w };
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    wdst[j * (INK2_TILE_BM + 4)] = tab[(cw[j / 4] >> ((j % 4) * 8)) & 0xFF];
                }
            } else {
                const uint32_t * cp = (const uint32_t *) (crow + kq * 6 / 8);
                const uint64_t lo = (uint64_t) __ldg(cp) | ((uint64_t) __ldg(cp + 1) << 32);
                const uint64_t hi = (uint64_t) __ldg(cp + 1) | ((uint64_t) __ldg(cp + 2) << 32);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int b = 6 * j;
                    wdst[j * (INK2_TILE_BM + 4)] = tab[(b < 32 ? lo >> b : hi >> (b - 32)) & 63u];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                Ws[(dk + j) * (INK2_TILE_BM + 4) + dr] = 0.0f;
            }
        }
        // activations
        {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (xsrc) {
                v = __ldg((const float4 *) (xsrc + k0 + xk));
            }
            Xs[(xk + 0) * (INK2_TILE_BN + 4) + xc] = v.x;
            Xs[(xk + 1) * (INK2_TILE_BN + 4) + xc] = v.y;
            Xs[(xk + 2) * (INK2_TILE_BN + 4) + xc] = v.z;
            Xs[(xk + 3) * (INK2_TILE_BN + 4) + xc] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < INK2_TILE_BK; ++kk) {
            const float4 w = *(const float4 *) (Ws + kk * (INK2_TILE_BM + 4) + ty * 4);
            const float4 x = *(const float4 *) (Xs + kk * (INK2_TILE_BN + 4) + tx * 4);
            const float wv[4] = { w.x, w.y, w.z, w.w };
            const float xv[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += wv[i] * xv[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ty * 4 + i;
        if (r >= a.M) {
            continue;
        }
        float sc = outer;
        if constexpr (FMT != INK2_NVFP4) {
            sc = ink2_f16_to_f32(((const uint16_t *) scales)[r]);
        }
        const int row = a.row_map ? a.row_map[r] : r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o = s_o[tx * 4 + j];
            if (o >= 0) {
                a.y[(int64_t) o * a.M_out + row] = acc[i][j] * sc;
            }
        }
    }
}

template <int FMT>
static bool ink2_launch_tile(ggml_backend_cuda_context & ctx, const ink2_args & a, int n_slab, cudaStream_t stream) {
    int n_tab, row_bytes;
    if constexpr (FMT <= INK2_RTR4) {
        const ink2_trellis_params p = ink2_trellis(FMT);
        n_tab = (1 << p.log2K) * p.g;
        row_bytes = a.K * p.k / 8;
    } else if constexpr (FMT == INK2_LM6) {
        n_tab = 64;
        row_bytes = a.K * 6 / 8;
    } else if constexpr (FMT == INK2_LM8) {
        n_tab = 256;
        row_bytes = a.K;
    } else {
        n_tab = 256;
        row_bytes = a.K / 2;
    }
    const int64_t nb_e = a.ids ? a.codes_nb_e : 0;
    if (a.K % INK2_TILE_BK != 0 || (uintptr_t) a.x % 16 != 0 || row_bytes % 4 != 0 || (uintptr_t) a.codes % 16 != 0 ||
        nb_e % 16 != 0 || (FMT == INK2_LM8 && row_bytes % 16 != 0) || (FMT == INK2_NVFP4 && row_bytes % 8 != 0)) {
        return false;
    }
    const size_t smem = (size_t) (n_tab + INK2_TILE_BK * (INK2_TILE_BM + 4) + INK2_TILE_BK * (INK2_TILE_BN + 4)) *
                        sizeof(float);
    if (smem > 48 * 1024) {
        return false;
    }
    ggml_cuda_pool_alloc<int> list(ctx.pool());
    ggml_cuda_pool_alloc<int> counts(ctx.pool());
    int cap = 0;
    if (a.ids) {
        cap = a.N; // an expert is chosen at most once per token
        list.alloc((size_t) n_slab * cap);
        counts.alloc(n_slab);
        ink2_route_kernel<<<n_slab, 256, 0, stream>>>(a.ids, a.map, FMT, a.n_exp, a.n_used * a.N, cap, list.get(),
                                                      counts.get());
    }
    const dim3 grid((a.M + INK2_TILE_BM - 1) / INK2_TILE_BM, (a.N + INK2_TILE_BN - 1) / INK2_TILE_BN,
                    a.ids ? n_slab : 1);
    ink2_mul_mat_tile_kernel<FMT><<<grid, INK2_TILE_THREADS, smem, stream>>>(
        a, a.ids ? list.get() : nullptr, a.ids ? counts.get() : nullptr, cap, n_tab, row_bytes);
    return true;
}

// several sets (inkling2_loop's mul_mat_multi, op param 4 = n): set i is matrix src[3 i .. 3 i + 2] (format param 5 + i,
// param 8 + i rows) on slice param 11 + i of x = src[9] [K, 1, S], written at the sum of the earlier sets' rows
static void ggml_cuda_op_ink2_mul_mat_multi(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n = ggml_get_op_params_i32(dst, 4);
    const int slice0 = ggml_get_op_params_i32(dst, 11);
    const ggml_tensor * x = dst->src[9];
    GGML_ASSERT(n >= 1 && n <= INK2_MULTI && x->ne[1] == 1);
    ink2_multi_args A = {};
    A.K = (int) x->ne[0];
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        A.codes[i]  = (const uint8_t *) dst->src[3 * i + 0]->data;
        A.scales[i] = (const uint8_t *) dst->src[3 * i + 1]->data;
        A.table[i]  = dst->src[3 * i + 2]->data;
        A.x[i]      = (const float *) ((const char *) x->data + (slice0 + i) * x->nb[2]);
        A.y[i]      = (float *) dst->data + off;
        A.fmt[i]    = ggml_get_op_params_i32(dst, 5 + i);
        A.M[i]      = ggml_get_op_params_i32(dst, 8 + i);
        off += A.M[i];
    }
    if (ink2_launch_multi(A, n, ctx.stream())) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // one single-matrix op per set
    for (int i = 0; i < n; ++i) {
        ggml_tensor xi = *x;
        xi.data  = (char *) x->data + (slice0 + i) * x->nb[2];
        xi.ne[2] = 1;
        xi.nb[3] = xi.nb[2];
        ggml_tensor d = *dst;
        memset(d.src, 0, sizeof(d.src));
        d.src[0] = dst->src[3 * i + 0];
        d.src[1] = dst->src[3 * i + 1];
        d.src[2] = dst->src[3 * i + 2];
        d.src[4] = &xi;
        d.data   = A.y[i];
        d.ne[0]  = A.M[i];
        d.ne[1]  = 1;
        d.nb[1]  = d.nb[2] = d.nb[3] = A.M[i] * sizeof(float);
        memset(d.op_params, 0, sizeof(d.op_params));
        const int32_t params[3] = { A.fmt[i], A.M[i], A.K };
        memcpy(d.op_params, params, sizeof(params));
        ggml_cuda_op_ink2_mul_mat(ctx, &d);
    }
}

void ggml_cuda_op_ink2_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 4) > 0) {
        ggml_cuda_op_ink2_mul_mat_multi(ctx, dst);
        return;
    }
    const ggml_tensor * codes  = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * table  = dst->src[2];
    const ggml_tensor * aux    = dst->src[3];
    const ggml_tensor * x      = dst->src[4];
    const ggml_tensor * ids    = dst->src[5];
    const ggml_tensor * map    = dst->src[6];
    cudaStream_t stream = ctx.stream();

    ink2_args a = {};
    const int fmt = ggml_get_op_params_i32(dst, 0);
    a.M = ggml_get_op_params_i32(dst, 1);
    a.K = ggml_get_op_params_i32(dst, 2);
    a.R = std::max(1, std::min(INK2_RMAX, 10240 / a.K));
    a.codes  = (const uint8_t *) codes->data;
    a.scales = (const uint8_t *) scales->data;
    a.table  = table->data;
    a.e4m3   = aux ? (const float *) aux->data : nullptr;
    a.x      = (const float *) x->data;
    a.y      = (float *) dst->data;
    a.row_map = dst->src[7] ? (const int32_t *) dst->src[7]->data : nullptr;
    a.M_out  = dst->ne[0];

    int n_slab = 1;
    if (ids) {
        a.ids    = (const int32_t *) ids->data;
        a.map    = (const int16_t *) map->data;
        a.n_used = ids->ne[0];
        a.N      = ids->ne[1];
        a.n_xs   = x->ne[1];
        a.n_exp  = map->ne[1];
        a.codes_nb_e  = codes->nb[2];
        a.scales_nb_e = fmt == INK2_NVFP4 ? scales->nb[2] : scales->nb[1];
        n_slab = fmt == INK2_NVFP4 ? codes->ne[2] : codes->ne[2];
        if (!ggml_get_op_params_i32(dst, 3)) {
            CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        }
    } else {
        a.N = dst->ne[1];
        a.n_used = 1;
        a.n_xs = 1;
    }

    static const bool no_chunk = getenv("GGML_INK2_NO_CHUNK") != nullptr;
    if (!no_chunk && (ids ? a.N <= INK2_VEC_NC : a.N == 1)) {
        const int n_pairs = ids ? a.n_used * a.N : 1;
        bool done = false;
        switch (fmt) {
            case INK2_HT1:   done = ink2_launch_chunk<INK2_HT1>  (a, n_pairs, stream); break;
            case INK2_HT2:   done = ink2_launch_chunk<INK2_HT2>  (a, n_pairs, stream); break;
            case INK2_HT3:   done = ink2_launch_chunk<INK2_HT3>  (a, n_pairs, stream); break;
            case INK2_RTR1:  done = ink2_launch_chunk<INK2_RTR1> (a, n_pairs, stream); break;
            case INK2_RTR2:  done = ink2_launch_chunk<INK2_RTR2> (a, n_pairs, stream); break;
            case INK2_RTR3:  done = ink2_launch_chunk<INK2_RTR3> (a, n_pairs, stream); break;
            case INK2_RTR4:  done = ink2_launch_chunk<INK2_RTR4> (a, n_pairs, stream); break;
            case INK2_NVFP4: done = ink2_launch_chunk<INK2_NVFP4>(a, n_pairs, stream); break;
            case INK2_LM6:   done = ink2_launch_chunk<INK2_LM6>  (a, n_pairs, stream); break;
            case INK2_LM8:   done = ink2_launch_chunk<INK2_LM8>  (a, n_pairs, stream); break;
            default: GGML_ABORT("ink2: unknown format %d", fmt);
        }
        if (done) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    static const bool no_vec = getenv("GGML_INK2_NO_VEC") != nullptr;
    if (!no_vec && a.N <= INK2_VEC_NC) {
        const int n_pairs = ids ? a.n_used * a.N : 1;
        bool done = false;
        switch (fmt) {
            case INK2_HT1:   done = ink2_launch_vec<INK2_HT1>  (a, n_pairs, stream); break;
            case INK2_HT2:   done = ink2_launch_vec<INK2_HT2>  (a, n_pairs, stream); break;
            case INK2_HT3:   done = ink2_launch_vec<INK2_HT3>  (a, n_pairs, stream); break;
            case INK2_RTR1:  done = ink2_launch_vec<INK2_RTR1> (a, n_pairs, stream); break;
            case INK2_RTR2:  done = ink2_launch_vec<INK2_RTR2> (a, n_pairs, stream); break;
            case INK2_RTR3:  done = ink2_launch_vec<INK2_RTR3> (a, n_pairs, stream); break;
            case INK2_RTR4:  done = ink2_launch_vec<INK2_RTR4> (a, n_pairs, stream); break;
            case INK2_NVFP4: done = ink2_launch_vec<INK2_NVFP4>(a, n_pairs, stream); break;
            case INK2_LM6:   done = ink2_launch_vec<INK2_LM6>  (a, n_pairs, stream); break;
            case INK2_LM8:   done = ink2_launch_vec<INK2_LM8>  (a, n_pairs, stream); break;
            default: GGML_ABORT("ink2: unknown format %d", fmt);
        }
        if (done) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    static const bool no_tile = getenv("GGML_INK2_NO_TILE") != nullptr;
    if (!no_tile && a.N > INK2_TILE_MIN_N) {
        bool done = false;
        switch (fmt) {
            case INK2_HT1:   done = ink2_launch_tile<INK2_HT1>  (ctx, a, n_slab, stream); break;
            case INK2_HT2:   done = ink2_launch_tile<INK2_HT2>  (ctx, a, n_slab, stream); break;
            case INK2_HT3:   done = ink2_launch_tile<INK2_HT3>  (ctx, a, n_slab, stream); break;
            case INK2_RTR1:  done = ink2_launch_tile<INK2_RTR1> (ctx, a, n_slab, stream); break;
            case INK2_RTR2:  done = ink2_launch_tile<INK2_RTR2> (ctx, a, n_slab, stream); break;
            case INK2_RTR3:  done = ink2_launch_tile<INK2_RTR3> (ctx, a, n_slab, stream); break;
            case INK2_RTR4:  done = ink2_launch_tile<INK2_RTR4> (ctx, a, n_slab, stream); break;
            case INK2_NVFP4: done = ink2_launch_tile<INK2_NVFP4>(ctx, a, n_slab, stream); break;
            case INK2_LM6:   done = ink2_launch_tile<INK2_LM6>  (ctx, a, n_slab, stream); break;
            case INK2_LM8:   done = ink2_launch_tile<INK2_LM8>  (ctx, a, n_slab, stream); break;
            default: GGML_ABORT("ink2: unknown format %d", fmt);
        }
        if (done) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const dim3 grid((a.M + a.R - 1) / a.R, n_slab, 1);
    const size_t smem = (size_t) a.R * a.K * sizeof(float) + (ids ? (size_t) a.N * sizeof(int) : 0);
    GGML_ASSERT(smem <= 48 * 1024);

    switch (fmt) {
        case INK2_HT1:   ink2_mul_mat_kernel<INK2_HT1>  <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_HT2:   ink2_mul_mat_kernel<INK2_HT2>  <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_HT3:   ink2_mul_mat_kernel<INK2_HT3>  <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_RTR1:  ink2_mul_mat_kernel<INK2_RTR1> <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_RTR2:  ink2_mul_mat_kernel<INK2_RTR2> <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_RTR3:  ink2_mul_mat_kernel<INK2_RTR3> <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_RTR4:  ink2_mul_mat_kernel<INK2_RTR4> <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_NVFP4: ink2_mul_mat_kernel<INK2_NVFP4><<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_LM6:   ink2_mul_mat_kernel<INK2_LM6>  <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        case INK2_LM8:   ink2_mul_mat_kernel<INK2_LM8>  <<<grid, INK2_THREADS, smem, stream>>>(a); break;
        default: GGML_ABORT("ink2: unknown format %d", fmt);
    }
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void ink2_rel_bias_kernel(float * y, const char * table, const char * idx, int64_t n_kv, int64_t n_q,
                                            int64_t n_head, int64_t tnb1, int64_t tnb2, int64_t inb1) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_kv * n_q * n_head) {
        return;
    }
    const int64_t j = i % n_kv;
    const int64_t q = (i / n_kv) % n_q;
    const int64_t h = i / (n_kv * n_q);
    const int32_t b = ((const int32_t *) (idx + q * inb1))[j];
    y[i] += *(const float *) (table + q * tnb2 + b * tnb1 + h * sizeof(float));
}

void ggml_cuda_op_ink2_rel_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * table = dst->src[1];
    const ggml_tensor * idx   = dst->src[2];
    const int64_t n = ggml_nelements(dst);
    const int threads = 256;
    ink2_rel_bias_kernel<<<(n + threads - 1) / threads, threads, 0, ctx.stream()>>>(
        (float *) dst->data, (const char *) table->data, (const char *) idx->data, dst->ne[0], dst->ne[1], dst->ne[2],
        table->nb[1], table->nb[2], idx->nb[1]);
    CUDA_CHECK(cudaGetLastError());
}

// GGML_OP_INK2_RHT: one block per column. x * signs_in in shared memory with the B factor (given transposed, so a
// straight copy), each b-long slice dotted with B four outputs a thread (one x read for four products); then the
// Sylvester factor as butterflies over the a index, one warp per column of the [a, b] tile (lanes hold the a index,
// shuffles for the strides under 32, registers above), and the scale and signs_out on the way out.
#define INK2_RHT_THREADS 1024
#define INK2_RHT_J       8  // most a/32 (a = 256)

static __global__ void __launch_bounds__(INK2_RHT_THREADS)
ink2_rht_kernel(const float * x, const float * Bt, const float * si, const float * so, float * y,
                int n, int a, int b, float scale, bool aligned) {
    extern __shared__ float smem[];
    float * xs = smem, * z = smem + n, * Bs = smem + 2 * n;
    const int64_t c = blockIdx.x;
    x += c * n;
    y += c * n;
    if (aligned) {
        for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
            float4 v = ((const float4 *) x)[i];
            if (si) {
                const float4 s4 = ((const float4 *) si)[i];
                v.x *= s4.x; v.y *= s4.y; v.z *= s4.z; v.w *= s4.w;
            }
            ((float4 *) xs)[i] = v;
        }
        for (int i = threadIdx.x; i < b * b / 4; i += blockDim.x) {
            ((float4 *) Bs)[i] = ((const float4 *) Bt)[i];
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            xs[i] = si ? x[i] * si[i] : x[i];
        }
        for (int i = threadIdx.x; i < b * b; i += blockDim.x) {
            Bs[i] = Bt[i];
        }
    }
    __syncthreads();
    const int b4 = b / 4;
    for (int t = threadIdx.x; t < a * b4; t += blockDim.x) {
        const int ak = t / b4, bi = (t - ak * b4) * 4;
        const float * xr = xs + ak * b;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int bk = 0; bk < b; ++bk) {
            const float xv = xr[bk];
            const float4 bv = *(const float4 *) (Bs + bk * b + bi);
            acc.x += bv.x * xv;
            acc.y += bv.y * xv;
            acc.z += bv.z * xv;
            acc.w += bv.w * xv;
        }
        *(float4 *) (z + ak * b + bi) = acc;
    }
    __syncthreads();
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int n_warps = blockDim.x / WARP_SIZE;
    const int aw = min(a, WARP_SIZE);           // lanes per column
    const int cpw = WARP_SIZE / aw;             // columns per warp (a = 16: two)
    const int J = a / aw;                       // values per lane
    const int sub = lane / aw, l = lane % aw;
    for (int bi0 = warp * cpw; bi0 < b; bi0 += n_warps * cpw) {
        const int bi = bi0 + sub;
        const bool ok = bi < b;
        float v[INK2_RHT_J];
#pragma unroll
        for (int j = 0; j < INK2_RHT_J; ++j) {
            v[j] = ok && j < J ? z[(l + aw * j) * b + bi] : 0.0f;
        }
        for (int h = 1; h < aw; h *= 2) {
#pragma unroll
            for (int j = 0; j < INK2_RHT_J; ++j) {
                const float o = __shfl_xor_sync(0xffffffff, v[j], h);
                v[j] = (l & h) ? o - v[j] : v[j] + o;
            }
        }
#pragma unroll
        for (int h = 1; h < INK2_RHT_J; h *= 2) {
#pragma unroll
            for (int j = 0; j < INK2_RHT_J; ++j) {
                if ((j & h) == 0 && j + h < J) {
                    const float u = v[j], w = v[j + h];
                    v[j] = u + w;
                    v[j + h] = u - w;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < INK2_RHT_J; ++j) {
            if (ok && j < J) {
                z[(l + aw * j) * b + bi] = v[j];
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        y[i] = so ? (z[i] * scale) * so[i] : z[i] * scale;
    }
}

// The same rotation split over the B index: block (c, g) owns the columns bi = 4 g .. 4 g + 3 of z = X B^T (X the
// column as [a, b]), so its A transform (over ak, per bi) needs no other block. Every output is computed with the same
// operations in the same order as ink2_rht_kernel's, so the two agree bitwise; one decode column now spreads over b/4
// SMs instead of one.
#define INK2_RHT_SPLIT_THREADS 128
#define INK2_RHT_BW            4

struct ink2_rht_sets {
    const float * x[5];  // ggml_ink2_rht_sets: set blockIdx.z's input,
    const float * si[5]; // its input signs
    const float * so[5]; // and its output signs
};

static __global__ void __launch_bounds__(INK2_RHT_SPLIT_THREADS)
ink2_rht_split_kernel(const float * x, const float * Bt, const float * si, const float * so, float * y,
                      int n, int a, int b, float scale, const ink2_rht_sets sets, int64_t cnt) {
    extern __shared__ float smem[];
    float * xs = smem, * z = smem + n, * Bs = z + a * INK2_RHT_BW;
    const int64_t c = blockIdx.x;
    const int bi0 = blockIdx.y * INK2_RHT_BW;
    if (gridDim.z > 1) {
        x  = sets.x[blockIdx.z];
        si = sets.si[blockIdx.z];
        so = sets.so[blockIdx.z];
        y += blockIdx.z * cnt * n;
    }
    x += c * n;
    y += c * n;
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
        float4 v = ((const float4 *) x)[i];
        if (si) {
            const float4 s4 = ((const float4 *) si)[i];
            v.x *= s4.x; v.y *= s4.y; v.z *= s4.z; v.w *= s4.w;
        }
        ((float4 *) xs)[i] = v;
    }
    for (int bk = threadIdx.x; bk < b; bk += blockDim.x) {
        ((float4 *) Bs)[bk] = *(const float4 *) (Bt + bk * b + bi0);
    }
    __syncthreads();
    for (int ak = threadIdx.x; ak < a; ak += blockDim.x) {
        const float * xr = xs + ak * b;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int bk = 0; bk < b; ++bk) {
            const float xv = xr[bk];
            const float4 bv = ((const float4 *) Bs)[bk];
            acc.x += bv.x * xv;
            acc.y += bv.y * xv;
            acc.z += bv.z * xv;
            acc.w += bv.w * xv;
        }
        ((float4 *) z)[ak] = acc; // z [a, BW]
    }
    __syncthreads();
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int n_warps = blockDim.x / WARP_SIZE;
    const int aw = min(a, WARP_SIZE);
    const int cpw = WARP_SIZE / aw;
    const int J = a / aw;
    const int sub = lane / aw, l = lane % aw;
    for (int bl0 = warp * cpw; bl0 < INK2_RHT_BW; bl0 += n_warps * cpw) {
        const int bl = bl0 + sub;
        const bool ok = bl < INK2_RHT_BW;
        float v[INK2_RHT_J];
#pragma unroll
        for (int j = 0; j < INK2_RHT_J; ++j) {
            v[j] = ok && j < J ? z[(l + aw * j) * INK2_RHT_BW + bl] : 0.0f;
        }
        for (int h = 1; h < aw; h *= 2) {
#pragma unroll
            for (int j = 0; j < INK2_RHT_J; ++j) {
                const float o = __shfl_xor_sync(0xffffffff, v[j], h);
                v[j] = (l & h) ? o - v[j] : v[j] + o;
            }
        }
#pragma unroll
        for (int h = 1; h < INK2_RHT_J; h *= 2) {
#pragma unroll
            for (int j = 0; j < INK2_RHT_J; ++j) {
                if ((j & h) == 0 && j + h < J) {
                    const float u = v[j], w = v[j + h];
                    v[j] = u + w;
                    v[j + h] = u - w;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < INK2_RHT_J; ++j) {
            if (ok && j < J) {
                const int i = (l + aw * j) * b + bi0 + bl;
                y[i] = so ? (v[j] * scale) * so[i] : v[j] * scale;
            }
        }
    }
}

// ink2_rht_split_kernel templated on the pack's decode shapes (A Sylvester factor, B the dense one, BW columns of B a
// block). Every z output has its own thread and the thread that computes it keeps it for the A transform: warp w,
// lane = sub * AW + l holds column bl = (w / J) * CPW + sub and row ak = l + AW * (w % J), so for A <= 32 the lane
// butterflies run on the phase-1 result in registers and only A = 256 (J = 8) passes z through shared memory for the
// register butterflies over j. x rows are padded to an odd number of float4 (no bank conflicts on the float4 row
// reads), B's columns are kept transposed ([BW][B], a broadcast read), and B, signs_out and the set pointers (by
// constant index) are loaded before the first barrier. Same operations in the same order as ink2_rht_split_kernel
// (bk-ordered FMA chain from 0, the same butterflies, scale, signs_out), so the outputs agree bitwise.
// The body of ink2_rht_split_t_kernel for column c, column group by, in a block of TT >= BW * A threads: threads
// past BW * A only reach the barriers (ink2_rht_mixed_kernel runs every shape with one block size).
// PRO (ggml_ink2_rht_pro) makes x in the staging loop from its producer's inputs, with the producer's own expressions:
// 1 the soft-capped SwiGLU of the column's halves (k_ink2_swiglu; blocks of column group 0 also write it to raw), 2
// sigmoid(x2) * x (the chain kernel's SIGMOID then MUL); the product then meets signs_in as a loaded x would.
template <int A, int B, int BW, int TT, int PRO = 0>
static __device__ __forceinline__ void ink2_rht_split_t_body(const float * Bt, const float * x, const float * si,
                                                             const float * so, float * y, float scale, int64_t c,
                                                             int by, float4 * xs4, float4 * Bs4, float * zs,
                                                             const float * x2 = nullptr, float * raw = nullptr) {
    constexpr int AW  = A < WARP_SIZE ? A : WARP_SIZE;
    constexpr int CPW = WARP_SIZE / AW;
    constexpr int J   = A / AW;
    constexpr int SB  = (B / 4) % 2 == 0 ? B + 4 : B; // padded x row
    constexpr int N   = A * B;
    constexpr int T   = BW * A;
    static_assert(T % WARP_SIZE == 0 && BW % CPW == 0 && J <= INK2_RHT_J && B % 4 == 0 && T <= TT, "rht shape");
    const bool act = TT == T || threadIdx.x < T;
    float * xs = (float *) xs4, * Bs = (float *) Bs4;

    const int bi0 = by * BW;
    x += (PRO == 1 ? 2 : 1) * c * N;
    y += c * N;
    if constexpr (PRO == 1) {
        raw = by == 0 ? raw + c * N : nullptr;
    }
    if constexpr (PRO == 2) {
        x2 += c * N;
    }

    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int sub = lane / AW, l = lane % AW;
    const int bl = (warp / J) * CPW + sub, j = warp % J, ak = l + AW * j;

    const int oi = ak * B + bi0 + bl;
    float sov = 1.0f;
    if (act) {
        for (int i = threadIdx.x; i < BW * B; i += T) {
            const int r = i / B, bk = i - r * B;
            Bs[i] = Bt[bk * B + bi0 + r];
        }
        sov = so ? so[oi] : 1.0f;
#pragma unroll
        for (int k = 0; k < (N / 4 + T - 1) / T; ++k) {
            const int i = threadIdx.x + k * T;
            if ((N / 4) % T != 0 && i >= N / 4) {
                break;
            }
            float4 v;
            if constexpr (PRO == 1) {
                const float4 g = ((const float4 *) x)[i], u = ((const float4 *) (x + N))[i];
                v.x = ink2_swiglu1(g.x, u.x); v.y = ink2_swiglu1(g.y, u.y);
                v.z = ink2_swiglu1(g.z, u.z); v.w = ink2_swiglu1(g.w, u.w);
                if (raw) {
                    ((float4 *) raw)[i] = v;
                }
            } else if constexpr (PRO == 2) {
                const float4 o = ((const float4 *) x)[i], g = ((const float4 *) x2)[i];
                v.x = ink2_sigmoid1(g.x) * o.x; v.y = ink2_sigmoid1(g.y) * o.y;
                v.z = ink2_sigmoid1(g.z) * o.z; v.w = ink2_sigmoid1(g.w) * o.w;
            } else {
                v = ((const float4 *) x)[i];
            }
            if (si) {
                const float4 s4 = ((const float4 *) si)[i];
                v.x *= s4.x; v.y *= s4.y; v.z *= s4.z; v.w *= s4.w;
            }
            const int r = (4 * i) / B, bk = 4 * i - r * B;
            *(float4 *) (xs + r * SB + bk) = v;
        }
    }
    __syncthreads();

    float v = 0.0f;
    if (act) {
        const float4 * xr = (const float4 *) (xs + ak * SB);
        const float4 * br = (const float4 *) (Bs + bl * B);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < B / 4; ++k) {
            const float4 xv = xr[k], bv = br[k];
            acc += bv.x * xv.x;
            acc += bv.y * xv.y;
            acc += bv.z * xv.z;
            acc += bv.w * xv.w;
        }
        v = acc;
#pragma unroll
        for (int h = 1; h < AW; h *= 2) {
            const float o = __shfl_xor_sync(0xffffffff, v, h);
            v = (l & h) ? o - v : v + o;
        }
    }
    if constexpr (J > 1) {
        if (act) {
            zs[ak * BW + bl] = v;
        }
        __syncthreads();
        if (act) {
            float w[J];
#pragma unroll
            for (int jj = 0; jj < J; ++jj) {
                w[jj] = zs[(l + AW * jj) * BW + bl];
            }
#pragma unroll
            for (int h = 1; h < J; h *= 2) {
#pragma unroll
                for (int jj = 0; jj < J; ++jj) {
                    if ((jj & h) == 0) {
                        const float u = w[jj], t = w[jj + h];
                        w[jj] = u + t;
                        w[jj + h] = u - t;
                    }
                }
            }
#pragma unroll
            for (int jj = 0; jj < J; ++jj) {
                if (jj == j) {
                    v = w[jj];
                }
            }
        }
    }
    if (act) {
        y[oi] = so ? (v * scale) * sov : v * scale;
    }
}

template <int A, int B, int BW, int PRO = 0>
static __global__ void __launch_bounds__(BW * A)
ink2_rht_split_t_kernel(const float * Bt, float * y, float scale, const ink2_rht_sets sets, int n_sets, int64_t cnt,
                        const float * x2 = nullptr, float * raw = nullptr) {
    constexpr int J  = A / (A < WARP_SIZE ? A : WARP_SIZE);
    constexpr int SB = (B / 4) % 2 == 0 ? B + 4 : B;
    __shared__ float4 xs4[A * SB / 4];
    __shared__ float4 Bs4[BW * B / 4];
    __shared__ float  zs[J > 1 ? A * BW : 1];

    const float * x, * si, * so;
    switch (blockIdx.z) {
        case 1:  x = sets.x[1]; si = sets.si[1]; so = sets.so[1]; break;
        case 2:  x = sets.x[2]; si = sets.si[2]; so = sets.so[2]; break;
        case 3:  x = sets.x[3]; si = sets.si[3]; so = sets.so[3]; break;
        case 4:  x = sets.x[4]; si = sets.si[4]; so = sets.so[4]; break;
        default: x = sets.x[0]; si = sets.si[0]; so = sets.so[0]; break;
    }
    ink2_rht_split_t_body<A, B, BW, BW * A, PRO>(Bt, x, si, so, y + blockIdx.z * cnt * (A * B), scale, blockIdx.x,
                                                 blockIdx.y, xs4, Bs4, zs, x2, raw);
}

// one-token decode: the gu input rotation (n = 2304 = 32 x 72, ink2_rht_split_t_kernel<32, 72, 2>'s 36 blocks of 64
// threads) and the router GEMV in one launch (INK2_GLUE_RHT_ROUTER). Each router row is one 64-thread block that
// replays mul_mat_vec_f<float, float, 1, 256>'s thread partition: thread t runs virtual threads t + 64 k (k < 4), each
// with its own float2 FMA chain over col2 = t + 64 k, t + 64 k + 256, ...; virtual warp 2 k + t / 32 is real warp
// t / 32's lanes with the same lane ids, so its butterfly is the same, and the 8 warp sums go through buf_iw and the
// second-stage butterfly as before. Bitwise equal to the two launches.
static __global__ void __launch_bounds__(64)
ink2_rht_router_kernel(const float * Bt, const float * x, const float * si, float * y, float scale, int n_rot,
                       const float * w, const float * xw, float * dst, int ncols2, int stride_row) {
    if ((int) blockIdx.x < n_rot) {
        constexpr int SB = (72 / 4) % 2 == 0 ? 72 + 4 : 72;
        __shared__ float4 xs4[32 * SB / 4];
        __shared__ float4 Bs4[2 * 72 / 4];
        __shared__ float  zs[1];
        ink2_rht_split_t_body<32, 72, 2, 64>(Bt, x, si, nullptr, y, scale, 0, blockIdx.x, xs4, Bs4, zs);
        return;
    }
    constexpr int block_size = 256;
    __shared__ float buf_iw[WARP_SIZE];
    const int row = blockIdx.x - n_rot;
    const int tid = threadIdx.x;
    const float2 * x2 = (const float2 *) (w + row * stride_row);
    const float2 * y2 = (const float2 *) xw;
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 0.0f;
    }
    __syncthreads();
    // every pair this thread reads is loaded before the first FMA, so the loads share one memory round trip instead of one
    // per pair; 5 pairs per virtual thread cover ncols2 = 1152 (the glue asserts n = 2304), and a pair past ncols2 loads a
    // clamped element and skips its FMAs, so each sumf[k] sees the same FMAs in the same order
    float2 wv[4][5], yv[4][5];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            const int col2 = min(tid + 64 * k + block_size * m, ncols2 - 1);
            wv[k][m] = x2[col2];
            yv[k][m] = y2[col2];
        }
    }
    float sumf[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        sumf[k] = 0.0f;
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (tid + 64 * k + block_size * m < ncols2) {
                ggml_cuda_mad(sumf[k], wv[k][m].x, yv[k][m].x);
                ggml_cuda_mad(sumf[k], wv[k][m].y, yv[k][m].y);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        sumf[k] = warp_reduce_sum<WARP_SIZE>(sumf[k]);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        buf_iw[2 * k + tid / WARP_SIZE] = sumf[k];
    }
    __syncthreads();
    if (tid >= WARP_SIZE) {
        return;
    }
    float v = buf_iw[tid];
    v = warp_reduce_sum<WARP_SIZE>(v);
    if (tid == 0) {
        dst[row] = v;
    }
}

// x [2304], Bt [72, 72], signs_in [2304] -> y [2304]; w [ncols, rows] f32 rows, xw [ncols] -> dst [rows]
void ink2_rht_router_launch(const float * x, const float * Bt, const float * si, float scale, float * y,
                            const float * w, const float * xw, float * dst, int ncols, int stride_row, int rows,
                            cudaStream_t stream) {
    const int n_rot = 72 / 2;
    ink2_rht_router_kernel<<<n_rot + rows, 64, 0, stream>>>(Bt, x, si, y, scale, n_rot, w, xw, dst, ncols / 2, stride_row);
}

// dev P100 nvprof, one-token decode, us a call of the plain 32 x 72 kernel by BW: 2 6.13, 4 5.97, 6 5.26, 8 5.52,
// 9 5.39, 12 6.09, 18 6.88, 24 8.00; 256 x 12: 1 4.92, 2 5.34, 3 6.30, 4 6.49
#ifndef INK2_RHT_BW32
#define INK2_RHT_BW32 6
#endif
#ifndef INK2_RHT_BW256
#define INK2_RHT_BW256 1
#endif

template <int A, int B, int BW>
static void ink2_rht_split_t_launch(const float * Bt, float * y, float scale, const ink2_rht_sets & sets, int n_sets,
                                    int64_t cnt, cudaStream_t stream) {
    ink2_rht_split_t_kernel<A, B, BW><<<dim3((unsigned) cnt, B / BW, n_sets), BW * A, 0, stream>>>(
        Bt, y, scale, sets, n_sets, cnt);
}

template <int A, int B, int BW, int PRO>
static void ink2_rht_pro_launch(const float * Bt, float * y, float scale, const ink2_rht_sets & sets, int64_t cnt,
                                const float * x2, float * raw, cudaStream_t stream) {
    ink2_rht_split_t_kernel<A, B, BW, PRO><<<dim3((unsigned) cnt, B / BW, 1), BW * A, 0, stream>>>(
        Bt, y, scale, sets, 1, cnt, x2, raw);
}

// ggml_ink2_rht_pro: the decode shapes of its two bridges (expert FFN 1152 = 16 x 72, attention output 3072 = 256 x 12).
// The SwiGLU blocks take BW = 18 columns of B (4 blocks a column), so the replayed SwiGLU is 4 values a thread
// (dev P100 nvprof, one call: BW 18 7.4 us, 12 9.6, 24 10.2, 6 13.3, 36 11.8; the gate's BW 1 5.8 us, 2-4 6.0-7.0).
static void ink2_rht_pro(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int mode) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * B = dst->src[1];
    const int n = (int) dst->ne[0], b = (int) B->ne[0];
    const int a = ggml_get_op_params_i32(dst, 0);
    const float scale = ggml_get_op_params_f32(dst, 1);
    const int64_t cnt = ggml_nelements(x) / x->ne[0];
    ink2_rht_sets sets = {};
    sets.x[0]  = (const float *) x->data;
    sets.si[0] = dst->src[2] ? (const float *) dst->src[2]->data : nullptr;
    const float * x2 = mode == 2 ? (const float *) dst->src[4]->data : nullptr;
    GGML_ASSERT((uintptr_t) B->data % 16 == 0 && (uintptr_t) sets.x[0] % 16 == 0 && (uintptr_t) sets.si[0] % 16 == 0 &&
                (uintptr_t) x2 % 16 == 0 && n == a * b && cnt <= INT_MAX);
    const float * Bt = (const float *) B->data;
    float * y = (float *) dst->data;
    cudaStream_t st = ctx.stream();
    if (mode == 1 && a == 16 && b == 72) {
        ink2_rht_pro_launch<16, 72, 18, 1>(Bt, y + cnt * n, scale, sets, cnt, nullptr, y, st);
    } else if (mode == 2 && a == 256 && b == 12) {
        ink2_rht_pro_launch<256, 12, 1, 2>(Bt, y, scale, sets, cnt, x2, nullptr, st);
    } else {
        GGML_ABORT("ggml_ink2_rht_pro: shape %d x %d (mode %d) has no bridge kernel", a, b, mode);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ggml_ink2_rht of up to 5 sets of different sizes in one launch (inkling2_loop's attention output rotations at
// decode): blockIdx.x runs over the sets' blocks in order, set s owning blocks start[s] .. start[s + 1] - 1, each
// running ink2_rht_split_t_body for its shape (0: 256 x 12, 1: 32 x 32, 2: 32 x 12) with 256 threads, so every output
// is computed exactly as the per-set launch computes it.
#define INK2_RHT_MIXED_THREADS 256
#define INK2_RHT_MIXED_SMEM4   (256 * 12 / 4 + 12 / 4 + 256 / 4) // the largest shape's xs4, Bs4 and zs

struct ink2_rht_mixed {
    const float * x[5];
    const float * so[5];
    const float * Bt[5];
    float *       y[5];
    float         scale[5];
    int           shape[5];
    int           start[5]; // start[s] the set's first block; past n_sets INT_MAX
};

static __global__ void __launch_bounds__(INK2_RHT_MIXED_THREADS)
ink2_rht_mixed_kernel(const ink2_rht_mixed p) {
    __shared__ float4 sm4[INK2_RHT_MIXED_SMEM4];
    const int bx = blockIdx.x;
    const int s = (bx >= p.start[1]) + (bx >= p.start[2]) + (bx >= p.start[3]) + (bx >= p.start[4]);
    const float * x, * so, * Bt;
    float * y;
    float scale;
    int shape, local;
    switch (s) {
        case 1:  x = p.x[1]; so = p.so[1]; Bt = p.Bt[1]; y = p.y[1]; scale = p.scale[1]; shape = p.shape[1]; local = bx - p.start[1]; break;
        case 2:  x = p.x[2]; so = p.so[2]; Bt = p.Bt[2]; y = p.y[2]; scale = p.scale[2]; shape = p.shape[2]; local = bx - p.start[2]; break;
        case 3:  x = p.x[3]; so = p.so[3]; Bt = p.Bt[3]; y = p.y[3]; scale = p.scale[3]; shape = p.shape[3]; local = bx - p.start[3]; break;
        case 4:  x = p.x[4]; so = p.so[4]; Bt = p.Bt[4]; y = p.y[4]; scale = p.scale[4]; shape = p.shape[4]; local = bx - p.start[4]; break;
        default: x = p.x[0]; so = p.so[0]; Bt = p.Bt[0]; y = p.y[0]; scale = p.scale[0]; shape = p.shape[0]; local = bx;               break;
    }
    constexpr int TT = INK2_RHT_MIXED_THREADS;
    switch (shape) {
        case 1: // 32 x 32, BW 2: 16 blocks a column
            ink2_rht_split_t_body<32, 32, 2, TT>(Bt, x, nullptr, so, y, scale, local / 16, local % 16, sm4,
                                                 sm4 + 32 * 36 / 4, (float *) (sm4 + 32 * 36 / 4 + 2 * 32 / 4));
            break;
        case 2: // 32 x 12, BW 1: 12 blocks a column
            ink2_rht_split_t_body<32, 12, 1, TT>(Bt, x, nullptr, so, y, scale, local / 12, local % 12, sm4,
                                                 sm4 + 32 * 12 / 4, (float *) (sm4 + 32 * 12 / 4 + 12 / 4));
            break;
        default: // 256 x 12, BW 1: 12 blocks a column
            ink2_rht_split_t_body<256, 12, 1, TT>(Bt, x, nullptr, so, y, scale, local / 12, local % 12, sm4,
                                                  sm4 + 256 * 12 / 4, (float *) (sm4 + 256 * 12 / 4 + 12 / 4));
            break;
    }
}

static int ink2_rht_mixed_shape(int a, int b) {
    return a == 256 && b == 12 ? 0 : a == 32 && b == 32 ? 1 : a == 32 && b == 12 ? 2 : -1;
}

bool ggml_cuda_ink2_rht_mixed_supported(const ggml_tensor * dst) {
    const int n_sets = ggml_get_op_params_i32(dst, 2);
    if (n_sets < 1 || n_sets > 5) {
        return false;
    }
    for (int z = 0; z < n_sets; ++z) {
        const int32_t d = ggml_get_op_params_i32(dst, 5 + 2 * z);
        const ggml_tensor * B = dst->src[5 + ((d >> 12) & 3)];
        if (!B || ink2_rht_mixed_shape(d & 0xfff, (int) B->ne[0]) < 0) {
            return false;
        }
    }
    return true;
}

// op param 3 bit 2 (inkling2_loop's rot_out_mixed): set z (op param 2 sets, op param 4 columns) reads its [n, cnt]
// input at element offset op param 6 + 2 z of src[8 + (d >> 16 & 1)] and its output signs at src[z], with B at
// src[5 + (d >> 12 & 3)] and a = d & 0xfff (d op param 5 + 2 z); the sets' outputs follow each other in dst
static void ggml_cuda_op_ink2_rht_mixed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n_sets = ggml_get_op_params_i32(dst, 2);
    const int64_t cnt = ggml_get_op_params_i32(dst, 4);
    GGML_ASSERT(n_sets >= 1 && n_sets <= 5 && cnt >= 1);
    ink2_rht_mixed p = {};
    int64_t blocks = 0, off_y = 0;
    for (int z = 0; z < 5; ++z) {
        p.start[z] = INT_MAX;
    }
    for (int z = 0; z < n_sets; ++z) {
        const int32_t d = ggml_get_op_params_i32(dst, 5 + 2 * z);
        const int a = d & 0xfff;
        const ggml_tensor * B = dst->src[5 + ((d >> 12) & 3)];
        const ggml_tensor * xt = dst->src[8 + ((d >> 16) & 1)];
        const int b = (int) B->ne[0], n = a * b;
        const int shape = ink2_rht_mixed_shape(a, b);
        GGML_ASSERT(shape >= 0);
        p.x[z]     = (const float *) xt->data + ggml_get_op_params_i32(dst, 6 + 2 * z);
        p.so[z]    = (const float *) dst->src[z]->data;
        p.Bt[z]    = (const float *) B->data;
        p.y[z]     = (float *) dst->data + off_y;
        p.scale[z] = 1.0f / sqrtf((float) n);
        p.shape[z] = shape;
        p.start[z] = (int) blocks;
        GGML_ASSERT((uintptr_t) p.x[z] % 16 == 0 && (uintptr_t) p.Bt[z] % 16 == 0);
        blocks += cnt * (shape == 1 ? 16 : 12);
        off_y  += cnt * n;
    }
    GGML_ASSERT(off_y == ggml_nelements(dst) && blocks <= INT_MAX);
    ink2_rht_mixed_kernel<<<(unsigned) blocks, INK2_RHT_MIXED_THREADS, 0, ctx.stream()>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_ink2_rht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (const int pro = (ggml_get_op_params_i32(dst, 3) >> 16) & 3) {
        ink2_rht_pro(ctx, dst, pro);
        return;
    }
    if (ggml_get_op_params_i32(dst, 3) & 4) {
        ggml_cuda_op_ink2_rht_mixed(ctx, dst);
        return;
    }
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * B = dst->src[1];
    const int n = (int) x->ne[0], b = (int) B->ne[0];
    const int a = ggml_get_op_params_i32(dst, 0);
    const float scale = ggml_get_op_params_f32(dst, 1);
    const int n_sets = std::max(1, ggml_get_op_params_i32(dst, 2));
    const int32_t flags = ggml_get_op_params_i32(dst, 3);
    const int64_t cnt = ggml_nelements(x) / n;
    const size_t smem = (size_t) (2 * n + b * b) * sizeof(float);
    GGML_ASSERT(smem <= 48 * 1024 && cnt <= INT_MAX && b % 4 == 0 && n % 4 == 0 && a <= 32 * INK2_RHT_J);
    ink2_rht_sets sets = {};
    bool aligned = (uintptr_t) B->data % 16 == 0;
    for (int z = 0; z < n_sets; ++z) {
        if (flags & 1) { // ggml_ink2_rht_sets
            const int k = (flags >> (4 + 2 * z)) & 3;
            const float * sg = dst->src[2 + z] ? (const float *) dst->src[2 + z]->data : nullptr;
            sets.x[z]  = (const float *) (k == 0 ? x : dst->src[6 + k])->data;
            sets.si[z] = (flags & 2) ? nullptr : sg;
            sets.so[z] = (flags & 2) ? sg : nullptr;
        } else {         // ggml_ink2_rht
            sets.x[z]  = (const float *) x->data;
            sets.si[z] = dst->src[2] ? (const float *) dst->src[2]->data : nullptr;
            sets.so[z] = dst->src[3] ? (const float *) dst->src[3]->data : nullptr;
        }
        aligned = aligned && (uintptr_t) sets.x[z] % 16 == 0 && (uintptr_t) sets.si[z] % 16 == 0;
    }
    static const bool no_split = getenv("GGML_INK2_RHT_NO_SPLIT") != nullptr;
    static const bool no_split_t = getenv("GGML_INK2_RHT_NO_SPLIT_T") != nullptr;
    if (!no_split && !no_split_t && aligned && n == a * b && n_sets <= 5) {
        const float * Bt = (const float *) B->data;
        float * y = (float *) dst->data;
        cudaStream_t st = ctx.stream();
        bool done = true;
        // block shapes (BW columns of B a block; the outputs do not depend on BW): GGML_INK2_RHT_BW32 (32 x 72) and
        // GGML_INK2_RHT_BW256 (256 x 12) pick another for testing
        static const int bw32  = getenv("GGML_INK2_RHT_BW32")  ? atoi(getenv("GGML_INK2_RHT_BW32"))  : INK2_RHT_BW32;
        static const int bw256 = getenv("GGML_INK2_RHT_BW256") ? atoi(getenv("GGML_INK2_RHT_BW256")) : INK2_RHT_BW256;
        if (a == 32 && b == 72) {
            switch (bw32) {
                case  4: ink2_rht_split_t_launch<32, 72,  4>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case  6: ink2_rht_split_t_launch<32, 72,  6>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case  8: ink2_rht_split_t_launch<32, 72,  8>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case  9: ink2_rht_split_t_launch<32, 72,  9>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case 12: ink2_rht_split_t_launch<32, 72, 12>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case 18: ink2_rht_split_t_launch<32, 72, 18>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case 24: ink2_rht_split_t_launch<32, 72, 24>(Bt, y, scale, sets, n_sets, cnt, st); break;
                default: ink2_rht_split_t_launch<32, 72,  2>(Bt, y, scale, sets, n_sets, cnt, st); break;
            }
        }
        else if (a ==  16 && b == 72) { ink2_rht_split_t_launch< 16, 72, 2>(Bt, y, scale, sets, n_sets, cnt, st); }
        else if (a == 256 && b == 12) {
            switch (bw256) {
                case  2: ink2_rht_split_t_launch<256, 12, 2>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case  3: ink2_rht_split_t_launch<256, 12, 3>(Bt, y, scale, sets, n_sets, cnt, st); break;
                case  4: ink2_rht_split_t_launch<256, 12, 4>(Bt, y, scale, sets, n_sets, cnt, st); break;
                default: ink2_rht_split_t_launch<256, 12, 1>(Bt, y, scale, sets, n_sets, cnt, st); break;
            }
        }
        else if (a ==  32 && b == 32) { ink2_rht_split_t_launch< 32, 32, 2>(Bt, y, scale, sets, n_sets, cnt, st); }
        else if (a ==  32 && b == 12) { ink2_rht_split_t_launch< 32, 12, 1>(Bt, y, scale, sets, n_sets, cnt, st); }
        else { done = false; }
        if (done) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const size_t smem_s = (size_t) (n + a * INK2_RHT_BW + b * INK2_RHT_BW) * sizeof(float);
    if (!no_split && aligned && b % INK2_RHT_BW == 0 && smem_s <= 48 * 1024) {
        ink2_rht_split_kernel<<<dim3((unsigned) cnt, b / INK2_RHT_BW, n_sets), INK2_RHT_SPLIT_THREADS, smem_s,
                                ctx.stream()>>>(
            sets.x[0], (const float *) B->data, sets.si[0], sets.so[0], (float *) dst->data, n, a, b, scale, sets, cnt);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    for (int z = 0; z < n_sets; ++z) {
        const bool al = (uintptr_t) sets.x[z] % 16 == 0 && (uintptr_t) B->data % 16 == 0 &&
                        (uintptr_t) sets.si[z] % 16 == 0;
        ink2_rht_kernel<<<(unsigned) cnt, INK2_RHT_THREADS, smem, ctx.stream()>>>(
            sets.x[z], (const float *) B->data, sets.si[z], sets.so[z], (float *) dst->data + z * cnt * n, n, a, b,
            scale, al);
    }
    CUDA_CHECK(cudaGetLastError());
}
