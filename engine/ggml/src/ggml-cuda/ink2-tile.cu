// Inkling-2 prefill tile path (GGML_OP_INK2_MUL_MAT for N > INK2_TILE_MIN_N columns): its own translation unit, so
// the decode kernels in ink2.cu compile from unchanged source. ink2_chunk_decode and ink2_args are shared (ink2.cuh).

#include "ink2.cuh"
#include "ggml-inkling2.h"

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

static __global__ void ink2_route_kernel(const int32_t * ids, const int16_t * map, int fmt, int n_exp, int n_pairs,
                                         int cap, int * list, int * counts) {
    __shared__ int s_e, s_cnt, s_w[INK2_TILE_THREADS / 32];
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
        // ascending pair order without atomics: each chunk of blockDim.x pairs is ranked by a ballot scan placed after
        // the counts of the earlier chunks and warps, so the list does not depend on the order of atomic adds
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        for (int base = 0; base < n_pairs; base += blockDim.x) {
            const int i = base + threadIdx.x;
            const bool p = i < n_pairs && ids[i] == e;
            const unsigned m = __ballot_sync(0xffffffffu, p);
            if (lane == 0) {
                s_w[warp] = __popc(m);
            }
            __syncthreads();
            int off = s_cnt;
            for (int w = 0; w < warp; ++w) {
                off += s_w[w];
            }
            if (p) {
                const int j = off + __popc(m & ((1u << lane) - 1));
                if (j < cap) {
                    list[(int64_t) slab * cap + j] = i;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                for (int w = 0; w < blockDim.x / 32; ++w) {
                    s_cnt += s_w[w];
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        counts[slab] = min(s_cnt, cap);
    }
}

// REMAP: each warp covers 8 columns and 64 rows (lanes pair up on the columns), so a warp whose 8 columns all lie past
// the routed count skips its FMAs; its outputs are never stored (s_o < 0). Each output keeps the same ascending-k chain.
// NVFP4 byte table entry: the e2m1 values of a byte's low and high nibbles as doubled magnitudes with the sign, built from
// integer bits as the decode in the store paths did (exact floats, so v * bs is the same product as before)
static __device__ __forceinline__ float2 ink2_nvfp4_byte(const int b) {
    const auto dec = [](const uint32_t nib) {
        const uint32_t v2 = (0xC8643210u >> ((nib & 7) * 4)) & 0xF;
        const float mag = __int_as_float((int) (v2 | 0x4B000000u)) - 8388608.0f;
        return __int_as_float(__float_as_int(mag) | (int) ((nib & 8) << 28));
    };
    return make_float2(dec((uint32_t) b & 0xF), dec(((uint32_t) b >> 4) & 0xF));
}

template <int FMT, bool REMAP>
static __global__ void __launch_bounds__(INK2_TILE_THREADS)
ink2_mul_mat_tile_kernel(const ink2_args a, const int * list, const int * counts, const int cap, const int n_tab,
                         const int row_bytes, const bool ecore, const bool etail, const bool f4) {
    extern __shared__ float smem[];
    float * tab = smem;
    float * Ws  = tab + n_tab;                                  // [BK][BM + 4]
    float * Xs  = Ws + INK2_TILE_BK * (INK2_TILE_BM + 4);      // [BK][BN + 4]
    float2 * lut = reinterpret_cast<float2 *>(Xs + INK2_TILE_BK * (INK2_TILE_BN + 4)); // NVFP4 byte table, 256 entries
    __shared__ int s_x[INK2_TILE_BN], s_o[INK2_TILE_BN];

    const bool experts = a.ids != nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    int c0 = blockIdx.y * INK2_TILE_BN;
    int cnt = a.N;
    const int * lst = nullptr;
    if (experts) {
        const int slab = blockIdx.z;
        cnt = counts[slab];
        if (etail) {
            // one block per slab (grid.y = 1): with ecore, the only live block is the first half of the slab's last 64-column
            // window when that window holds 1 to 32 routed columns, so its start follows from the count
            c0 = (cnt / 64) * 64;
            if (c0 >= cnt || cnt - c0 > INK2_TILE_BN) {
                return;
            }
        } else {
            if (c0 >= cnt) {
                return;
            }
            // a 64-column block with more than INK2_TILE_BN routed columns is the routed core's (ink2_mul_mat_dense_core_kernel)
            if (ecore && cnt - (c0 / 64) * 64 > INK2_TILE_BN) {
                return;
            }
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
    if constexpr (FMT == INK2_NVFP4) {
        for (int j = tid; j < 256; j += blockDim.x) {
            lut[j] = ink2_nvfp4_byte(j);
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
    // compute role: 4 rows x 4 columns (REMAP: warp w takes columns 8 (w / 2) .. +7 and rows 64 (w % 2) .. +63)
    int tx = tid % 8, ty = tid / 8;
    if constexpr (REMAP) {
        tx = 2 * (tid / 64) + (tid & 1);
        ty = (tid / 32 % 2) * 16 + ((tid & 31) >> 1);
    }

    // Register stage: the codes of this thread's row and the activations of its column for one BK step, fetched a step
    // ahead so that their global latency runs under the FMAs of the step before (pw[2] holds the NVFP4 block scale index)
    uint32_t pw[4] = { 0u, 0u, 0u, 0u };
    float4 px = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const auto fetch = [&](int k0) {
        if (row_ok) {
            const int kq = k0 + dk; // a multiple of 16
            if constexpr (FMT <= INK2_RTR4) {
                const int wpr = row_bytes / 4;
                const uint32_t * words = (const uint32_t *) crow;
                // the 16 weights' windows lie in 3 words from the lowest bit position (that of column kq + 15)
                constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                                   FMT == INK2_RTR4 ? 4 : 3;
                const int w0i = ((K - 1 - (kq + 15)) * kb) >> 5;
                pw[0] = __ldg(words + w0i);
                pw[1] = w0i + 1 < wpr ? __ldg(words + w0i + 1) : 0u; // bits past the end read as zero
                pw[2] = w0i + 2 < wpr ? __ldg(words + w0i + 2) : 0u;
            } else if constexpr (FMT == INK2_NVFP4) {
                const uint2 c = __ldg((const uint2 *) (crow + kq / 2));
                pw[0] = c.x;
                pw[1] = c.y;
                pw[2] = __ldg(scales + (int64_t) (r0 + dr) * (K / 16) + kq / 16);
            } else if constexpr (FMT == INK2_LM8) {
                const uint4 c = __ldg((const uint4 *) (crow + kq));
                pw[0] = c.x;
                pw[1] = c.y;
                pw[2] = c.z;
                pw[3] = c.w;
            } else {
                const uint32_t * cp = (const uint32_t *) (crow + kq * 6 / 8);
                pw[0] = __ldg(cp);
                pw[1] = __ldg(cp + 1);
                pw[2] = __ldg(cp + 2);
            }
        }
        if (xsrc) {
            px = __ldg((const float4 *) (xsrc + k0 + xk));
        }
    };
    // Shared-memory stage of one BK step from the registers: the weight tile (table values, NVFP4: e2m1 x block scale)
    // and the activation tile
    const auto store = [&](int k0) {
        if (row_ok) {
            float * wdst = Ws + dk * (INK2_TILE_BM + 4) + dr;
            const int kq = k0 + dk; // a multiple of 16
            if constexpr (FMT <= INK2_RTR4) {
                // the decode GEMV's chunk decode (ink2.cuh): the chunk's 16 values from its three words, with constant
                // window offsets after one funnel shift. pw starts at the word w0i of the chunk's lowest bit, as the
                // decode expects
                float w[16];
                ink2_chunk_decode<FMT>(make_uint4(pw[0], pw[1], pw[2], 0u), tab, nullptr, K, kq, w);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    wdst[j * (INK2_TILE_BM + 4)] = w[j];
                }
            } else if constexpr (FMT == INK2_NVFP4) {
                // e2m1 from the shared byte table (two values a byte, as doubled magnitudes, see ink2_nvfp4_byte). The 0.5
                // of the doubled magnitude goes into the block scale (a power of two, so the products are the same)
                const float bs = tab[pw[2]] * 0.5f;
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    const float2 p = lut[((j < 8 ? pw[0] : pw[1]) >> ((j & 7) * 4)) & 0xFF];
                    wdst[j * (INK2_TILE_BM + 4)] = p.x * bs;
                    wdst[(j + 1) * (INK2_TILE_BM + 4)] = p.y * bs;
                }
            } else if constexpr (FMT == INK2_LM8) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    wdst[j * (INK2_TILE_BM + 4)] = tab[(pw[j / 4] >> ((j % 4) * 8)) & 0xFF];
                }
            } else {
                const uint64_t lo = (uint64_t) pw[0] | ((uint64_t) pw[1] << 32);
                const uint64_t hi = (uint64_t) pw[1] | ((uint64_t) pw[2] << 32);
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
        Xs[(xk + 0) * (INK2_TILE_BN + 4) + xc] = px.x;
        Xs[(xk + 1) * (INK2_TILE_BN + 4) + xc] = px.y;
        Xs[(xk + 2) * (INK2_TILE_BN + 4) + xc] = px.z;
        Xs[(xk + 3) * (INK2_TILE_BN + 4) + xc] = px.w;
    };

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    // one barrier closes each step's compute (the tile is free to overwrite) and one opens the next (the tile is complete)
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += INK2_TILE_BK) {
        store(k0);
        __syncthreads();
        if (k0 + INK2_TILE_BK < K) {
            fetch(k0 + INK2_TILE_BK);
        }
        // warp-uniform: the warp's columns are contiguous, so its first column tells whether any of them is routed
        if (!REMAP || s_o[8 * (tid / 64)] >= 0) {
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
        }
        __syncthreads();
    }

    // f4 (no row map, M_out % 4 == 0, y 16-byte aligned): the thread's four rows of a column are one float4 store
    if (f4 && r0 + ty * 4 + 3 < a.M) {
        float sc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sc[i] = FMT == INK2_NVFP4 ? outer : ink2_f16_to_f32(((const uint16_t *) scales)[r0 + ty * 4 + i]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int o = s_o[tx * 4 + j];
            if (o >= 0) {
                *(float4 *) (a.y + (int64_t) o * a.M_out + r0 + ty * 4) =
                    make_float4(acc[0][j] * sc[0], acc[1][j] * sc[1], acc[2][j] * sc[2], acc[3][j] * sc[3]);
            }
        }
        return;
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

// Dense LM8 prefill core (no routed experts): a 64 x 64 block of 128 threads, each thread an 8 x 4 register block, and
// BK = 16 steps. Each output keeps one FFMA chain over k ascending, as in ink2_mul_mat_tile_kernel, so the products
// are bitwise identical to it. Weight tile: row wr = tid % 64 decodes 8 codes at k = (tid / 64) * 8 (Ws[k][row]).
// Activation tile: column (tid / 4) + 32 i, 4 consecutive k at (tid % 4) * 4 (Xs[k][column]).
#define INK2_CORE_BM      64
#define INK2_CORE_BN      64
#define INK2_CORE_BK      16
#define INK2_CORE_THREADS 128

static __global__ void __launch_bounds__(INK2_CORE_THREADS)
ink2_mul_mat_lm8_core_kernel(const ink2_args a, const bool f4) {
    constexpr int LDW = INK2_CORE_BM + 4;
    constexpr int LDX = INK2_CORE_BN + 4;
    __shared__ float tab[256];
    __shared__ float Ws[INK2_CORE_BK * LDW];
    __shared__ float Xs[INK2_CORE_BK * LDX];

    const int tid = threadIdx.x;
    const int K = a.K;
    const int c0 = blockIdx.y * INK2_CORE_BN;
    const int r0 = blockIdx.x * INK2_CORE_BM;
    tab[tid]       = ((const float *) a.table)[tid];
    tab[tid + 128] = ((const float *) a.table)[tid + 128];
    __syncthreads();

    const int wr = tid % INK2_CORE_BM, wk = (tid / INK2_CORE_BM) * 8;
    const int row = r0 + wr;
    const bool row_ok = row < a.M;
    const uint8_t * crow = a.codes + (int64_t) row * K;
    const int xk = (tid % 4) * 4, xc = tid / 4;

    uint2 pw = make_uint2(0u, 0u);
    float4 px[2] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };
    const auto fetch = [&](int k0) {
        if (row_ok) {
            pw = __ldg((const uint2 *) (crow + k0 + wk));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = c0 + xc + 32 * i;
            px[i] = c < a.N ? __ldg((const float4 *) (a.x + (int64_t) c * K + k0 + xk)) :
                              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto store = [&]() {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t word = j < 4 ? pw.x : pw.y;
            Ws[(wk + j) * LDW + wr] = row_ok ? tab[(word >> ((j & 3) * 8)) & 0xFF] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = xc + 32 * i;
            Xs[(xk + 0) * LDX + c] = px[i].x;
            Xs[(xk + 1) * LDX + c] = px[i].y;
            Xs[(xk + 2) * LDX + c] = px[i].z;
            Xs[(xk + 3) * LDX + c] = px[i].w;
        }
    };

    // compute role: rows ty * 8 .. +7, columns tx * 4 .. +3
    const int tx = tid % 16, ty = tid / 16;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    fetch(0);
    for (int k0 = 0; k0 < K; k0 += INK2_CORE_BK) {
        store();
        __syncthreads();
        if (k0 + INK2_CORE_BK < K) {
            fetch(k0 + INK2_CORE_BK);
        }
#pragma unroll
        for (int kk = 0; kk < INK2_CORE_BK; ++kk) {
            const float4 w0 = *(const float4 *) (Ws + kk * LDW + ty * 8);
            const float4 w1 = *(const float4 *) (Ws + kk * LDW + ty * 8 + 4);
            const float4 x  = *(const float4 *) (Xs + kk * LDX + tx * 4);
            const float wv[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
            const float xv[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += wv[i] * xv[j];
                }
            }
        }
        __syncthreads();
    }

    // f4 (no row map, M_out % 4 == 0, y 16-byte aligned): each column's eight rows are two float4 stores
    if (f4 && r0 + ty * 8 + 7 < a.M) {
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sc[i] = ink2_f16_to_f32(((const uint16_t *) a.scales)[r0 + ty * 8 + i]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + tx * 4 + j;
            if (c < a.N) {
                float * dst = a.y + (int64_t) c * a.M_out + r0 + ty * 8;
                *(float4 *) dst       = make_float4(acc[0][j] * sc[0], acc[1][j] * sc[1], acc[2][j] * sc[2], acc[3][j] * sc[3]);
                *(float4 *) (dst + 4) = make_float4(acc[4][j] * sc[4], acc[5][j] * sc[5], acc[6][j] * sc[6], acc[7][j] * sc[7]);
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + ty * 8 + i;
        if (r >= a.M) {
            continue;
        }
        const float sc = ink2_f16_to_f32(((const uint16_t *) a.scales)[r]);
        const int row_o = a.row_map ? a.row_map[r] : r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + tx * 4 + j;
            if (c < a.N) {
                a.y[(int64_t) c * a.M_out + row_o] = acc[i][j] * sc;
            }
        }
    }
}

// Prefill core for the other formats (HT and RTR trellis, LM6, NVFP4): the LM8 core's 64 x 64 block and 8 x 4 register
// block, with the tile path's decode of 16 codes per thread. BK = 32: each thread decodes one row's 16 codes of one step
// (64 rows x 2 chunks = 128 threads). Each output keeps one FFMA chain over k ascending, as in ink2_mul_mat_tile_kernel,
// so the products are bitwise identical to it. NVFP4's block scale is in the weights; the others scale the sum by the
// row's f16 scale, and NVFP4 experts by their slab's outer scale.
// ROUTED (experts, one slab per z): the 64 columns are the slab's routed list [c0, c0 + 64), and the block runs only when
// more than INK2_TILE_BN of them are routed. ink2_mul_mat_tile_kernel (ecore) skips the 64-column blocks that do, so the
// two write disjoint outputs.
#define INK2_DCORE_BM      64
#define INK2_DCORE_BN      64
#define INK2_DCORE_BK      32
#define INK2_DCORE_THREADS 128

template <int FMT, bool ROUTED, bool TH>
static __global__ void __launch_bounds__(INK2_DCORE_THREADS)
ink2_mul_mat_dense_core_kernel(const ink2_args a, const int n_tab, const int row_bytes, const int * list,
                               const int * counts, const int cap, const bool f4) {
    // no row padding: the lane mappings below make the Ws and Xs accesses bank-conflict free without it
    constexpr int LDW = INK2_DCORE_BM;
    constexpr int LDX = INK2_DCORE_BN;
    extern __shared__ float smem[];
    // TH (trellis): the table sits in shared memory as its f16 bits (n_tab halves), widened on each read by
    // ink2_chunk_decode<FMT, true>; the widening is exact, so the decoded values are the f32 table's
    float * tab = smem;
    float * Ws  = smem + (TH ? n_tab / 2 : n_tab);          // [BK][BM]
    float * Xs  = Ws + INK2_DCORE_BK * LDW;                 // [BK][BN]
    float2 * lut = reinterpret_cast<float2 *>(Xs + INK2_DCORE_BK * LDX); // NVFP4 byte table (after Xs), 256 entries

    const int tid = threadIdx.x;
    const int K = a.K;
    const int r0 = blockIdx.x * INK2_DCORE_BM;
    int cnt = a.N;
    const int * lst = nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    if constexpr (ROUTED) {
        const int slab = blockIdx.z;
        cnt = counts[slab];
        // a window with at most INK2_TILE_BN routed columns is the tile path's: its block exits before the table load
        if (cnt - (int) blockIdx.y * INK2_DCORE_BN <= INK2_TILE_BN) {
            return;
        }
        lst = list + (int64_t) slab * cap;
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
        if constexpr (FMT == INK2_NVFP4) {
            outer = ((const float *) a.table)[slab];
        }
    }
    for (int j = tid; j < n_tab; j += INK2_DCORE_THREADS) {
        if constexpr (TH) {
            ((uint16_t *) tab)[j] = ((const uint16_t *) a.table)[j];
        } else if constexpr (FMT <= INK2_RTR4) {
            tab[j] = ink2_f16_to_f32(((const uint16_t *) a.table)[j]);
        } else if constexpr (FMT == INK2_NVFP4) {
            tab[j] = a.e4m3[j];
        } else {
            tab[j] = ((const float *) a.table)[j];
        }
    }
    if constexpr (FMT == INK2_NVFP4) {
        for (int j = tid; j < 256; j += INK2_DCORE_THREADS) {
            lut[j] = ink2_nvfp4_byte(j);
        }
    }
    __syncthreads();

    // one window per block: blockIdx.y
    {
        const int c0 = blockIdx.y * INK2_DCORE_BN;
        // decode role: row dr, 16 consecutive k at dk of the BK step
        const int dr = tid % INK2_DCORE_BM, dk = (tid / INK2_DCORE_BM) * 16;
        const bool row_ok = r0 + dr < a.M;
        const uint8_t * crow = codes + (int64_t) (r0 + dr) * row_bytes;
        // activation role: column xc, 16 consecutive k at xk (a routed column: the pair's token and slot). A warp's lanes take 32
        // consecutive columns at one xk, so the Xs stores hit 32 distinct banks (the old tid / 2 mapping put two rows on the same banks).
        const int xc = tid % INK2_DCORE_BN, xk = (tid / INK2_DCORE_BN) * 16;
        int xcol = -1;
        if (c0 + xc < cnt) {
            if constexpr (ROUTED) {
                const int i = lst[c0 + xc];
                xcol = (i / a.n_used) * a.n_xs + (a.n_xs > 1 ? i % a.n_used : 0);
            } else {
                xcol = c0 + xc;
            }
        }
        const float * xsrc = xcol >= 0 ? a.x + (int64_t) xcol * K : nullptr;
        // compute role: rows ty * 8 .. +7, columns tx * 4 .. +3
        const int tx = tid % 16, ty = tid / 16;

        // Register stage, fetched a step ahead (as in ink2_mul_mat_tile_kernel)
        uint32_t pw[4] = { 0u, 0u, 0u, 0u };
        float4 px[4] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                         make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };
        const auto fetch = [&](int k0) {
            if (row_ok) {
                const int kq = k0 + dk; // a multiple of 16
                if constexpr (FMT <= INK2_RTR4) {
                    const int wpr = row_bytes / 4;
                    const uint32_t * words = (const uint32_t *) crow;
                    constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                                       FMT == INK2_RTR4 ? 4 : 3;
                    const int w0i = ((K - 1 - (kq + 15)) * kb) >> 5;
                    pw[0] = __ldg(words + w0i);
                    pw[1] = w0i + 1 < wpr ? __ldg(words + w0i + 1) : 0u; // bits past the end read as zero
                    pw[2] = w0i + 2 < wpr ? __ldg(words + w0i + 2) : 0u;
                } else if constexpr (FMT == INK2_NVFP4) {
                    const uint2 c = __ldg((const uint2 *) (crow + kq / 2));
                    pw[0] = c.x;
                    pw[1] = c.y;
                    pw[2] = __ldg(scales + (int64_t) (r0 + dr) * (K / 16) + kq / 16);
                } else {
                    const uint32_t * cp = (const uint32_t *) (crow + kq * 6 / 8);
                    pw[0] = __ldg(cp);
                    pw[1] = __ldg(cp + 1);
                    pw[2] = __ldg(cp + 2);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                px[i] = xsrc ? __ldg((const float4 *) (xsrc + k0 + xk + 4 * i)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        };
        const auto store = [&](int k0) {
            const int kq = k0 + dk; // a multiple of 16
            if (row_ok) {
                float * wdst = Ws + dk * LDW + dr;
                if constexpr (FMT <= INK2_RTR4) {
                    float w[16];
                    ink2_chunk_decode<FMT, TH>(make_uint4(pw[0], pw[1], pw[2], 0u), tab, nullptr, K, kq, w);
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        wdst[j * LDW] = w[j];
                    }
                } else if constexpr (FMT == INK2_NVFP4) {
                    // e2m1 from the shared byte table (as in ink2_mul_mat_tile_kernel); the scale is read from the global table
                    const float bs = __ldg(a.e4m3 + pw[2]) * 0.5f;
#pragma unroll
                    for (int j = 0; j < 16; j += 2) {
                        const float2 p = lut[((j < 8 ? pw[0] : pw[1]) >> ((j & 7) * 4)) & 0xFF];
                        wdst[j * LDW] = p.x * bs;
                        wdst[(j + 1) * LDW] = p.y * bs;
                    }
                } else {
                    const uint64_t lo = (uint64_t) pw[0] | ((uint64_t) pw[1] << 32);
                    const uint64_t hi = (uint64_t) pw[1] | ((uint64_t) pw[2] << 32);
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int b = 6 * j;
                        wdst[j * LDW] = tab[(b < 32 ? lo >> b : hi >> (b - 32)) & 63u];
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    Ws[(dk + j) * LDW + dr] = 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                Xs[(xk + 4 * i + 0) * LDX + xc] = px[i].x;
                Xs[(xk + 4 * i + 1) * LDX + xc] = px[i].y;
                Xs[(xk + 4 * i + 2) * LDX + xc] = px[i].z;
                Xs[(xk + 4 * i + 3) * LDX + xc] = px[i].w;
            }
        };

        float acc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = 0.0f;
            }
        }

        fetch(0);
        for (int k0 = 0; k0 < K; k0 += INK2_DCORE_BK) {
            store(k0);
            __syncthreads();
            if (k0 + INK2_DCORE_BK < K) {
                fetch(k0 + INK2_DCORE_BK);
            }
#pragma unroll 8
            for (int kk = 0; kk < INK2_DCORE_BK; ++kk) {
                const float4 w0 = *(const float4 *) (Ws + kk * LDW + ty * 8);
                const float4 w1 = *(const float4 *) (Ws + kk * LDW + ty * 8 + 4);
                const float4 x  = *(const float4 *) (Xs + kk * LDX + tx * 4);
                const float wv[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
                const float xv[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[i][j] += wv[i] * xv[j];
                    }
                }
            }
            __syncthreads();
        }

        // f4 (as in ink2_mul_mat_lm8_core_kernel): each column's eight rows are two float4 stores
        if (f4 && r0 + ty * 8 + 7 < a.M) {
            float sc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sc[i] = outer;
                if constexpr (FMT != INK2_NVFP4) {
                    sc[i] = ink2_f16_to_f32(((const uint16_t *) scales)[r0 + ty * 8 + i]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + tx * 4 + j;
                if (c < cnt) {
                    const int o = ROUTED ? lst[c] : c;
                    float * dst = a.y + (int64_t) o * a.M_out + r0 + ty * 8;
                    *(float4 *) dst       = make_float4(acc[0][j] * sc[0], acc[1][j] * sc[1], acc[2][j] * sc[2], acc[3][j] * sc[3]);
                    *(float4 *) (dst + 4) = make_float4(acc[4][j] * sc[4], acc[5][j] * sc[5], acc[6][j] * sc[6], acc[7][j] * sc[7]);
                }
            }
            return;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = r0 + ty * 8 + i;
            if (r >= a.M) {
                continue;
            }
            float sc = outer;
            if constexpr (FMT != INK2_NVFP4) {
                sc = ink2_f16_to_f32(((const uint16_t *) scales)[r]);
            }
            const int row_o = a.row_map ? a.row_map[r] : r;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + tx * 4 + j;
                if (c < cnt) {
                    const int o = ROUTED ? lst[c] : c;
                    a.y[(int64_t) o * a.M_out + row_o] = acc[i][j] * sc;
                }
            }
        }
    }
}

// NVFP4 prefill core with an fp16 chain (dense and routed, the same launches as the dense core): the same 64 x 64 block, 8 x 4
// register block and BK = 32 steps, but each 16-k chunk accumulates in fp16 and the chunk's sum is scaled in f32 by the chunk's
// E4M3 block scale after the chain. The weights are the e2m1 values (at most 6 in magnitude, exact in fp16) and the activations
// are rounded to fp16, so no product carries the block scale (folded in, the products reached 2688 |x|). Rows pair up in half2
// (rows 2p and 2p + 1 of a thread's 8); each activation goes to shared memory as half2 (x, x), so one HFMA2 does two rows of
// one column. GGML_INK2_NVFP4_F32 (dev): the f32 dense core.
template <bool ROUTED>
static __global__ void __launch_bounds__(INK2_DCORE_THREADS)
ink2_mul_mat_nvfp4_h2_core_kernel(const ink2_args a, const int row_bytes, const int * list, const int * counts,
                                  const int cap, const bool f4) {
    constexpr int LDW = INK2_DCORE_BM;
    constexpr int LDX = INK2_DCORE_BN;
    extern __shared__ float smem[];
    __half  * Ws  = reinterpret_cast<__half *>(smem);                          // [BK][BM] e2m1 values
    __half2 * Xd  = reinterpret_cast<__half2 *>(Ws + INK2_DCORE_BK * LDW);     // [BK][BN] (x, x)
    float   * Sc  = reinterpret_cast<float *>(Xd + INK2_DCORE_BK * LDX);       // [2][BM] the step's two chunks' block scales
    float2  * lut = reinterpret_cast<float2 *>(Sc + 2 * LDW);                  // NVFP4 byte table, 256 entries

    const int tid = threadIdx.x;
    const int K = a.K;
    const int r0 = blockIdx.x * INK2_DCORE_BM;
    int cnt = a.N;
    const int * lst = nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    if constexpr (ROUTED) {
        const int slab = blockIdx.z;
        cnt = counts[slab];
        // a window with at most INK2_TILE_BN routed columns is the tile path's: its block exits before the table load
        if (cnt - (int) blockIdx.y * INK2_DCORE_BN <= INK2_TILE_BN) {
            return;
        }
        lst = list + (int64_t) slab * cap;
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
        outer = ((const float *) a.table)[slab];
    }
    for (int j = tid; j < 256; j += INK2_DCORE_THREADS) {
        lut[j] = ink2_nvfp4_byte(j);
    }
    __syncthreads();

    const int c0 = blockIdx.y * INK2_DCORE_BN;
    // decode role: row dr, 16 consecutive k at dk of the BK step (chunk dc = dk / 16)
    const int dr = tid % INK2_DCORE_BM, dc = tid / INK2_DCORE_BM, dk = dc * 16;
    const bool row_ok = r0 + dr < a.M;
    const uint8_t * crow = codes + (int64_t) (r0 + dr) * row_bytes;
    // activation role: column xc, 16 consecutive k at xk
    const int xc = tid % INK2_DCORE_BN, xk = (tid / INK2_DCORE_BN) * 16;
    int xcol = -1;
    if (c0 + xc < cnt) {
        if constexpr (ROUTED) {
            const int i = lst[c0 + xc];
            xcol = (i / a.n_used) * a.n_xs + (a.n_xs > 1 ? i % a.n_used : 0);
        } else {
            xcol = c0 + xc;
        }
    }
    const float * xsrc = xcol >= 0 ? a.x + (int64_t) xcol * K : nullptr;
    // compute role: rows ty * 8 .. +7, columns tx * 4 .. +3
    const int tx = tid % 16, ty = tid / 16;

    // Register stage, fetched a step ahead (as in ink2_mul_mat_dense_core_kernel)
    uint32_t pw[3] = { 0u, 0u, 0u };
    float4 px[4] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                     make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };
    const auto fetch = [&](int k0) {
        if (row_ok) {
            const int kq = k0 + dk; // a multiple of 16
            const uint2 c = __ldg((const uint2 *) (crow + kq / 2));
            pw[0] = c.x;
            pw[1] = c.y;
            pw[2] = __ldg(scales + (int64_t) (r0 + dr) * (K / 16) + kq / 16);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            px[i] = xsrc ? __ldg((const float4 *) (xsrc + k0 + xk + 4 * i)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto store = [&]() {
        if (row_ok) {
            __half * wdst = Ws + dk * LDW + dr;
            Sc[dc * LDW + dr] = __ldg(a.e4m3 + pw[2]);
#pragma unroll
            for (int j = 0; j < 16; j += 2) {
                // the LUT holds doubled magnitudes: 0.5 makes the e2m1 values (exact in fp16)
                const float2 p = lut[((j < 8 ? pw[0] : pw[1]) >> ((j & 7) * 4)) & 0xFF];
                wdst[j * LDW]       = __float2half_rn(p.x * 0.5f);
                wdst[(j + 1) * LDW] = __float2half_rn(p.y * 0.5f);
            }
        } else {
            Sc[dc * LDW + dr] = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                Ws[(dk + j) * LDW + dr] = __float2half_rn(0.0f);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Xd[(xk + 4 * i + 0) * LDX + xc] = __float2half2_rn(px[i].x);
            Xd[(xk + 4 * i + 1) * LDX + xc] = __float2half2_rn(px[i].y);
            Xd[(xk + 4 * i + 2) * LDX + xc] = __float2half2_rn(px[i].z);
            Xd[(xk + 4 * i + 3) * LDX + xc] = __float2half2_rn(px[i].w);
        }
    };

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    fetch(0);
    for (int k0 = 0; k0 < K; k0 += INK2_DCORE_BK) {
        store();
        __syncthreads();
        if (k0 + INK2_DCORE_BK < K) {
            fetch(k0 + INK2_DCORE_BK);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            __half2 h[4][4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    h[p][j] = __float2half2_rn(0.0f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int r = c * 16 + kk;
                const uint4 wq = *(const uint4 *) (Ws + r * LDW + ty * 8);
                const uint4 xq = *(const uint4 *) (Xd + r * LDX + tx * 4);
                const __half2 * wv = reinterpret_cast<const __half2 *>(&wq);
                const __half2 * xv = reinterpret_cast<const __half2 *>(&xq);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        h[p][j] = __hfma2(wv[p], xv[j], h[p][j]);
                    }
                }
            }
            const float4 s0 = *(const float4 *) (Sc + c * LDW + ty * 8);
            const float4 s1 = *(const float4 *) (Sc + c * LDW + ty * 8 + 4);
            const float sv[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(h[p][j]);
                    acc[2 * p][j]     += sv[2 * p] * f.x;
                    acc[2 * p + 1][j] += sv[2 * p + 1] * f.y;
                }
            }
        }
        __syncthreads();
    }

    // f4 (as in ink2_mul_mat_lm8_core_kernel): each column's eight rows are two float4 stores
    if (f4 && r0 + ty * 8 + 7 < a.M) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + tx * 4 + j;
            if (c < cnt) {
                const int o = ROUTED ? lst[c] : c;
                float * dst = a.y + (int64_t) o * a.M_out + r0 + ty * 8;
                *(float4 *) dst       = make_float4(acc[0][j] * outer, acc[1][j] * outer, acc[2][j] * outer, acc[3][j] * outer);
                *(float4 *) (dst + 4) = make_float4(acc[4][j] * outer, acc[5][j] * outer, acc[6][j] * outer, acc[7][j] * outer);
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + ty * 8 + i;
        if (r >= a.M) {
            continue;
        }
        const int row_o = a.row_map ? a.row_map[r] : r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + tx * 4 + j;
            if (c < cnt) {
                const int o = ROUTED ? lst[c] : c;
                a.y[(int64_t) o * a.M_out + row_o] = acc[i][j] * outer;
            }
        }
    }
}

// NVFP4 prefill core with an 8 x 8 register block: a 128 x 64 block on 128 threads (a 16 x 8 grid), each thread 8 rows x 8
// columns. Its arithmetic is that of ink2_mul_mat_nvfp4_h2_core_kernel: the same e2m1 values, the same fp16 chain over each
// 16-k chunk (rows in pairs, one HFMA2 per row pair and column) and the same f32 fold by the chunk's block scale. Each output
// keeps its own ascending-k chain, so the products are bitwise those of the 64 x 64 core; only the thread that computes an
// output changes. The routed column windows are the 64 x 64 core's. Each step stages NC chunks of 16 k.
#define INK2_H8_BM      128
#define INK2_H8_BN      64
#define INK2_H8_THREADS 128
#define INK2_H8_NC      1

template <bool ROUTED, int NC>
static __global__ void __launch_bounds__(INK2_H8_THREADS)
ink2_mul_mat_nvfp4_h8_core_kernel(const ink2_args a, const int row_bytes, const int * list, const int * counts,
                                  const int cap, const bool f4) {
    constexpr int BK  = 16 * NC;
    constexpr int LDW = INK2_H8_BM;
    constexpr int LDX = INK2_H8_BN;
    extern __shared__ float smem[];
    __half  * Ws  = reinterpret_cast<__half *>(smem);                     // [BK][BM] e2m1 values
    __half  * Xd  = Ws + BK * LDW;                                        // [BK][BN] x (each broadcast to a pair at use)
    float   * Sc  = reinterpret_cast<float *>(Xd + BK * LDX);              // [NC][BM] the step's chunks' block scales
    __half2 * lut = reinterpret_cast<__half2 *>(Sc + NC * LDW);            // NVFP4 byte table (halved, as f16 pairs), 256 entries

    const int tid = threadIdx.x;
    const int K = a.K;
    const int r0 = blockIdx.x * INK2_H8_BM;
    const int c0 = blockIdx.y * INK2_H8_BN;
    int cnt = a.N;
    const int * lst = nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    float outer = 1.0f;
    if constexpr (ROUTED) {
        const int slab = blockIdx.z;
        cnt = counts[slab];
        // a window with at most INK2_TILE_BN routed columns is the tile path's: its block exits before the table load
        if (cnt - c0 <= INK2_TILE_BN) {
            return;
        }
        lst = list + (int64_t) slab * cap;
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
        outer = ((const float *) a.table)[slab];
    }
    for (int j = tid; j < 256; j += INK2_H8_THREADS) {
        // the e2m1 values are exact in f16 once halved (the store's 0.5), so the table holds them as f16 pairs
        const float2 v = ink2_nvfp4_byte(j);
        lut[j] = __floats2half2_rn(v.x * 0.5f, v.y * 0.5f);
    }
    __syncthreads();

    // decode role: block row tid, the step's BK k
    const bool row_ok = r0 + tid < a.M;
    const uint8_t * crow = codes + (int64_t) (r0 + tid) * row_bytes;
    const uint8_t * srow = scales + (int64_t) (r0 + tid) * (K / 16);
    // activation role: column xc, 8 * NC consecutive k at xk
    const int xc = tid % INK2_H8_BN, xk = (tid / INK2_H8_BN) * (BK / 2);
    int xcol = -1;
    if (c0 + xc < cnt) {
        if constexpr (ROUTED) {
            const int i = lst[c0 + xc];
            xcol = (i / a.n_used) * a.n_xs + (a.n_xs > 1 ? i % a.n_used : 0);
        } else {
            xcol = c0 + xc;
        }
    }
    const float * xsrc = xcol >= 0 ? a.x + (int64_t) xcol * K : nullptr;
    // compute role: rows tx * 8 .. +7, columns ty * 8 .. +7
    const int tx = tid % 16, ty = tid / 16;

    // register stage, fetched a step ahead (as in ink2_mul_mat_nvfp4_h2_core_kernel)
    uint32_t pw[2 * NC] = {};
    uint32_t ps[NC] = {};
    float4 px[2 * NC] = {};
    const auto fetch = [&](int k0) {
        if (row_ok) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint2 w = __ldg((const uint2 *) (crow + (k0 + 16 * c) / 2));
                pw[2 * c]     = w.x;
                pw[2 * c + 1] = w.y;
                ps[c] = __ldg(srow + (k0 + 16 * c) / 16);
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * NC; ++i) {
            px[i] = xsrc ? __ldg((const float4 *) (xsrc + k0 + xk + 4 * i)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto store = [&]() {
        if (row_ok) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Sc[c * LDW + tid] = __ldg(a.e4m3 + ps[c]);
                __half * wdst = Ws + (16 * c) * LDW + tid;
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    // byte b of the chunk's 8 bytes holds k = 2b (low nibble) and 2b + 1 (high nibble); the table holds the
                    // e2m1 values (the doubled magnitudes times 0.5, exact in fp16)
                    const __half2 p = lut[(pw[2 * c + (b >> 2)] >> ((b & 3) * 8)) & 0xFF];
                    wdst[(2 * b) * LDW]     = __low2half(p);
                    wdst[(2 * b + 1) * LDW] = __high2half(p);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                Sc[c * LDW + tid] = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    Ws[(16 * c + j) * LDW + tid] = __float2half_rn(0.0f);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2 * NC; ++i) {
            Xd[(xk + 4 * i + 0) * LDX + xc] = __float2half_rn(px[i].x);
            Xd[(xk + 4 * i + 1) * LDX + xc] = __float2half_rn(px[i].y);
            Xd[(xk + 4 * i + 2) * LDX + xc] = __float2half_rn(px[i].z);
            Xd[(xk + 4 * i + 3) * LDX + xc] = __float2half_rn(px[i].w);
        }
    };

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    fetch(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        store();
        __syncthreads();
        if (k0 + BK < K) {
            fetch(k0 + BK);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            __half2 h[4][8];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h[p][j] = __float2half2_rn(0.0f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int r = c * 16 + kk;
                const uint4 wq = *(const uint4 *) (Ws + r * LDW + tx * 8);
                const uint4 xq = *(const uint4 *) (Xd + r * LDX + ty * 8);
                const __half2 * wv = reinterpret_cast<const __half2 *>(&wq);
                const __half * xh = reinterpret_cast<const __half *>(&xq);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        h[p][j] = __hfma2(wv[p], __half2half2(xh[j]), h[p][j]);
                    }
                }
            }
            const float4 s0 = *(const float4 *) (Sc + c * LDW + tx * 8);
            const float4 s1 = *(const float4 *) (Sc + c * LDW + tx * 8 + 4);
            const float sv[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f = __half22float2(h[p][j]);
                    acc[2 * p][j]     += sv[2 * p] * f.x;
                    acc[2 * p + 1][j] += sv[2 * p + 1] * f.y;
                }
            }
        }
        __syncthreads();
    }

    // f4 (as in ink2_mul_mat_nvfp4_h2_core_kernel): each column's eight rows are two float4 stores
    if (f4 && r0 + tx * 8 + 7 < a.M) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = c0 + ty * 8 + j;
            if (c < cnt) {
                const int o = ROUTED ? lst[c] : c;
                float * dst = a.y + (int64_t) o * a.M_out + r0 + tx * 8;
                *(float4 *) dst       = make_float4(acc[0][j] * outer, acc[1][j] * outer, acc[2][j] * outer, acc[3][j] * outer);
                *(float4 *) (dst + 4) = make_float4(acc[4][j] * outer, acc[5][j] * outer, acc[6][j] * outer, acc[7][j] * outer);
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + tx * 8 + i;
        if (r >= a.M) {
            continue;
        }
        const int row_o = a.row_map ? a.row_map[r] : r;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = c0 + ty * 8 + j;
            if (c < cnt) {
                const int o = ROUTED ? lst[c] : c;
                a.y[(int64_t) o * a.M_out + row_o] = acc[i][j] * outer;
            }
        }
    }
}

// The chunk's 16 table entries as f16 bits (the h2 core's table): the windows and indices of ink2_chunk_decode<FMT, true>, with no
// widen to f32 and narrow back to f16, which is exact for every finite f16 entry, so the core's weights are the same halves.
template <int FMT>
static __device__ __forceinline__ void ink2_chunk_bits_th(const uint4 raw, const uint16_t * tab, int K, int kq, uint16_t * bits) {
    static_assert(FMT <= INK2_RTR4, "trellis formats only");
    constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                       FMT == INK2_RTR4 ? 4 : 3;
    constexpr int g  = FMT == INK2_HT1 || FMT == INK2_HT2 ? 4 : FMT == INK2_HT3 ? 2 : 1;
    constexpr int l2 = FMT == INK2_HT1 || FMT == INK2_HT2 ? 9 : FMT == INK2_HT3 ? 10 : 12;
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
        if constexpr (FMT <= INK2_HT3) {
            idx = (uint32_t) (idx * 0x9E3779B1u) >> (32 - l2);
        }
        if constexpr (g == 4) {
            const uint2 h = ((const uint2 *) tab)[idx];
            bits[j + 0] = static_cast<uint16_t>(h.x & 0xFFFFu);
            bits[j + 1] = static_cast<uint16_t>(h.x >> 16);
            bits[j + 2] = static_cast<uint16_t>(h.y & 0xFFFFu);
            bits[j + 3] = static_cast<uint16_t>(h.y >> 16);
        } else if constexpr (g == 2) {
            const uint32_t h = ((const uint32_t *) tab)[idx];
            bits[j + 0] = static_cast<uint16_t>(h & 0xFFFFu);
            bits[j + 1] = static_cast<uint16_t>(h >> 16);
        } else {
            bits[j] = tab[idx];
        }
    }
}

// Trellis prefill core with an fp16 chain (HT1-RTR4, the dense and routed launches of the dense core): the same 64 x 64 block,
// 8 x 4 register block and BK = 32 steps, but each 16-k chunk accumulates in fp16 (HFMA2, rows paired in half2 as in
// ink2_mul_mat_nvfp4_h2_core_kernel) and the chunk's sum joins the f32 accumulator. The table holds f16 values, so the weights
// are exact in fp16; the activations are rounded to fp16. The row's f16 scale is applied in the epilogue, as in the f32 core.
// The f4 epilogue is the dense core's. GGML_INK2_TRELLIS_F32 (dev): the f32 dense core.
template <int FMT, bool ROUTED>
static __global__ void __launch_bounds__(INK2_DCORE_THREADS)
ink2_mul_mat_trellis_h2_core_kernel(const ink2_args a, const int n_tab, const int row_bytes, const int * list,
                                    const int * counts, const int cap, const bool f4) {
    constexpr int LDW = INK2_DCORE_BM;
    constexpr int LDX = INK2_DCORE_BN;
    extern __shared__ float smem[];
    // the table as f16 bits (n_tab halves), then Ws [BK][BM] halves and Xd [BK][BN] halves (each x is broadcast to a pair at use)
    float  * tab = smem;
    __half * Ws  = reinterpret_cast<__half *>(smem + n_tab / 2);
    __half * Xd  = Ws + INK2_DCORE_BK * LDW;

    const int tid = threadIdx.x;
    const int K = a.K;
    const int r0 = blockIdx.x * INK2_DCORE_BM;
    int cnt = a.N;
    const int * lst = nullptr;
    const uint8_t * codes  = a.codes;
    const uint8_t * scales = a.scales;
    if constexpr (ROUTED) {
        const int slab = blockIdx.z;
        cnt = counts[slab];
        // a window with at most INK2_TILE_BN routed columns is the tile path's: its block exits before the table load
        if (cnt - (int) blockIdx.y * INK2_DCORE_BN <= INK2_TILE_BN) {
            return;
        }
        lst = list + (int64_t) slab * cap;
        codes  += slab * a.codes_nb_e;
        scales += slab * a.scales_nb_e;
    }
    for (int j = tid; j < n_tab; j += INK2_DCORE_THREADS) {
        ((uint16_t *) tab)[j] = ((const uint16_t *) a.table)[j];
    }
    __syncthreads();

    const int c0 = blockIdx.y * INK2_DCORE_BN;
    // decode role: row dr, 16 consecutive k at dk of the BK step (chunk dc = dk / 16)
    const int dr = tid % INK2_DCORE_BM, dc = tid / INK2_DCORE_BM, dk = dc * 16;
    const bool row_ok = r0 + dr < a.M;
    const uint8_t * crow = codes + (int64_t) (r0 + dr) * row_bytes;
    // activation role: column xc, 16 consecutive k at xk
    const int xc = tid % INK2_DCORE_BN, xk = (tid / INK2_DCORE_BN) * 16;
    int xcol = -1;
    if (c0 + xc < cnt) {
        if constexpr (ROUTED) {
            const int i = lst[c0 + xc];
            xcol = (i / a.n_used) * a.n_xs + (a.n_xs > 1 ? i % a.n_used : 0);
        } else {
            xcol = c0 + xc;
        }
    }
    const float * xsrc = xcol >= 0 ? a.x + (int64_t) xcol * K : nullptr;
    // compute role: rows ty * 8 .. +7, columns tx * 4 .. +3
    const int tx = tid % 16, ty = tid / 16;

    // Register stage, fetched a step ahead (as in ink2_mul_mat_dense_core_kernel)
    uint32_t pw[3] = { 0u, 0u, 0u };
    float4 px[4] = { make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                     make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(0.0f, 0.0f, 0.0f, 0.0f) };
    const auto fetch = [&](int k0) {
        if (row_ok) {
            const int kq = k0 + dk; // a multiple of 16
            constexpr int kb = FMT == INK2_HT1 || FMT == INK2_RTR1 ? 1 : FMT == INK2_HT2 || FMT == INK2_RTR2 ? 2 :
                               FMT == INK2_RTR4 ? 4 : 3;
            const int wpr = row_bytes / 4;
            const uint32_t * words = (const uint32_t *) crow;
            const int w0i = ((K - 1 - (kq + 15)) * kb) >> 5;
            pw[0] = __ldg(words + w0i);
            pw[1] = w0i + 1 < wpr ? __ldg(words + w0i + 1) : 0u; // bits past the end read as zero
            pw[2] = w0i + 2 < wpr ? __ldg(words + w0i + 2) : 0u;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            px[i] = xsrc ? __ldg((const float4 *) (xsrc + k0 + xk + 4 * i)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto store = [&](int k0) {
        const int kq = k0 + dk; // a multiple of 16
        if (row_ok) {
            __half * wdst = Ws + dk * LDW + dr;
            uint16_t w[16];
            ink2_chunk_bits_th<FMT>(make_uint4(pw[0], pw[1], pw[2], 0u), (const uint16_t *) tab, K, kq, w);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                wdst[j * LDW] = __ushort_as_half(w[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                Ws[(dk + j) * LDW + dr] = __float2half_rn(0.0f);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Xd[(xk + 4 * i + 0) * LDX + xc] = __float2half_rn(px[i].x);
            Xd[(xk + 4 * i + 1) * LDX + xc] = __float2half_rn(px[i].y);
            Xd[(xk + 4 * i + 2) * LDX + xc] = __float2half_rn(px[i].z);
            Xd[(xk + 4 * i + 3) * LDX + xc] = __float2half_rn(px[i].w);
        }
    };

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    fetch(0);
    for (int k0 = 0; k0 < K; k0 += INK2_DCORE_BK) {
        store(k0);
        __syncthreads();
        if (k0 + INK2_DCORE_BK < K) {
            fetch(k0 + INK2_DCORE_BK);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            __half2 h[4][4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    h[p][j] = __float2half2_rn(0.0f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int r = c * 16 + kk;
                const uint4 wq = *(const uint4 *) (Ws + r * LDW + ty * 8);
                const uint2 xq = *(const uint2 *) (Xd + r * LDX + tx * 4);
                const __half2 * wv = reinterpret_cast<const __half2 *>(&wq);
                const __half * xh = reinterpret_cast<const __half *>(&xq);
                const __half2 xv[4] = { __half2half2(xh[0]), __half2half2(xh[1]), __half2half2(xh[2]), __half2half2(xh[3]) };
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        h[p][j] = __hfma2(wv[p], xv[j], h[p][j]);
                    }
                }
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(h[p][j]);
                    acc[2 * p][j]     += f.x;
                    acc[2 * p + 1][j] += f.y;
                }
            }
        }
        __syncthreads();
    }

    // f4 (as in ink2_mul_mat_dense_core_kernel): each column's eight rows are two float4 stores
    if (f4 && r0 + ty * 8 + 7 < a.M) {
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sc[i] = ink2_f16_to_f32(((const uint16_t *) scales)[r0 + ty * 8 + i]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + tx * 4 + j;
            if (c < cnt) {
                const int o = ROUTED ? lst[c] : c;
                float * dst = a.y + (int64_t) o * a.M_out + r0 + ty * 8;
                *(float4 *) dst       = make_float4(acc[0][j] * sc[0], acc[1][j] * sc[1], acc[2][j] * sc[2], acc[3][j] * sc[3]);
                *(float4 *) (dst + 4) = make_float4(acc[4][j] * sc[4], acc[5][j] * sc[5], acc[6][j] * sc[6], acc[7][j] * sc[7]);
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + ty * 8 + i;
        if (r >= a.M) {
            continue;
        }
        const float sc = ink2_f16_to_f32(((const uint16_t *) scales)[r]);
        const int row_o = a.row_map ? a.row_map[r] : r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + tx * 4 + j;
            if (c < cnt) {
                const int o = ROUTED ? lst[c] : c;
                a.y[(int64_t) o * a.M_out + row_o] = acc[i][j] * sc;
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
    static const bool no_core = getenv("GGML_INK2_NO_LM8CORE") != nullptr;
    static const bool no_dcore = getenv("GGML_INK2_NO_DCORE") != nullptr;
    static const bool no_ecore = getenv("GGML_INK2_NO_ECORE") != nullptr;
    // dev arm: the f32 NVFP4 core (ink2_mul_mat_dense_core_kernel) in place of the fp16 chain
    static const bool no_nvf32 = getenv("GGML_INK2_NVFP4_F32") != nullptr;
    // the core reads NVFP4 scales from the global e4m3 table, so its block needs no table in shared memory
    const int n_core = FMT == INK2_NVFP4 ? 0 : n_tab;
    // the trellis tables go to shared memory as f16 bits (2 bytes an entry); GGML_INK2_NO_DCORE_TH keeps the f32 table (dev arm)
    static const bool no_dcore_th = getenv("GGML_INK2_NO_DCORE_TH") != nullptr;
    const bool core_th = FMT <= INK2_RTR4 && !no_dcore_th;
    const size_t dsmem = (size_t) n_core * (core_th ? 2 : 4) +
                         (size_t) (INK2_DCORE_BK * INK2_DCORE_BM + INK2_DCORE_BK * INK2_DCORE_BN) * sizeof(float) +
                         (FMT == INK2_NVFP4 ? 256 * sizeof(float2) : 0);
    const bool core_fits = n_core % 4 == 0 && dsmem <= 48 * 1024;
    // the fp16 chain on the trellis formats HT1-RTR4 (ink2_mul_mat_trellis_h2_core_kernel: the f16 table, Ws as halves, Xd as
    // (x, x) pairs). GGML_INK2_TRELLIS_H2_MASK (dev): bit f puts format f on the chain (7 = HT only, 0 = none); the default
    // is all seven. GGML_INK2_TRELLIS_F32 (dev): the f32 dense core for every trellis format
    static const int trh2_mask = getenv("GGML_INK2_TRELLIS_H2_MASK") ? atoi(getenv("GGML_INK2_TRELLIS_H2_MASK")) : 127;
    static const bool no_trf32 = getenv("GGML_INK2_TRELLIS_F32") != nullptr;
    const bool ht_h2 = FMT <= INK2_RTR4 && ((trh2_mask >> FMT) & 1) && core_th && n_core % 8 == 0 && !no_trf32;
    const size_t dsmem_h2 = (size_t) n_core * 2 + (size_t) INK2_DCORE_BK * (INK2_DCORE_BM * 2 + INK2_DCORE_BN * 2);
    // float4 output stores in the epilogues (the kernels check the rows): on by default, GGML_INK2_NO_F4_EPI (dev arm) keeps
    // the scalar stores. A row map (the head's) keeps them scalar; y must be 16-byte aligned with a multiple-of-4 stride
    static const bool no_f4 = getenv("GGML_INK2_NO_F4_EPI") != nullptr;
    const bool f4 = !no_f4 && !a.row_map && a.M_out % 4 == 0 && (uintptr_t) a.y % 16 == 0;
    // NVFP4 on the 8 x 8 core (128 x 64 blocks): the default; GGML_INK2_NVFP4_H2_64 (dev arm) keeps the 8 x 4 core
    static const bool no_h8 = getenv("GGML_INK2_NVFP4_H2_64") != nullptr;
    const bool h8 = FMT == INK2_NVFP4 && !no_h8 && !no_nvf32;
    const size_t dsmem8 = (size_t) (16 * INK2_H8_NC * INK2_H8_BM * sizeof(__half) + 16 * INK2_H8_NC * INK2_H8_BN * sizeof(__half) +
                                    INK2_H8_NC * INK2_H8_BM * sizeof(float) + 256 * sizeof(__half2));
    if constexpr (FMT == INK2_LM8) {
        if (!a.ids && !no_core) {
            const dim3 grid((a.M + INK2_CORE_BM - 1) / INK2_CORE_BM, (a.N + INK2_CORE_BN - 1) / INK2_CORE_BN, 1);
            ink2_mul_mat_lm8_core_kernel<<<grid, INK2_CORE_THREADS, 0, stream>>>(a, f4);
            return true;
        }
    } else {
        if (!a.ids && !no_dcore && core_fits) {
            const dim3 grid((a.M + INK2_DCORE_BM - 1) / INK2_DCORE_BM, (a.N + INK2_DCORE_BN - 1) / INK2_DCORE_BN, 1);
            if constexpr (FMT == INK2_NVFP4) {
                if (h8) {
                    const dim3 g8((a.M + INK2_H8_BM - 1) / INK2_H8_BM, (a.N + INK2_H8_BN - 1) / INK2_H8_BN, 1);
                    ink2_mul_mat_nvfp4_h8_core_kernel<false, INK2_H8_NC><<<g8, INK2_H8_THREADS, dsmem8, stream>>>(
                        a, row_bytes, nullptr, nullptr, 0, f4);
                    return true;
                }
                if (!no_nvf32) {
                    ink2_mul_mat_nvfp4_h2_core_kernel<false><<<grid, INK2_DCORE_THREADS, dsmem, stream>>>(
                        a, row_bytes, nullptr, nullptr, 0, f4);
                    return true;
                }
            }
            if constexpr (FMT <= INK2_RTR4) {
                if (ht_h2) {
                    ink2_mul_mat_trellis_h2_core_kernel<FMT, false><<<grid, INK2_DCORE_THREADS, dsmem_h2, stream>>>(
                        a, n_core, row_bytes, nullptr, nullptr, 0, f4);
                    return true;
                }
            }
            if (core_th) {
                ink2_mul_mat_dense_core_kernel<FMT, false, true><<<grid, INK2_DCORE_THREADS, dsmem, stream>>>(
                    a, n_core, row_bytes, nullptr, nullptr, 0, f4);
            } else {
                ink2_mul_mat_dense_core_kernel<FMT, false, false><<<grid, INK2_DCORE_THREADS, dsmem, stream>>>(
                    a, n_core, row_bytes, nullptr, nullptr, 0, f4);
            }
            return true;
        }
    }
    const size_t smem = (size_t) (n_tab + INK2_TILE_BK * (INK2_TILE_BM + 4) + INK2_TILE_BK * (INK2_TILE_BN + 4)) *
                            sizeof(float) +
                        (FMT == INK2_NVFP4 ? 256 * sizeof(float2) : 0);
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
    // routed blocks of more than INK2_TILE_BN columns run in the 64 x 64 core; the tile below skips exactly those.
    // A token takes each expert at most once, so a slab holds at most N columns: with N <= INK2_TILE_BN (decode) there is
    // no such block and the launch is skipped
    const bool ecore = a.ids && !no_ecore && core_fits && FMT != INK2_LM8 && a.N > INK2_TILE_BN;
    // ETAIL: with ecore, the tile kernel launches one block per slab and finds its column block from the count (dev: GGML_INK2_NO_ETAIL)
    static const bool no_etail = getenv("GGML_INK2_NO_ETAIL") != nullptr;
    const bool etail = ecore && !no_etail;
    if constexpr (FMT != INK2_LM8) {
        if (ecore) {
            const dim3 grid((a.M + INK2_DCORE_BM - 1) / INK2_DCORE_BM, (a.N + INK2_DCORE_BN - 1) / INK2_DCORE_BN, n_slab);
            if constexpr (FMT == INK2_NVFP4) {
                if (h8) {
                    const dim3 g8((a.M + INK2_H8_BM - 1) / INK2_H8_BM, (a.N + INK2_H8_BN - 1) / INK2_H8_BN, n_slab);
                    ink2_mul_mat_nvfp4_h8_core_kernel<true, INK2_H8_NC><<<g8, INK2_H8_THREADS, dsmem8, stream>>>(
                        a, row_bytes, list.get(), counts.get(), cap, f4);
                }
                if (!h8 && !no_nvf32) {
                    ink2_mul_mat_nvfp4_h2_core_kernel<true><<<grid, INK2_DCORE_THREADS, dsmem, stream>>>(
                        a, row_bytes, list.get(), counts.get(), cap, f4);
                }
            }
            if constexpr (FMT <= INK2_RTR4) {
                if (ht_h2) {
                    ink2_mul_mat_trellis_h2_core_kernel<FMT, true><<<grid, INK2_DCORE_THREADS, dsmem_h2, stream>>>(
                        a, n_core, row_bytes, list.get(), counts.get(), cap, f4);
                }
            }
            if ((FMT != INK2_NVFP4 || no_nvf32) && !ht_h2) {
                if (core_th) {
                    ink2_mul_mat_dense_core_kernel<FMT, true, true><<<grid, INK2_DCORE_THREADS, dsmem, stream>>>(
                        a, n_core, row_bytes, list.get(), counts.get(), cap, f4);
                } else {
                    ink2_mul_mat_dense_core_kernel<FMT, true, false><<<grid, INK2_DCORE_THREADS, dsmem, stream>>>(
                        a, n_core, row_bytes, list.get(), counts.get(), cap, f4);
                }
            }
        }
    }
    const dim3 grid((a.M + INK2_TILE_BM - 1) / INK2_TILE_BM, etail ? 1 : (a.N + INK2_TILE_BN - 1) / INK2_TILE_BN,
                    a.ids ? n_slab : 1);
    static const bool no_remap = getenv("GGML_INK2_NO_REMAP") != nullptr;
    const int * lst = a.ids ? list.get() : nullptr;
    const int * cnt = a.ids ? counts.get() : nullptr;
    if (no_remap) {
        ink2_mul_mat_tile_kernel<FMT, false><<<grid, INK2_TILE_THREADS, smem, stream>>>(a, lst, cnt, cap, n_tab, row_bytes,
                                                                                        ecore, etail, f4);
    } else {
        ink2_mul_mat_tile_kernel<FMT, true><<<grid, INK2_TILE_THREADS, smem, stream>>>(a, lst, cnt, cap, n_tab, row_bytes,
                                                                                       ecore, etail, f4);
    }
    return true;
}

// the tile path for one format; false when the shapes fall outside it (ink2_mul_mat then runs its other kernels)
bool ink2_tile_launch(ggml_backend_cuda_context & ctx, const ink2_args & a, int fmt, int n_slab, cudaStream_t stream) {
    switch (fmt) {
        case INK2_HT1:   return ink2_launch_tile<INK2_HT1>  (ctx, a, n_slab, stream);
        case INK2_HT2:   return ink2_launch_tile<INK2_HT2>  (ctx, a, n_slab, stream);
        case INK2_HT3:   return ink2_launch_tile<INK2_HT3>  (ctx, a, n_slab, stream);
        case INK2_RTR1:  return ink2_launch_tile<INK2_RTR1> (ctx, a, n_slab, stream);
        case INK2_RTR2:  return ink2_launch_tile<INK2_RTR2> (ctx, a, n_slab, stream);
        case INK2_RTR3:  return ink2_launch_tile<INK2_RTR3> (ctx, a, n_slab, stream);
        case INK2_RTR4:  return ink2_launch_tile<INK2_RTR4> (ctx, a, n_slab, stream);
        case INK2_NVFP4: return ink2_launch_tile<INK2_NVFP4>(ctx, a, n_slab, stream);
        case INK2_LM6:   return ink2_launch_tile<INK2_LM6>  (ctx, a, n_slab, stream);
        case INK2_LM8:   return ink2_launch_tile<INK2_LM8>  (ctx, a, n_slab, stream);
        default: GGML_ABORT("ink2: unknown format %d", fmt);
    }
}
