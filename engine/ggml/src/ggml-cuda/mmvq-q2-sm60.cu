// sm_60 Q2_0 GEMV, 1-8 columns, with exact-integer fp16 dot products.
//
// sm_60 has no DP4A: the stock vec_dot_q2_0_q8_1 emulates it at several instructions a weight and repeats
// the code unpack for every column. Here the products are summed in fp16 (HFMA2, twice the fp32 FMA rate)
// with every intermediate an exact integer, so the result is the same integer dot as DP4A / the CPU:
//
// - A code word holds 16 2-bit codes c (code j at bits 2j..2j+1, symbol c-1 in {-1, 0, +1}).
//   w & (0x00030003 << 2k) is a half2 whose lanes are codes k and k+8 shifted by 2k; for bit patterns
//   below 0x0800 a half's value is exactly bits * 2^-24 (denormals and the first normal binade), so the
//   lanes are c * 4^k * u with u = 2^-24. Positions 6 and 7 are shifted down by 8 bits first (16c, 64c).
//   One LOP3 per two weights, decoded once per row and reused by every column.
// - Activations (the q8_1 int8 values a) are staged once per block in shared memory as halfs divided by
//   that position's power of two (exact), so each HFMA2 adds c*a*u exactly.
// - Each accumulator lane starts at (1024 - sum of its 8 activations) * u and takes 8 products, so every
//   partial sum is 1024 + sum (c-1)a over the done terms - sum a over the rest: in [8, 2040] * u, exact and
//   non-negative, whose bits are the integer itself. Two words (one q8_1 block) are summed as integers and
//   turned to float with the 2^23 trick: no half->float conversions in the loop.
//   A code 3 (+2, never written by the stock quantizer or a ternary file) would break both bounds, so each
//   weight tensor is scanned once (ggml_cuda_mmv_q2_0_sm60_ternary) and one holding a code 3 keeps MMVQ.
//
// Weights are read straight from global memory, 18-byte blocks as 5 aligned words, one chunk ahead (at 2+
// columns the next chunk's activations too). A K chunk of 1024 weights is staged per __syncthreads; lanes
// 0-15 and 16-31 of a warp take the 16 blocks of the chunk for two row groups of rpt rows (shared-memory
// reads are broadcast between the halves). Staging the weights through shared memory as uint4 was tried:
// 8% faster on the one-column head, slower at 3+ columns (occupancy).
//
// P100, test-backend-ops perf (q8_1 quantize + GEMV), seed MMVQ -> this kernel:
//   17408x5120   n=1  79.5 ->  61.6 us   n=2  117 ->  75 us   n=3  178 ->   98 us   n=4  229 ->  116 us
//   248320x5120  n=1  1045 ->  738 us   n=2 1582 -> 880 us   n=3 2369 -> 1210 us   n=4 3275 -> 1433 us

#include "mmvq-q2-sm60.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#define Q2S_NW    4                 // warps per block
#define Q2S_KC    1024              // weights per staged K chunk
#define Q2S_BPC   (Q2S_KC/QK2_0)    // 16 Q2_0 blocks per chunk row
#define Q2S_WPB   (QK2_0/16)        // 4 code words per Q2_0 block

static __device__ __forceinline__ half2 q2s_h2(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

static __device__ __forceinline__ uint32_t q2s_u32(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

template <int ncols, int rpt>
__launch_bounds__(Q2S_NW*WARP_SIZE)
static __global__ void mmv_q2_0_sm60(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ y, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int64_t row_bytes, const int stride_col_y, const int stride_col_dst) {
    // [col][word t of a block][block b]: lanes b read consecutive 16-byte slots, no bank conflicts
    __shared__ uint4    act0_s[ncols][Q2S_WPB][Q2S_BPC];
    __shared__ uint4    act1_s[ncols][Q2S_WPB][Q2S_BPC];
    __shared__ uint32_t init_s[ncols][Q2S_WPB][Q2S_BPC];
    __shared__ float    d8_s  [ncols][Q2S_KC/QK8_1];

    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int b   = threadIdx.x & (Q2S_BPC - 1);
    const int rg  = threadIdx.x / Q2S_BPC;
    const int row_first = blockIdx.x*(Q2S_NW*2*rpt) + (threadIdx.y*2 + rg)*rpt;

    const uint8_t * xr[rpt];
#pragma unroll
    for (int i = 0; i < rpt; ++i) {
        xr[i] = vx + (int64_t) min(row_first + i, nrows_x - 1)*row_bytes;
    }

    // row_bytes is a multiple of 4, so block b of a chunk starts 2 bytes into a word iff b is odd
    const int odd = b & 1;
    const int fsh = odd ? 32 : 16;

    float sum[rpt][ncols];
#pragma unroll
    for (int i = 0; i < rpt; ++i) {
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            sum[i][c] = 0.0f;
        }
    }

    // the weights of chunk ch+1 are loaded while chunk ch is staged and computed
    uint32_t W[rpt][5];
    auto load_w = [&](const int ch) {
        const int64_t boff = ((int64_t) ch*Q2S_BPC + b)*(int64_t) sizeof(block_q2_0) - 2*odd;
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
            const uint32_t * p = (const uint32_t *) (xr[i] + boff);
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                W[i][j] = __ldg(p + j);
            }
        }
    };

    // the activations of chunk ch+1 too: their L2 latency would otherwise sit between the two barriers
    constexpr int nit = (ncols*Q2S_WPB*Q2S_BPC + Q2S_NW*WARP_SIZE - 1)/(Q2S_NW*WARP_SIZE);
    int   aq[nit][4];
    float ad[nit];
    auto load_a = [&](const int ch) {
#pragma unroll
        for (int u = 0; u < nit; ++u) {
            const int it = tid + u*Q2S_NW*WARP_SIZE;
            if ((ncols*Q2S_WPB*Q2S_BPC) % (Q2S_NW*WARP_SIZE) == 0 || it < ncols*Q2S_WPB*Q2S_BPC) {
                const int c  = it / (Q2S_WPB*Q2S_BPC);
                const int t  = (it / Q2S_BPC) % Q2S_WPB;
                const int sb = it % Q2S_BPC;
                const int wd = sb*Q2S_WPB + t;
                const block_q8_1 * yb = y + (int64_t) c*stride_col_y + ch*(Q2S_KC/QK8_1) + wd/2;
                const int * q = (const int *) yb->qs + (wd & 1)*4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    aq[u][j] = q[j];
                }
                ad[u] = __low2float(yb->ds);
            }
        }
    };

    const int nchunks = ncols_x / Q2S_KC;
    load_w(0);
    if constexpr (ncols > 1) {
        load_a(0);
    }
    for (int ch = 0; ch < nchunks; ++ch) {
        __syncthreads(); // the previous chunk's reads of the staging buffers are done
        if constexpr (ncols == 1) {
            load_a(ch); // one column: the prefetch registers cost more than the latency (measured on the head)
        }
#pragma unroll
        for (int u = 0; u < nit; ++u) {
            const int it = tid + u*Q2S_NW*WARP_SIZE;
            if (!((ncols*Q2S_WPB*Q2S_BPC) % (Q2S_NW*WARP_SIZE) == 0 || it < ncols*Q2S_WPB*Q2S_BPC)) {
                continue;
            }
            const int c  = it / (Q2S_WPB*Q2S_BPC);
            const int t  = (it / Q2S_BPC) % Q2S_WPB;
            const int sb = it % Q2S_BPC;
            const int wd = sb*Q2S_WPB + t; // code word within the chunk row: 16 weights
            const int * q = aq[u];
            // int8 -> exact half without conversions: bias to u = a + 128, 0x6400 | u is 1024 + u, minus 1152.
            // Pair k holds activations k and k+8 (the lanes of the code masks).
            const uint32_t x0 = q[0] ^ 0x80808080u;
            const uint32_t x1 = q[1] ^ 0x80808080u;
            const uint32_t x2 = q[2] ^ 0x80808080u;
            const uint32_t x3 = q[3] ^ 0x80808080u;
            half2 v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t t = __byte_perm(k < 4 ? x0 : x1, k < 4 ? x2 : x3, (k % 4) | ((4 + k % 4) << 8));
                v[k] = __hsub2(q2s_h2((t & 0x00FF00FFu) | 0x64006400u), q2s_h2(0x64806480u));
            }
            // per-lane sums of the 8 activations (|sum| <= 1016, exact)
            const half2 vs = __hadd2(__hadd2(__hadd2(v[0], v[1]), __hadd2(v[2], v[3])),
                                     __hadd2(__hadd2(v[4], v[5]), __hadd2(v[6], v[7])));
            // positions 0-5 are divided by 4^k, 6 and 7 by 16 and 64 (powers of two: exact)
            constexpr uint32_t sc[8] = {0x3C003C00u, 0x34003400u, 0x2C002C00u, 0x24002400u,
                                        0x1C001C00u, 0x14001400u, 0x2C002C00u, 0x24002400u};
            uint32_t hw[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                hw[k] = k == 0 ? q2s_u32(v[k]) : q2s_u32(__hmul2(v[k], q2s_h2(sc[k])));
            }
            act0_s[c][t][sb] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            act1_s[c][t][sb] = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            // (1024 - sum) * 2^-24 per lane: bits 1024 - sum
            init_s[c][t][sb] = q2s_u32(__hfma2(vs, q2s_h2(0x80018001u), q2s_h2(0x04000400u)));
            if ((wd & 1) == 0) {
                d8_s[c][wd/2] = ad[u];
            }
        }
        if (ncols > 1 && ch + 1 < nchunks) {
            load_a(ch + 1);
        }
        __syncthreads();

        uint32_t q[rpt][Q2S_WPB];
        float    d2[rpt];
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
#pragma unroll
            for (int j = 0; j < Q2S_WPB; ++j) {
                q[i][j] = __funnelshift_rc(W[i][j], W[i][j + 1], fsh);
            }
            d2[i] = __half2float(__ushort_as_half((unsigned short) (W[i][0] >> (16*odd))));
        }
        if (ch + 1 < nchunks) {
            load_w(ch + 1);
        }

        uint32_t a0[rpt][ncols];
        float    qsum[rpt][ncols];
#pragma unroll
        for (int t = 0; t < Q2S_WPB; ++t) {
            uint32_t h[rpt][8];
#pragma unroll
            for (int i = 0; i < rpt; ++i) {
                const uint32_t w  = q[i][t];
                const uint32_t w8 = w >> 8;
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    h[i][k] = w & (0x00030003u << (2*k));
                }
                h[i][6] = w8 & 0x00300030u;
                h[i][7] = w8 & 0x00C000C0u;
            }
#pragma unroll
            for (int c = 0; c < ncols; ++c) {
                const uint4    A0 = act0_s[c][t][b];
                const uint4    A1 = act1_s[c][t][b];
                const uint32_t in = init_s[c][t][b];
#pragma unroll
                for (int i = 0; i < rpt; ++i) {
                    half2 acc = q2s_h2(in);
                    acc = __hfma2(q2s_h2(h[i][0]), q2s_h2(A0.x), acc);
                    acc = __hfma2(q2s_h2(h[i][1]), q2s_h2(A0.y), acc);
                    acc = __hfma2(q2s_h2(h[i][2]), q2s_h2(A0.z), acc);
                    acc = __hfma2(q2s_h2(h[i][3]), q2s_h2(A0.w), acc);
                    acc = __hfma2(q2s_h2(h[i][4]), q2s_h2(A1.x), acc);
                    acc = __hfma2(q2s_h2(h[i][5]), q2s_h2(A1.y), acc);
                    acc = __hfma2(q2s_h2(h[i][6]), q2s_h2(A1.z), acc);
                    acc = __hfma2(q2s_h2(h[i][7]), q2s_h2(A1.w), acc);
                    const uint32_t ab = q2s_u32(acc);
                    if ((t & 1) == 0) {
                        a0[i][c] = ab;
                    } else {
                        // four lanes of 1024 + sum (c-1)a each: their sum is 4096 + the q8_1 block's integer dot
                        const uint32_t tt = a0[i][c] + ab;
                        const float    f  = __int_as_float((int) ((tt & 0xFFFFu) + (tt >> 16) + 0x4B000000u)) - 8392704.0f;
                        const float    d8 = d8_s[c][b*2 + t/2];
                        if (t == 1) {
                            qsum[i][c] = f*d8;
                        } else {
                            qsum[i][c] = fmaf(f, d8, qsum[i][c]);
                            sum[i][c]  = fmaf(d2[i], qsum[i][c], sum[i][c]);
                        }
                    }
                }
            }
        }
    }

    // reduce over the 16 lanes of a row group
#pragma unroll
    for (int i = 0; i < rpt; ++i) {
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
#pragma unroll
            for (int off = Q2S_BPC/2; off > 0; off >>= 1) {
                sum[i][c] += __shfl_xor_sync(0xFFFFFFFF, sum[i][c], off, WARP_SIZE);
            }
        }
    }
    if (b == 0) {
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
            const int row = row_first + i;
            if (row < nrows_x) {
#pragma unroll
                for (int c = 0; c < ncols; ++c) {
                    dst[(int64_t) c*stride_col_dst + row] = sum[i][c];
                }
            }
        }
    }
}

// The staged form of one code word (16 weights) of a column, from q: the 4 ints of its q8_1 values.
// a0/a1 are the activations as halfs divided by their position's power of two, in the (1024 - sum) * u init.
static __device__ __forceinline__ void q2s_stage_word(const int * q, uint4 & a0, uint4 & a1, uint32_t & in) {
    // int8 -> exact half without conversions: bias to u = a + 128, 0x6400 | u is 1024 + u, minus 1152.
    // Pair k holds activations k and k+8 (the lanes of the code masks).
    const uint32_t x0 = q[0] ^ 0x80808080u;
    const uint32_t x1 = q[1] ^ 0x80808080u;
    const uint32_t x2 = q[2] ^ 0x80808080u;
    const uint32_t x3 = q[3] ^ 0x80808080u;
    half2 v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t t = __byte_perm(k < 4 ? x0 : x1, k < 4 ? x2 : x3, (k % 4) | ((4 + k % 4) << 8));
        v[k] = __hsub2(q2s_h2((t & 0x00FF00FFu) | 0x64006400u), q2s_h2(0x64806480u));
    }
    // per-lane sums of the 8 activations (|sum| <= 1016, exact)
    const half2 vs = __hadd2(__hadd2(__hadd2(v[0], v[1]), __hadd2(v[2], v[3])),
                             __hadd2(__hadd2(v[4], v[5]), __hadd2(v[6], v[7])));
    // positions 0-5 are divided by 4^k, 6 and 7 by 16 and 64 (powers of two: exact)
    constexpr uint32_t sc[8] = {0x3C003C00u, 0x34003400u, 0x2C002C00u, 0x24002400u,
                                0x1C001C00u, 0x14001400u, 0x2C002C00u, 0x24002400u};
    uint32_t hw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        hw[k] = k == 0 ? q2s_u32(v[k]) : q2s_u32(__hmul2(v[k], q2s_h2(sc[k])));
    }
    a0 = make_uint4(hw[0], hw[1], hw[2], hw[3]);
    a1 = make_uint4(hw[4], hw[5], hw[6], hw[7]);
    // (1024 - sum) * 2^-24 per lane: bits 1024 - sum
    in = q2s_u32(__hfma2(vs, q2s_h2(0x80018001u), q2s_h2(0x04000400u)));
}

// The staged activations of every column and code word, converted once per call (the row blocks of the GEMV
// read them back as plain copies). Item i = (c*nchunks + ch)*64 + t*16 + sb, the chunk's smem layout; the buffer
// holds three arrays of n items: act0, act1, and (init, the d8 bits, 0, 0).
static __global__ void q2s_pre_act(const block_q8_1 * __restrict__ y, const int nchunks, const int stride_col_y,
        uint4 * __restrict__ pw, const int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t cc = i / (Q2S_WPB*Q2S_BPC);
        const int c  = (int) (cc / nchunks);
        const int ch = (int) (cc % nchunks);
        const int r  = (int) (i % (Q2S_WPB*Q2S_BPC));
        const int t  = r / Q2S_BPC;
        const int sb = r % Q2S_BPC;
        const int wd = sb*Q2S_WPB + t;
        const block_q8_1 * yb = y + (int64_t) c*stride_col_y + ch*(Q2S_KC/QK8_1) + wd/2;
        uint4    a0, a1;
        uint32_t in;
        q2s_stage_word((const int *) yb->qs + (wd & 1)*4, a0, a1, in);
        pw[i]       = a0;
        pw[n + i]   = a1;
        pw[2*n + i] = make_uint4(in, __float_as_uint(__low2float(yb->ds)), 0, 0);
    }
}

// quantize_q8_1 (the same arithmetic: one warp per 32 values, the same d and int8 values) with the staged words of
// q2s_pre_act written from the same registers, so a Q2_0 matmul's pre-pass is folded into the quantize of its src1.
// One warp per q8_1 block of a column; the block's two code words are staged by lanes 0 and 1. Needs ncols_x % 1024 == 0,
// so the rows carry no padding. Launch: Q2S_NW*WARP_SIZE threads, grid ((K/32 + Q2S_NW-1)/Q2S_NW, columns).
static __global__ void q2s_quantize_stage(const float * __restrict__ x, block_q8_1 * __restrict__ y, uint4 * __restrict__ pw,
        const int64_t s01, const int64_t nbl, const int nchunks, const int64_t n) {
    __shared__ int8_t qtile[Q2S_NW][QK8_1];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int64_t bidx = (int64_t) blockIdx.x*Q2S_NW + warp; // q8_1 block within the column
    const int c = blockIdx.y;
    if (bidx >= nbl) {
        return;
    }

    const float xi = x[(int64_t) c*s01 + bidx*QK8_1 + lane];
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const float sum = warp_reduce_sum<QK8_1>((float) q);

    block_q8_1 * yb = y + (int64_t) c*nbl + bidx;
    yb->qs[lane] = q;
    if (lane == 0) {
        yb->ds = make_half2(d, d * sum);
    }

    // code word wd = 2*bb + j of the chunk row (bb = this block in its chunk), item = chunk-row layout of q2s_pre_act
    qtile[warp][lane] = q;
    __syncwarp();
    if (lane < 2) {
        int qq[4];
        memcpy(qq, &qtile[warp][16*lane], sizeof(qq));
        uint4    a0, a1;
        uint32_t in;
        q2s_stage_word(qq, a0, a1, in);
        const int64_t ch = bidx / (Q2S_KC/QK8_1);
        const int     wd = 2*(int) (bidx % (Q2S_KC/QK8_1)) + lane;
        const int64_t i  = ((int64_t) c*nchunks + ch)*(Q2S_WPB*Q2S_BPC) + (wd % Q2S_WPB)*Q2S_BPC + wd / Q2S_WPB;
        pw[i]       = a0;
        pw[n + i]   = a1;
        pw[2*n + i] = make_uint4(in, __float_as_uint(__half2float(__float2half(d))), 0, 0);
    }
}

// Three or more columns: the champion's loop with the staged words copied from the q2s_pre_act buffer (converted
// once per call, not once per row block: 544 row blocks at 17408 rows) and the same chunk-ahead loads.
// The one- and two-column kernel above is unchanged: its codegen stays the champion's.
template <int ncols, int rpt>
__launch_bounds__(Q2S_NW*WARP_SIZE, (ncols == 3 || ncols == 4) ? 3 : 1)
static __global__ void mmv_q2_0_sm60_pre(
        const uint8_t * __restrict__ vx, const uint4 * __restrict__ pw, float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int64_t row_bytes, const int stride_col_dst) {
    // [col][word t of a block][block b]: lanes b read consecutive 16-byte slots, no bank conflicts
    __shared__ uint4    act0_s[ncols][Q2S_WPB][Q2S_BPC];
    __shared__ uint4    act1_s[ncols][Q2S_WPB][Q2S_BPC];
    __shared__ uint32_t init_s[ncols][Q2S_WPB][Q2S_BPC];
    __shared__ float    d8_s  [ncols][Q2S_KC/QK8_1];

    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int b   = threadIdx.x & (Q2S_BPC - 1);
    const int rg  = threadIdx.x / Q2S_BPC;
    const int row_first = blockIdx.x*(Q2S_NW*2*rpt) + (threadIdx.y*2 + rg)*rpt;

    const uint8_t * xr[rpt];
#pragma unroll
    for (int i = 0; i < rpt; ++i) {
        xr[i] = vx + (int64_t) min(row_first + i, nrows_x - 1)*row_bytes;
    }

    // row_bytes is a multiple of 4, so block b of a chunk starts 2 bytes into a word iff b is odd
    const int odd = b & 1;
    const int fsh = odd ? 32 : 16;
    const int nchunks = ncols_x / Q2S_KC;

    float sum[rpt][ncols];
#pragma unroll
    for (int i = 0; i < rpt; ++i) {
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
            sum[i][c] = 0.0f;
        }
    }

    // the weights of chunk ch+1 are loaded while chunk ch is staged and computed
    uint32_t W[rpt][5];
    auto load_w = [&](const int ch) {
        const int64_t boff = ((int64_t) ch*Q2S_BPC + b)*(int64_t) sizeof(block_q2_0) - 2*odd;
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
            const uint32_t * p = (const uint32_t *) (xr[i] + boff);
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                W[i][j] = __ldg(p + j);
            }
        }
    };

    constexpr int nit = (ncols*Q2S_WPB*Q2S_BPC + Q2S_NW*WARP_SIZE - 1)/(Q2S_NW*WARP_SIZE);
    // the staged words of chunk ch: items of the chunk's smem layout, in the buffer's three arrays
    const int64_t npre = (int64_t) ncols*nchunks*(Q2S_WPB*Q2S_BPC);
    uint4 p0[nit], p1[nit], pm[nit];
    auto load_p = [&](const int ch) {
#pragma unroll
        for (int u = 0; u < nit; ++u) {
            const int it = tid + u*Q2S_NW*WARP_SIZE;
            if ((ncols*Q2S_WPB*Q2S_BPC) % (Q2S_NW*WARP_SIZE) == 0 || it < ncols*Q2S_WPB*Q2S_BPC) {
                const int64_t i = ((int64_t) (it / (Q2S_WPB*Q2S_BPC))*nchunks + ch)*(Q2S_WPB*Q2S_BPC) + it % (Q2S_WPB*Q2S_BPC);
                p0[u] = pw[i];
                p1[u] = pw[npre + i];
                pm[u] = pw[2*npre + i];
            }
        }
    };

    load_w(0);
    load_p(0);
    for (int ch = 0; ch < nchunks; ++ch) {
        __syncthreads(); // the previous chunk's reads of the staging buffers are done
#pragma unroll
        for (int u = 0; u < nit; ++u) {
            const int it = tid + u*Q2S_NW*WARP_SIZE;
            if (!((ncols*Q2S_WPB*Q2S_BPC) % (Q2S_NW*WARP_SIZE) == 0 || it < ncols*Q2S_WPB*Q2S_BPC)) {
                continue;
            }
            const int c  = it / (Q2S_WPB*Q2S_BPC);
            const int t  = (it / Q2S_BPC) % Q2S_WPB;
            const int sb = it % Q2S_BPC;
            const int wd = sb*Q2S_WPB + t; // code word within the chunk row: 16 weights
            act0_s[c][t][sb] = p0[u];
            act1_s[c][t][sb] = p1[u];
            init_s[c][t][sb] = pm[u].x;
            if ((wd & 1) == 0) {
                d8_s[c][wd/2] = __uint_as_float(pm[u].y);
            }
        }
        if (ch + 1 < nchunks) {
            load_p(ch + 1);
        }
        __syncthreads();

        uint32_t q[rpt][Q2S_WPB];
        float    d2[rpt];
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
#pragma unroll
            for (int j = 0; j < Q2S_WPB; ++j) {
                q[i][j] = __funnelshift_rc(W[i][j], W[i][j + 1], fsh);
            }
            d2[i] = __half2float(__ushort_as_half((unsigned short) (W[i][0] >> (16*odd))));
        }
        if (ch + 1 < nchunks) {
            load_w(ch + 1);
        }

        uint32_t a0[rpt][ncols];
        float    qsum[rpt][ncols];
#pragma unroll
        for (int t = 0; t < Q2S_WPB; ++t) {
            uint32_t h[rpt][8];
#pragma unroll
            for (int i = 0; i < rpt; ++i) {
                const uint32_t w  = q[i][t];
                const uint32_t w8 = w >> 8;
#pragma unroll
                for (int k = 0; k < 6; ++k) {
                    h[i][k] = w & (0x00030003u << (2*k));
                }
                h[i][6] = w8 & 0x00300030u;
                h[i][7] = w8 & 0x00C000C0u;
            }
#pragma unroll
            for (int c = 0; c < ncols; ++c) {
                const uint4    A0 = act0_s[c][t][b];
                const uint4    A1 = act1_s[c][t][b];
                const uint32_t in = init_s[c][t][b];
#pragma unroll
                for (int i = 0; i < rpt; ++i) {
                    half2 acc = q2s_h2(in);
                    acc = __hfma2(q2s_h2(h[i][0]), q2s_h2(A0.x), acc);
                    acc = __hfma2(q2s_h2(h[i][1]), q2s_h2(A0.y), acc);
                    acc = __hfma2(q2s_h2(h[i][2]), q2s_h2(A0.z), acc);
                    acc = __hfma2(q2s_h2(h[i][3]), q2s_h2(A0.w), acc);
                    acc = __hfma2(q2s_h2(h[i][4]), q2s_h2(A1.x), acc);
                    acc = __hfma2(q2s_h2(h[i][5]), q2s_h2(A1.y), acc);
                    acc = __hfma2(q2s_h2(h[i][6]), q2s_h2(A1.z), acc);
                    acc = __hfma2(q2s_h2(h[i][7]), q2s_h2(A1.w), acc);
                    const uint32_t ab = q2s_u32(acc);
                    if ((t & 1) == 0) {
                        a0[i][c] = ab;
                    } else {
                        // four lanes of 1024 + sum (c-1)a each: their sum is 4096 + the q8_1 block's integer dot.
                        // x = tt + (tt >> 16) has lo + hi (at most 8160, no carry) in its low half; PRMT places that in
                        // the low mantissa bits of 2^23 (0x4B000000), so fb = 2^23 + lo + hi exactly.
                        const uint32_t tt = a0[i][c] + ab;
                        const uint32_t x  = tt + (tt >> 16);
                        const float    fb = __uint_as_float(__byte_perm(x, 0x4B000000u, 0x7610));
                        const float    d8 = d8_s[c][b*2 + t/2];
                        if (t == 1) {
                            // (2^23 + 4096) * d8 is exact in fp32 (d8 has an 11-bit significand), so this fma
                            // yields (fb - 2^23 - 4096) * d8 exactly
                            qsum[i][c] = fmaf(fb, d8, -8392704.0f*d8);
                        } else {
                            qsum[i][c] = fmaf(fb - 8392704.0f, d8, qsum[i][c]);
                            sum[i][c]  = fmaf(d2[i], qsum[i][c], sum[i][c]);
                        }
                    }
                }
            }
        }
    }

    // reduce over the 16 lanes of a row group
#pragma unroll
    for (int i = 0; i < rpt; ++i) {
#pragma unroll
        for (int c = 0; c < ncols; ++c) {
#pragma unroll
            for (int off = Q2S_BPC/2; off > 0; off >>= 1) {
                sum[i][c] += __shfl_xor_sync(0xFFFFFFFF, sum[i][c], off, WARP_SIZE);
            }
        }
    }
    if (b == 0) {
#pragma unroll
        for (int i = 0; i < rpt; ++i) {
            const int row = row_first + i;
            if (row < nrows_x) {
#pragma unroll
                for (int c = 0; c < ncols; ++c) {
                    dst[(int64_t) c*stride_col_dst + row] = sum[i][c];
                }
            }
        }
    }
}

template <int ncols, int rpt>
static void mmv_q2_0_sm60_pre_launch(
        const void * vx, const uint4 * pw, float * dst, const int ncols_x, const int nrows_x, const int64_t row_bytes,
        const int stride_col_dst, cudaStream_t stream) {
    constexpr int rows_per_block = Q2S_NW*2*rpt;
    const dim3 grid((nrows_x + rows_per_block - 1)/rows_per_block);
    const dim3 block(WARP_SIZE, Q2S_NW);
    mmv_q2_0_sm60_pre<ncols, rpt><<<grid, block, 0, stream>>>(
        (const uint8_t *) vx, pw, dst, ncols_x, nrows_x, row_bytes, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

template <int ncols, int rpt>
static void mmv_q2_0_sm60_launch(
        const void * vx, const void * vy, float * dst, const int ncols_x, const int nrows_x, const int64_t row_bytes,
        const int stride_col_y, const int stride_col_dst, cudaStream_t stream) {
    constexpr int rows_per_block = Q2S_NW*2*rpt;
    const dim3 grid((nrows_x + rows_per_block - 1)/rows_per_block);
    const dim3 block(WARP_SIZE, Q2S_NW);
    mmv_q2_0_sm60<ncols, rpt><<<grid, block, 0, stream>>>(
        (const uint8_t *) vx, (const block_q8_1 *) vy, dst, ncols_x, nrows_x, row_bytes, stride_col_y, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void q2_0_code3_scan(const block_q2_0 * __restrict__ x, const int64_t nblocks, int * __restrict__ flag) {
    uint32_t found = 0;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < nblocks; i += (int64_t) gridDim.x*blockDim.x) {
        const uint16_t * q = (const uint16_t *) x[i].qs;
#pragma unroll
        for (int j = 0; j < QK2_0/8; ++j) {
            found |= q[j] & (q[j] >> 1) & 0x5555u; // bit 2k set iff code k is 3
        }
    }
    if (found) {
        *flag = 1;
    }
}

// Whether a weight tensor holds only codes 0-2. Scanned once per data pointer (weights do not move); during
// graph capture an unscanned tensor reports false, so that call keeps the stock path.
bool ggml_cuda_mmv_q2_0_sm60_ternary(const void * vx, const int64_t nblocks, cudaStream_t stream) {
    static std::mutex mtx;
    static std::unordered_map<const void *, bool> known;
    std::lock_guard<std::mutex> lock(mtx);
    const auto it = known.find(vx);
    if (it != known.end()) {
        return it->second;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }
    int * flag_d = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &flag_d, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(flag_d, 0, sizeof(int), stream));
    q2_0_code3_scan<<<1024, 256, 0, stream>>>((const block_q2_0 *) vx, nblocks, flag_d);
    CUDA_CHECK(cudaGetLastError());
    int flag_h = 1;
    CUDA_CHECK(cudaMemcpyAsync(&flag_h, flag_d, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(flag_d));
    known[vx] = flag_h == 0;
    return flag_h == 0;
}

bool ggml_cuda_mmv_q2_0_sm60_enabled(const int cc) {
    static const bool env_on = [] {
        const char * env = getenv("GGML_CUDA_Q2_SM60");
        return env == nullptr || atoi(env) != 0;
    }();
    return env_on && cc == GGML_CUDA_CC_PASCAL;
}

bool ggml_cuda_mmv_q2_0_sm60_stage_ok(const int64_t ncols_x, const int64_t ncols_dst) {
    return ncols_x % Q2S_KC == 0 && ncols_dst >= 3 && ncols_dst <= 8;
}

size_t ggml_cuda_mmv_q2_0_sm60_pre_bytes(const int64_t ncols_x, const int64_t ncols_dst) {
    return 3*(size_t) (ncols_dst*(ncols_x/Q2S_KC)*(Q2S_WPB*Q2S_BPC))*sizeof(uint4);
}

void ggml_cuda_mmv_q2_0_sm60_stage(const void * vy_q8_1, void * pw, const int64_t ncols_x, const int64_t ncols_dst,
        const int64_t stride_col_y, cudaStream_t stream) {
    const int64_t npre = ncols_dst*(ncols_x/Q2S_KC)*(Q2S_WPB*Q2S_BPC);
    q2s_pre_act<<<(unsigned int) ((npre + 255)/256), 256, 0, stream>>>(
        (const block_q8_1 *) vy_q8_1, (int) (ncols_x/Q2S_KC), (int) stride_col_y, (uint4 *) pw, npre);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mmv_q2_0_sm60_quantize_stage(const float * x, const int64_t s01, void * vy_q8_1, void * pw,
        const int64_t ncols_x, const int64_t ncols_dst, cudaStream_t stream) {
    const int64_t nbl  = ncols_x/QK8_1;
    const int64_t npre = ncols_dst*(ncols_x/Q2S_KC)*(Q2S_WPB*Q2S_BPC);
    const dim3    grid((unsigned int) ((nbl + Q2S_NW - 1)/Q2S_NW), (unsigned int) ncols_dst);
    q2s_quantize_stage<<<grid, Q2S_NW*WARP_SIZE, 0, stream>>>(
        x, (block_q8_1 *) vy_q8_1, (uint4 *) pw, s01, nbl, (int) (ncols_x/Q2S_KC), npre);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_mmv_q2_0_sm60(
        const void * vx, const void * vy_q8_1, float * dst,
        const int64_t ncols_x, const int64_t nrows_x, const int64_t ncols_dst,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst,
        ggml_cuda_pool & pool, cudaStream_t stream, const void * pw_staged) {
    const int64_t row_bytes = stride_row_x*(int64_t) sizeof(block_q2_0);
    if (ncols_x % Q2S_KC != 0 || ncols_dst < 1 || ncols_dst > 8 || row_bytes % 4 != 0 || (uintptr_t) vx % 4 != 0 ||
            nrows_x > INT32_MAX || stride_col_y > INT32_MAX || stride_col_dst > INT32_MAX) {
        return false;
    }
    const int nx = (int) ncols_x;
    const int ny = (int) nrows_x;
    const int sy = (int) stride_col_y;
    const int sd = (int) stride_col_dst;
    // three or more columns: the staged activations of all of them, converted once here (3 arrays of npre items),
    // unless the caller holds them already (pw_staged: the same q8_1 data's layout, shared through the q8_cache)
    ggml_cuda_pool_alloc<uint4> pre(pool);
    const uint4 * pw = (const uint4 *) pw_staged;
    if (ncols_dst > 2 && pw == nullptr) {
        uint4 * pw_new = pre.alloc(ggml_cuda_mmv_q2_0_sm60_pre_bytes(ncols_x, ncols_dst)/sizeof(uint4));
        ggml_cuda_mmv_q2_0_sm60_stage(vy_q8_1, pw_new, ncols_x, ncols_dst, stride_col_y, stream);
        pw = pw_new;
    }
    // 4 rows a thread (32 a block) measured best at every width on the P100 (rows 2 and 8 slower or equal)
    switch (ncols_dst) {
        case 1: mmv_q2_0_sm60_launch<1, 4>(vx, vy_q8_1, dst, nx, ny, row_bytes, sy, sd, stream); break;
        case 2: mmv_q2_0_sm60_launch<2, 4>(vx, vy_q8_1, dst, nx, ny, row_bytes, sy, sd, stream); break;
        case 3: mmv_q2_0_sm60_pre_launch<3, 4>(vx, pw, dst, nx, ny, row_bytes, sd, stream); break;
        case 4: mmv_q2_0_sm60_pre_launch<4, 4>(vx, pw, dst, nx, ny, row_bytes, sd, stream); break;
        case 5: mmv_q2_0_sm60_pre_launch<5, 4>(vx, pw, dst, nx, ny, row_bytes, sd, stream); break;
        case 6: mmv_q2_0_sm60_pre_launch<6, 4>(vx, pw, dst, nx, ny, row_bytes, sd, stream); break;
        case 7: mmv_q2_0_sm60_pre_launch<7, 4>(vx, pw, dst, nx, ny, row_bytes, sd, stream); break;
        case 8: mmv_q2_0_sm60_pre_launch<8, 4>(vx, pw, dst, nx, ny, row_bytes, sd, stream); break;
        default: return false;
    }
    return true;
}
