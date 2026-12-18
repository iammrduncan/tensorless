// GGML_OP_INK2_GLUE: the Inkling-2 decode glue (n_tokens <= 8), each sub-op one kernel in place of the chain of small
// ggml ops it replaces. Every sub-op computes the same f32 math as its chain (rms norms as 1/sqrt(mean + eps), the
// same tanh/sigmoid forms), not the same reduction order: the results differ from the chains at rounding level.

#include "ink2.cuh"
#include "convert.cuh"
#include "ggml-inkling2.h"

#define INK2_GLUE_T     8 // most tokens
#define INK2_MIX_S      8 // most states of a depth mix
#define INK2_MIX_Q      4 // most queries of a depth mix

static __device__ __forceinline__ float ink2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ---- clip: y = (x * s) * min(1, thr / (|x * s| + 1e-6)) [* tau[t]], one warp per row of d <= 128
static __device__ __forceinline__ void ink2_clip_row(const float * x, const float * sc, int sc_n, const float * tau,
                                                     float * y, int d, int H, int row, int lane, float thr) {
    const int h = row % H, t = row / H;
    const float * xr = x + (int64_t) row * d;
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = lane + WARP_SIZE * j;
        v[j] = 0.0f;
        if (k < d) {
            v[j] = sc ? xr[k] * sc[sc_n == d ? k : h * d + k] : xr[k];
        }
        ss += v[j] * v[j];
    }
    ss = warp_reduce_sum(ss);
    const float nrm = sqrtf(ss) * 1.0f + 1e-6f;
    const float f = fminf(thr / nrm, 1.0f);
    float * yr = y + (int64_t) row * d;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = lane + WARP_SIZE * j;
        if (k < d) {
            yr[k] = tau ? (v[j] * f) * tau[t] : v[j] * f;
        }
    }
}

static __global__ void k_ink2_clip(const float * x, const float * sc, int sc_n, const float * tau, float * y,
                                   int d, int H, int rows, float thr) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= rows) {
        return;
    }
    ink2_clip_row(x, sc, sc_n, tau, y, d, H, row, lane, thr);
}

// three clips (q, k, rel of one layer visit) in one launch: clip blockIdx.y
struct ink2_clip_set {
    const float * x, * sc, * tau;
    float * y;
    int sc_n, d, H, rows;
    float thr;
};

struct ink2_clip3_args {
    ink2_clip_set c[3];
};

static __global__ void k_ink2_clip3(const ink2_clip3_args a) {
    const ink2_clip_set & c = a.c[blockIdx.y];
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (row >= c.rows) {
        return;
    }
    ink2_clip_row(c.x, c.sc, c.sc_n, c.tau, c.y, c.d, c.H, row, lane, c.thr);
}

// one-token decode: CLIP3 plus the per-head V rms_norm and the sink GEMV in one launch (INK2_GLUE_CLIP3X), 256
// threads. Blocks [0, s_rows) are mul_mat_vec_f<float, float, 1, 256>'s rows (the same per-thread float2 FMA chains,
// warp butterflies and second-stage sum over buf_iw), then v_rows blocks of rms_norm_f32<256, false> (the same
// per-thread sum, block_reduce and store), then the three clips' blocks (k_ink2_clip3's blockIdx.x, y).
struct ink2_clip3x_args {
    ink2_clip_set c[3];
    int           nbc;                  // clip blocks per set
    const float * vx;                   // V rows (rms_norm src)
    float       * vy;
    int64_t       v_stride_row;         // floats
    int           v_ncols, v_rows;
    float         eps;
    const float * sw, * sy;             // sink weight rows and x
    float       * sd;
    int           s_ncols2, s_stride_row, s_rows;
};

static __global__ void __launch_bounds__(256) k_ink2_clip3x(const ink2_clip3x_args a) {
    constexpr int block_size = 256;
    __shared__ float sh[32];
    const int bx = blockIdx.x;
    const int tid = threadIdx.x;
    if (bx < a.s_rows) {
        // mul_mat_vec_f<float, float, 1, 256, false, false>, row bx, one column
        const int row = bx;
        const float2 * x2 = (const float2 *) (a.sw + (int64_t) row * a.s_stride_row);
        const float2 * y2 = (const float2 *) a.sy;
        float * buf_iw = sh;
        if (tid < WARP_SIZE) {
            buf_iw[tid] = 0.0f;
        }
        __syncthreads();
        float sumf = 0.0f;
        for (int col2 = tid; col2 < a.s_ncols2; col2 += block_size) {
            const float2 tmpx = x2[col2];
            const float2 tmpy = y2[col2];
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
        sumf = warp_reduce_sum<WARP_SIZE>(sumf);
        buf_iw[tid/WARP_SIZE] = sumf;
        __syncthreads();
        if (tid < WARP_SIZE) {
            sumf = buf_iw[tid];
            sumf = warp_reduce_sum<WARP_SIZE>(sumf);
        }
        if (tid >= 1) {
            return;
        }
        a.sd[row] = sumf;
        return;
    }
    if (bx < a.s_rows + a.v_rows) {
        // rms_norm_f32<256, false> (uncached path), row bx - s_rows of one channel and sample
        const int row = bx - a.s_rows;
        const int ncols = a.v_ncols;
        const float * x = a.vx + row * a.v_stride_row;
        float * dst = a.vy + (int64_t) row * ncols;
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col];
            tmp += xi * xi;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, sh);
        const float mean = tmp / ncols;
        const float scale = rsqrtf(mean + a.eps);
        for (int col = tid; col < ncols; col += block_size) {
            dst[col] = scale * x[col];
        }
        return;
    }
    const int b = bx - a.s_rows - a.v_rows;
    const int set = b / a.nbc;
    const ink2_clip_set & c = a.c[set];
    const int row = ((b - set * a.nbc) * block_size + tid) / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (row >= c.rows) {
        return;
    }
    ink2_clip_row(c.x, c.sc, c.sc_n, c.tau, c.y, c.d, c.H, row, lane, c.thr);
}

// ---- depth mix: out[q][t] = sum_s softmax_s(q . norm(s_t) / sqrt(n)) norm(s_t), result [n, T, n_q]
struct ink2_mix_args {
    const float * s[INK2_MIX_S];
    int64_t       st[INK2_MIX_S]; // row stride of each state, floats
};

static __global__ void __launch_bounds__(512) k_ink2_mix(const ink2_mix_args a, const float * q, float * y, int n, int T,
                                                         int S, int NQ, float eps, float scale) {
    constexpr int NP = INK2_MIX_S + INK2_MIX_S * INK2_MIX_Q;
    const int t = blockIdx.y;
    float part[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        part[p] = 0.0f;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float qv[INK2_MIX_Q];
#pragma unroll
        for (int k = 0; k < INK2_MIX_Q; ++k) {
            qv[k] = k < NQ ? q[k * n + i] : 0.0f;
        }
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                const float v = a.s[s][t * a.st[s] + i];
                part[s] += v * v;
#pragma unroll
                for (int k = 0; k < INK2_MIX_Q; ++k) {
                    part[INK2_MIX_S + s * INK2_MIX_Q + k] += v * qv[k];
                }
            }
        }
    }
    __shared__ float red[512 / WARP_SIZE][NP];
    __shared__ float res[NP];
    __shared__ float w[INK2_MIX_Q][INK2_MIX_S];
    __shared__ float rinv[INK2_MIX_S];
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int n_warps = blockDim.x / WARP_SIZE;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        const float v = warp_reduce_sum(part[p]);
        if (lane == 0) {
            red[warp][p] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < NP) {
        float v = 0.0f;
        for (int k = 0; k < n_warps; ++k) {
            v += red[k][threadIdx.x];
        }
        res[threadIdx.x] = v;
    }
    __syncthreads();
    if (threadIdx.x < S) {
        rinv[threadIdx.x] = rsqrtf(res[threadIdx.x] / n + eps);
    }
    __syncthreads();
    if (threadIdx.x < NQ) {
        const int k = threadIdx.x;
        float sc[INK2_MIX_S]; // compile-time indexed: in registers, not on the stack
        float mx = -INFINITY;
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                sc[s] = res[INK2_MIX_S + s * INK2_MIX_Q + k] * rinv[s] * scale;
                mx = fmaxf(mx, sc[s]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                sc[s] = expf(sc[s] - mx);
                sum += sc[s];
            }
        }
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                w[k][s] = sc[s] / sum;
            }
        }
    }
    __syncthreads();
    const int chunk = (n + gridDim.x - 1) / gridDim.x;
    const int i1 = min(n, (int) (blockIdx.x + 1) * chunk);
    for (int i = blockIdx.x * chunk + threadIdx.x; i < i1; i += blockDim.x) {
        float v[INK2_MIX_S];
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            v[s] = s < S ? a.s[s][t * a.st[s] + i] * rinv[s] : 0.0f;
        }
        for (int k = 0; k < NQ; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < INK2_MIX_S; ++s) {
                if (s < S) {
                    acc += w[k][s] * v[s];
                }
            }
            y[((int64_t) k * T + t) * n + i] = acc;
        }
    }
}

// The same depth mix in two kernels, bitwise to k_ink2_mix (its 512-thread block's reduction order) without its 8
// blocks each redoing the whole reduction. Part: block (w, t) walks the elements k_ink2_mix's warp w reads
// (i = 32 w + lane + 512 j, the same per-lane FMA chains), two states per warp, and stores that warp's butterfly sums
// in P [T][16][NP]. Out: one element a thread; sums the 16 warp partials in k_ink2_mix's order, then its softmax and mix.
#define INK2_MIX_NP (INK2_MIX_S + INK2_MIX_S * INK2_MIX_Q)
#define INK2_MIX_W  16 // warps of k_ink2_mix's block
#define INK2_MIX_J  5  // elements a lane walks, n <= 32 * INK2_MIX_W * INK2_MIX_J

static __global__ void __launch_bounds__(128) k_ink2_mix_part(const ink2_mix_args a, const float * q, float * P, int n,
                                                              int S, int NQ) {
    const int w = blockIdx.x, t = blockIdx.y;
    // blockIdx.z: a group of NQ queries of a multi-group mix (its own NQ queries, its own partials)
    q += (int64_t) blockIdx.z * NQ * n;
    P += (int64_t) blockIdx.z * gridDim.y * INK2_MIX_W * INK2_MIX_NP;
    const int g = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int s0 = 2 * g, s1 = 2 * g + 1;
    if (s0 >= S) {
        return;
    }
    const bool h1 = s1 < S;
    // pick the state pointers with constant indices: a run-time a.s[s0] would copy the args to the stack
    const float * p0 = a.s[0], * p1 = a.s[0];
#pragma unroll
    for (int u = 0; u < INK2_MIX_S; ++u) {
        if (u == s0) {
            p0 = a.s[u] + t * a.st[u];
        }
        if (u == s1) {
            p1 = a.s[u] + t * a.st[u];
        }
    }
    float qv[INK2_MIX_J][INK2_MIX_Q], v0[INK2_MIX_J], v1[INK2_MIX_J];
#pragma unroll
    for (int j = 0; j < INK2_MIX_J; ++j) {
        const int i = 32 * w + lane + 32 * INK2_MIX_W * j;
        const bool ok = i < n;
#pragma unroll
        for (int k = 0; k < INK2_MIX_Q; ++k) {
            qv[j][k] = ok && k < NQ ? q[k * n + i] : 0.0f;
        }
        v0[j] = ok ? p0[i] : 0.0f;
        v1[j] = ok && h1 ? p1[i] : 0.0f;
    }
    float ss0 = 0.0f, ss1 = 0.0f, d0[INK2_MIX_Q], d1[INK2_MIX_Q];
#pragma unroll
    for (int k = 0; k < INK2_MIX_Q; ++k) {
        d0[k] = 0.0f;
        d1[k] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < INK2_MIX_J; ++j) {
        if (32 * w + lane + 32 * INK2_MIX_W * j < n) {
            ss0 += v0[j] * v0[j];
#pragma unroll
            for (int k = 0; k < INK2_MIX_Q; ++k) {
                d0[k] += v0[j] * qv[j][k];
            }
            ss1 += v1[j] * v1[j];
#pragma unroll
            for (int k = 0; k < INK2_MIX_Q; ++k) {
                d1[k] += v1[j] * qv[j][k];
            }
        }
    }
    ss0 = warp_reduce_sum(ss0);
    ss1 = warp_reduce_sum(ss1);
#pragma unroll
    for (int k = 0; k < INK2_MIX_Q; ++k) {
        d0[k] = warp_reduce_sum(d0[k]);
        d1[k] = warp_reduce_sum(d1[k]);
    }
    if (lane == 0) {
        float * Pw = P + ((int64_t) t * INK2_MIX_W + w) * INK2_MIX_NP;
        Pw[s0] = ss0;
#pragma unroll
        for (int k = 0; k < INK2_MIX_Q; ++k) {
            Pw[INK2_MIX_S + s0 * INK2_MIX_Q + k] = d0[k];
        }
        if (h1) {
            Pw[s1] = ss1;
#pragma unroll
            for (int k = 0; k < INK2_MIX_Q; ++k) {
                Pw[INK2_MIX_S + s1 * INK2_MIX_Q + k] = d1[k];
            }
        }
    }
}

static __global__ void __launch_bounds__(128) k_ink2_mix_out(const ink2_mix_args a, const float * P, float * y, int n,
                                                             int T, int S, int NQ, float eps, float scale) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // blockIdx.z: the query group, as in k_ink2_mix_part; its rows follow the previous groups' [NQ][T][n]
    P += (int64_t) blockIdx.z * T * INK2_MIX_W * INK2_MIX_NP;
    y += (int64_t) blockIdx.z * NQ * T * n;
    float v[INK2_MIX_S];
#pragma unroll
    for (int s = 0; s < INK2_MIX_S; ++s) {
        v[s] = s < S && i < n ? a.s[s][t * a.st[s] + i] : 0.0f;
    }
    __shared__ float res[INK2_MIX_NP];
    __shared__ float w[INK2_MIX_Q][INK2_MIX_S];
    __shared__ float rinv[INK2_MIX_S];
    if (threadIdx.x < INK2_MIX_NP) {
        const float * Pt = P + (int64_t) t * INK2_MIX_W * INK2_MIX_NP + threadIdx.x;
        const int s = threadIdx.x < INK2_MIX_S ? threadIdx.x : (threadIdx.x - INK2_MIX_S) / INK2_MIX_Q;
        if (s < S) {
            float pw[INK2_MIX_W];
#pragma unroll
            for (int k = 0; k < INK2_MIX_W; ++k) {
                pw[k] = Pt[k * INK2_MIX_NP];
            }
            float r = 0.0f;
#pragma unroll
            for (int k = 0; k < INK2_MIX_W; ++k) {
                r += pw[k];
            }
            res[threadIdx.x] = r;
        }
    }
    __syncthreads();
    if (threadIdx.x < NQ) {
        const int k = threadIdx.x;
        float ri[INK2_MIX_S], sc[INK2_MIX_S];
        float mx = -INFINITY;
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                ri[s] = rsqrtf(res[s] / n + eps);
                sc[s] = res[INK2_MIX_S + s * INK2_MIX_Q + k] * ri[s] * scale;
                mx = fmaxf(mx, sc[s]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                sc[s] = expf(sc[s] - mx);
                sum += sc[s];
            }
        }
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                w[k][s] = sc[s] / sum;
                if (k == 0) {
                    rinv[s] = ri[s];
                }
            }
        }
    }
    __syncthreads();
    if (i >= n) {
        return;
    }
#pragma unroll
    for (int s = 0; s < INK2_MIX_S; ++s) {
        v[s] = s < S ? v[s] * rinv[s] : 0.0f;
    }
    for (int k = 0; k < NQ; ++k) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < INK2_MIX_S; ++s) {
            if (s < S) {
                acc += w[k][s] * v[s];
            }
        }
        y[((int64_t) k * T + t) * n + i] = acc;
    }
}

// ---- control gate, part 1: split-K partials of g[r, t] = down[r] . [cur_t, msg_t] and of the sums of squares of
// cur_t and msg_t; one warp per (row, chunk). Per token the result holds dc [R][S], dm [R][S], ssc [S], ssm [S].
#define INK2_CTL_S 16
static __global__ void __launch_bounds__(128) k_ink2_ctl_part(const float * cur, int64_t cs, const float * msg, int64_t ms,
                                                              const float * down, float * P, int n, int R, int T) {
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int S = gridDim.x, chunk = blockIdx.x;
    const int clen = (n + S - 1) / S;
    const int i0 = chunk * clen, i1 = min(n, i0 + clen);
    const int64_t PT = 2 * (int64_t) R * S + 2 * S;
    const int r = blockIdx.y * (blockDim.x / WARP_SIZE) + warp;
    if (r < R) {
        const float * dr = down + (int64_t) r * 2 * n;
        float ac[INK2_GLUE_T], am[INK2_GLUE_T];
#pragma unroll
        for (int t = 0; t < INK2_GLUE_T; ++t) {
            ac[t] = 0.0f;
            am[t] = 0.0f;
        }
        for (int i = i0 + lane; i < i1; i += WARP_SIZE) {
            const float wc = dr[i], wm = dr[n + i];
#pragma unroll
            for (int t = 0; t < INK2_GLUE_T; ++t) {
                if (t < T) {
                    ac[t] += wc * cur[t * cs + i];
                    am[t] += wm * msg[t * ms + i];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < INK2_GLUE_T; ++t) {
            if (t < T) {
                const float vc = warp_reduce_sum(ac[t]);
                const float vm = warp_reduce_sum(am[t]);
                if (lane == 0) {
                    P[t * PT + r * S + chunk] = vc;
                    P[t * PT + (int64_t) R * S + r * S + chunk] = vm;
                }
            }
        }
    }
    if (blockIdx.y == 0 && warp == 0) {
        float sc[INK2_GLUE_T], sm[INK2_GLUE_T];
#pragma unroll
        for (int t = 0; t < INK2_GLUE_T; ++t) {
            sc[t] = 0.0f;
            sm[t] = 0.0f;
        }
        for (int i = i0 + lane; i < i1; i += WARP_SIZE) {
#pragma unroll
            for (int t = 0; t < INK2_GLUE_T; ++t) {
                if (t < T) {
                    const float c = cur[t * cs + i], m = msg[t * ms + i];
                    sc[t] += c * c;
                    sm[t] += m * m;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < INK2_GLUE_T; ++t) {
            if (t < T) {
                const float vc = warp_reduce_sum(sc[t]);
                const float vm = warp_reduce_sum(sm[t]);
                if (lane == 0) {
                    P[t * PT + 2 * (int64_t) R * S + chunk] = vc;
                    P[t * PT + 2 * (int64_t) R * S + S + chunk] = vm;
                }
            }
        }
    }
}

// ---- control gate, part 2: out = cur - tanh(forget . g) cur + tanh(gain . g) msg, one warp per output row
static __global__ void __launch_bounds__(512) k_ink2_ctl_blend(const float * cur, int64_t cs, const float * msg, int64_t ms,
                                                               const float * P, int S, const float * gain,
                                                               const float * forget, float * y, int n, int R, int T,
                                                               float eps) {
    extern __shared__ float gs[]; // [T, R]
    __shared__ float rn[2 * INK2_GLUE_T];
    const int64_t PT = 2 * (int64_t) R * S + 2 * S;
    if (threadIdx.x < 2 * T) {
        const int t = threadIdx.x / 2, m = threadIdx.x % 2;
        const float * ss = P + t * PT + 2 * (int64_t) R * S + m * S;
        float v = 0.0f;
        for (int k = 0; k < S; ++k) {
            v += ss[k];
        }
        rn[threadIdx.x] = rsqrtf(v / n + eps);
    }
    __syncthreads();
    for (int j = threadIdx.x; j < R * T; j += blockDim.x) {
        const int t = j / R, r = j % R;
        const float * dc = P + t * PT + r * S;
        const float * dm = dc + (int64_t) R * S;
        float vc = 0.0f, vm = 0.0f;
        for (int k = 0; k < S; ++k) {
            vc += dc[k];
            vm += dm[k];
        }
        gs[j] = rn[2 * t] * vc + rn[2 * t + 1] * vm;
    }
    __syncthreads();
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int i = blockIdx.x * (blockDim.x / WARP_SIZE) + warp;
    if (i >= n) {
        return;
    }
    const float * gr = gain + (int64_t) i * R;
    const float * fr = forget + (int64_t) i * R;
    float ga[INK2_GLUE_T], fa[INK2_GLUE_T];
#pragma unroll
    for (int t = 0; t < INK2_GLUE_T; ++t) {
        ga[t] = 0.0f;
        fa[t] = 0.0f;
    }
    for (int k = lane; k < R; k += WARP_SIZE) {
        const float wg = gr[k], wf = fr[k];
#pragma unroll
        for (int t = 0; t < INK2_GLUE_T; ++t) {
            if (t < T) {
                ga[t] += wg * gs[t * R + k];
                fa[t] += wf * gs[t * R + k];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < INK2_GLUE_T; ++t) {
        if (t < T) {
            const float gv = tanhf(warp_reduce_sum(ga[t]));
            const float fv = tanhf(warp_reduce_sum(fa[t]));
            if (lane == 0) {
                const float c = cur[t * cs + i];
                y[(int64_t) t * n + i] = (c - fv * c) + gv * msg[t * ms + i];
            }
        }
    }
}

// the control gate with its counts known at compile time (TT tokens, a chunk of CLEN = n / INK2_CTL_S columns, R = RR
// rows): the same sums in the same order as k_ink2_ctl_part and k_ink2_ctl_blend, with every load of a chain issued
// before its first add. Part: the sums of squares ride in warp 0 of blockIdx.y 0's dot loop.
template <int TT, int CLEN>
static __device__ __forceinline__ void ink2_ctl_part_body(const float * cur, int64_t cs, const float * msg, int64_t ms,
                                                          const float * down, float * P, int n, int R) {
    constexpr int S = INK2_CTL_S, NI = (CLEN + WARP_SIZE - 1) / WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int chunk = blockIdx.x;
    const int i0 = chunk * CLEN;
    const int64_t PT = 2 * (int64_t) R * S + 2 * S;
    const int r = blockIdx.y * (blockDim.x / WARP_SIZE) + warp;
    if (r >= R) {
        return;
    }
    const float * dr = down + (int64_t) r * 2 * n;
    float wc[NI], wm[NI], c[NI][TT], m[NI][TT];
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int i = i0 + lane + WARP_SIZE * j;
        if (j * WARP_SIZE + lane < CLEN) {
            wc[j] = dr[i];
            wm[j] = dr[n + i];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                c[j][t] = cur[t * cs + i];
                m[j][t] = msg[t * ms + i];
            }
        }
    }
    float ac[TT], am[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        ac[t] = 0.0f;
        am[t] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        if (j * WARP_SIZE + lane < CLEN) {
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                ac[t] += wc[j] * c[j][t];
                am[t] += wm[j] * m[j][t];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float vc = warp_reduce_sum(ac[t]);
        const float vm = warp_reduce_sum(am[t]);
        if (lane == 0) {
            P[t * PT + r * S + chunk] = vc;
            P[t * PT + (int64_t) R * S + r * S + chunk] = vm;
        }
    }
    if (blockIdx.y == 0 && warp == 0) {
        float sc[TT], sm[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            sc[t] = 0.0f;
            sm[t] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            if (j * WARP_SIZE + lane < CLEN) {
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    sc[t] += c[j][t] * c[j][t];
                    sm[t] += m[j][t] * m[j][t];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float vc = warp_reduce_sum(sc[t]);
            const float vm = warp_reduce_sum(sm[t]);
            if (lane == 0) {
                P[t * PT + 2 * (int64_t) R * S + chunk] = vc;
                P[t * PT + 2 * (int64_t) R * S + S + chunk] = vm;
            }
        }
    }
}

template <int TT, int CLEN>
static __global__ void __launch_bounds__(128) k_ink2_ctl_part_t(const float * cur, int64_t cs, const float * msg,
                                                                int64_t ms, const float * down, float * P, int n, int R) {
    ink2_ctl_part_body<TT, CLEN>(cur, cs, msg, ms, down, P, n, R);
}

// the three input controls of a gated visit in one launch, control z on blockIdx.z: its cur at cur + z cz (cz 0: one
// shared cur), its message at msg + z mz, its partials at P + z pz. The weights are picked with constant selects: an
// array argument indexed by blockIdx.z would be copied to the stack.
static __device__ __forceinline__ const float * ink2_ctl_pick(int z, const float * a, const float * b, const float * c) {
    return z == 0 ? a : (z == 1 ? b : c);
}

template <int TT, int CLEN>
static __global__ void __launch_bounds__(128) k_ink2_ctl_part3_t(const float * cur, int64_t cz, int64_t cs,
                                                                 const float * msg, int64_t mz, int64_t ms,
                                                                 const float * d0, const float * d1, const float * d2,
                                                                 float * P, int64_t pz, int n, int R) {
    const int z = blockIdx.z;
    ink2_ctl_part_body<TT, CLEN>(cur + z * cz, cs, msg + z * mz, ms, ink2_ctl_pick(z, d0, d1, d2), P + z * pz, n, R);
}

// blend (P 16-byte aligned): threads [0, RR TT) sum the dot partials of one (t, r) while threads [RR TT, RR TT + 2 TT) sum the squares of
// one (t, cur | msg), all in one phase; each warp's gain and forget rows and its cur and msg are loaded before it
template <int TT, int RR>
static __device__ __forceinline__ void ink2_ctl_blend_body(const float * cur, int64_t cs, const float * msg, int64_t ms,
                                                           const float * P, const float * gain, const float * forget,
                                                           float * y, int n, float eps) {
    constexpr int S = INK2_CTL_S, NK = RR / WARP_SIZE;
    static_assert(RR % WARP_SIZE == 0 && RR * TT + 2 * TT <= 512 && S % 4 == 0, "ctl_blend_t counts");
    __shared__ float gs[TT * RR];
    __shared__ float rn[2 * TT];
    constexpr int64_t PT = 2 * (int64_t) RR * S + 2 * S;
    const int warp = threadIdx.x / WARP_SIZE, lane = threadIdx.x % WARP_SIZE;
    const int i = blockIdx.x * (blockDim.x / WARP_SIZE) + warp;
    float wg[NK], wf[NK], c[TT], mv[TT];
    if (i < n) {
        const float * gr = gain + (int64_t) i * RR;
        const float * fr = forget + (int64_t) i * RR;
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            wg[k] = gr[lane + WARP_SIZE * k];
            wf[k] = fr[lane + WARP_SIZE * k];
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                c[t] = cur[t * cs + i];
                mv[t] = msg[t * ms + i];
            }
        }
    }
    // TT <= 2: the block first copies the token's partials to shared memory, coalesced, as float4 (each thread's
    // 16 partials are 64 bytes apart, so read straight from L2 they cost a 32-byte sector a float)
    const float * Pb = P;
    if constexpr (TT <= 2) {
        __shared__ float4 ps[TT * PT / 4];
        const float4 * P4 = (const float4 *) P;
        for (int q = threadIdx.x; q < TT * PT / 4; q += blockDim.x) {
            ps[q] = P4[q];
        }
        __syncthreads();
        Pb = (const float *) ps;
    }
    const int j = threadIdx.x;
    float vc = 0.0f, vm = 0.0f;
    if (j < RR * TT) {
        const int t = j / RR, r = j % RR;
        const float4 * dc = (const float4 *) (Pb + t * PT + r * S);
        const float4 * dm = (const float4 *) (Pb + t * PT + (int64_t) RR * S + r * S);
        float4 a[S / 4], b[S / 4];
#pragma unroll
        for (int k = 0; k < S / 4; ++k) {
            a[k] = dc[k];
            b[k] = dm[k];
        }
#pragma unroll
        for (int k = 0; k < S / 4; ++k) {
            vc += a[k].x;
            vc += a[k].y;
            vc += a[k].z;
            vc += a[k].w;
            vm += b[k].x;
            vm += b[k].y;
            vm += b[k].z;
            vm += b[k].w;
        }
    } else if (j < RR * TT + 2 * TT) {
        const int jj = j - RR * TT;
        const int t = jj / 2, m = jj % 2;
        const float4 * ss = (const float4 *) (Pb + t * PT + 2 * (int64_t) RR * S + m * S);
        float4 a[S / 4];
#pragma unroll
        for (int k = 0; k < S / 4; ++k) {
            a[k] = ss[k];
        }
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < S / 4; ++k) {
            v += a[k].x;
            v += a[k].y;
            v += a[k].z;
            v += a[k].w;
        }
        rn[jj] = rsqrtf(v / n + eps);
    }
    __syncthreads();
    if (j < RR * TT) {
        const int t = j / RR;
        gs[j] = rn[2 * t] * vc + rn[2 * t + 1] * vm;
    }
    __syncthreads();
    if (i >= n) {
        return;
    }
    float ga[TT], fa[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        ga[t] = 0.0f;
        fa[t] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < NK; ++k) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            ga[t] += wg[k] * gs[t * RR + lane + WARP_SIZE * k];
            fa[t] += wf[k] * gs[t * RR + lane + WARP_SIZE * k];
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float gv = tanhf(warp_reduce_sum(ga[t]));
        const float fv = tanhf(warp_reduce_sum(fa[t]));
        if (lane == 0) {
            y[(int64_t) t * n + i] = (c[t] - fv * c[t]) + gv * mv[t];
        }
    }
}

template <int TT, int RR>
static __global__ void __launch_bounds__(512) k_ink2_ctl_blend_t(const float * cur, int64_t cs, const float * msg,
                                                                 int64_t ms, const float * P, const float * gain,
                                                                 const float * forget, float * y, int n, float eps) {
    ink2_ctl_blend_body<TT, RR>(cur, cs, msg, ms, P, gain, forget, y, n, eps);
}

// the three controls' blends in one launch (control z on blockIdx.z, as k_ink2_ctl_part3_t); output z at y + z yz
template <int TT, int RR>
static __global__ void __launch_bounds__(512) k_ink2_ctl_blend3_t(const float * cur, int64_t cz, int64_t cs,
                                                                  const float * msg, int64_t mz, int64_t ms,
                                                                  const float * P, int64_t pz, const float * g0,
                                                                  const float * g1, const float * g2, const float * f0,
                                                                  const float * f1, const float * f2, float * y,
                                                                  int64_t yz, int n, float eps) {
    const int z = blockIdx.z;
    ink2_ctl_blend_body<TT, RR>(cur + z * cz, cs, msg + z * mz, ms, P + z * pz, ink2_ctl_pick(z, g0, g1, g2),
                                ink2_ctl_pick(z, f0, f1, f2), y + z * yz, n, eps);
}

// ---- relative-bias table: out[x, h, t] = (x < ext ? proj[:, x] . r[:, h, t] : 0) - sink[h, t]
// one block (x block xb, row ht) of k_ink2_table's grid; rs: d_rel floats of shared memory
static __device__ __forceinline__ void ink2_table_block(const float * proj, const float * r, const float * sink, float * y,
                                                        int d_rel, int ext, int ht, int xb, float * rs) {
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        rs[d] = r[(int64_t) ht * d_rel + d];
    }
    __syncthreads();
    const int x = xb * blockDim.x + threadIdx.x;
    if (x > ext) {
        return;
    }
    float acc = 0.0f;
    if (x < ext) {
        const float * pr = proj + (int64_t) x * d_rel;
        if (d_rel == 16) {
            float4 p[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j] = __ldg((const float4 *) pr + j);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc += p[j].x * rs[4 * j] + p[j].y * rs[4 * j + 1] + p[j].z * rs[4 * j + 2] + p[j].w * rs[4 * j + 3];
            }
        } else {
            for (int d = 0; d < d_rel; ++d) {
                acc += pr[d] * rs[d];
            }
        }
    }
    y[(int64_t) ht * (ext + 1) + x] = acc - sink[ht];
}

static __global__ void k_ink2_table(const float * proj, const float * r, const float * sink, float * y, int d_rel, int ext,
                                    int HT) {
    extern __shared__ float rs[]; // [d_rel]
    ink2_table_block(proj, r, sink, y, d_rel, ext, blockIdx.y, blockIdx.x, rs);
}

// ---- soft-capped SwiGLU: softcap(g, 4) * sigmoid(g) * softcap(u, 25)
static __global__ void k_ink2_swiglu(const float * gu, float * y, int n_ff, int64_t n) {
    const int64_t j = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) {
        return;
    }
    const int64_t col = j / n_ff, i = j - col * n_ff;
    const float g = gu[col * 2 * n_ff + i], u = gu[col * 2 * n_ff + n_ff + i];
    const float gc = tanhf(g * 0.25f) * 4.0f;
    const float uc = tanhf(u * (1.0f / 25.0f)) * 25.0f;
    y[j] = (gc * ink2_sigmoid(g)) * uc;
}

// ---- router: the n_used experts of largest sigmoid(logit) + bias, in descending order, one warp per token
#define INK2_TOPK_PER_LANE 8
static __global__ void k_ink2_topk(const float * logits, const float * bias, int32_t * ids, int n_exp, int n_used, int T) {
    const int t = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (t >= T) {
        return;
    }
    float v[INK2_TOPK_PER_LANE];
#pragma unroll
    for (int j = 0; j < INK2_TOPK_PER_LANE; ++j) {
        const int e = j * WARP_SIZE + lane;
        v[j] = e < n_exp ? ink2_sigmoid(logits[(int64_t) t * n_exp + e]) + bias[e] : -INFINITY;
    }
    for (int k = 0; k < n_used; ++k) {
        float best = -INFINITY;
        int bi = INT_MAX;
#pragma unroll
        for (int j = 0; j < INK2_TOPK_PER_LANE; ++j) {
            const int e = j * WARP_SIZE + lane;
            if (e < n_exp && (v[j] > best || (v[j] == best && e < bi))) {
                best = v[j];
                bi = e;
            }
        }
#pragma unroll
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o);
            const int   oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ob > best || (ob == best && oi < bi)) {
                best = ob;
                bi = oi;
            }
        }
        if (bi % WARP_SIZE == lane) {
#pragma unroll
            for (int j = 0; j < INK2_TOPK_PER_LANE; ++j) {
                if (j == bi / WARP_SIZE) {
                    v[j] = -INFINITY;
                }
            }
        }
        if (lane == 0) {
            ids[t * n_used + k] = bi;
        }
    }
}

// ---- expert outputs times their normalized router weights, summed over the slots
static __global__ void k_ink2_slotsum(const float * dn, const float * logits, const int32_t * ids, float * y, int n,
                                      int n_used, int n_exp, float scale) {
    __shared__ float wt[32];
    const int t = blockIdx.y;
    if (threadIdx.x == 0) {
        float p[32];
        float sum = 0.0f;
        for (int s = 0; s < n_used; ++s) {
            p[s] = ink2_sigmoid(logits[(int64_t) t * n_exp + ids[t * n_used + s]]);
            sum += p[s];
        }
        sum = sum * 1.0f + 1e-20f;
        for (int s = 0; s < n_used; ++s) {
            wt[s] = (p[s] / sum) * scale;
        }
    }
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float * d = dn + (int64_t) t * n_used * n + i;
    float acc = d[0] * wt[0];
    for (int s = 1; s < n_used; ++s) {
        acc += d[(int64_t) s * n] * wt[s];
    }
    y[(int64_t) t * n + i] = acc;
}

// the slot sum with NU slots known at compile time: the same sums in the same order as k_ink2_slotsum, the router's
// loads and each thread's slot loads all issued before the first add
template <int NU>
static __global__ void k_ink2_slotsum_t(const float * dn, const float * logits, const int32_t * ids, float * y, int n,
                                        int n_exp, float scale) {
    __shared__ float wt[NU];
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float * d = dn + (int64_t) t * NU * n + i;
    float dv[NU];
    if (i < n) {
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            dv[s] = d[(int64_t) s * n];
        }
    }
    if (threadIdx.x == 0) {
        int id[NU];
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            id[s] = ids[t * NU + s];
        }
        float l[NU];
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            l[s] = logits[(int64_t) t * n_exp + id[s]];
        }
        float p[NU];
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            p[s] = ink2_sigmoid(l[s]);
            sum += p[s];
        }
        sum = sum * 1.0f + 1e-20f;
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            wt[s] = (p[s] / sum) * scale;
        }
    }
    __syncthreads();
    if (i >= n) {
        return;
    }
    // the first product rounded on its own, as the loop-carried original computes it: unrolled, a plain product would
    // contract with the second into fma(d0, w0, d1 w1)
    float acc = __fmul_rn(dv[0], wt[0]);
#pragma unroll
    for (int s = 1; s < NU; ++s) {
        acc += dv[s] * wt[s];
    }
    y[(int64_t) t * n + i] = acc;
}

// GGML_INK2_GLUE_RT=<mask>: the runtime-count original kernels in place of the templated ones, 1 ctl_part, 2 ctl_blend,
// 4 slotsum, 8 the one-kernel depth mix (15 all)
static int ink2_glue_rt_mask() {
    static const int rt = getenv("GGML_INK2_GLUE_RT") ? atoi(getenv("GGML_INK2_GLUE_RT")) : 0;
    return rt;
}

// ---- causal 4-tap convolution with residual, dynamic per-head taps, and the state snapshots; one thread a channel
// threads a block of the convolution kernels: 64 spreads a 2304-channel convolution over 36 SMs (128: 18), as these
// one-token kernels are bound by load latency; GGML_INK2_CONV_NT=32/128 for testing
static int ink2_conv_nt() {
    static const int nt = getenv("GGML_INK2_CONV_NT") ? atoi(getenv("GGML_INK2_CONV_NT")) : 64;
    return nt;
}

struct ink2_conv_args {
    float * snap[4];
};

static __device__ __forceinline__ void ink2_conv_chan(const float * cur, const float * past, int64_t ps,
                                                      const float * kern, const float * dyn, int n_heads,
                                                      const ink2_conv_args & sa, int n_snap, float * y, int C, int T,
                                                      float scale, int c, const float * res = nullptr,
                                                      const float * x0 = nullptr) {
    float x[3 + INK2_GLUE_T];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        x[j] = past[c * ps + j];
    }
#pragma unroll
    for (int t = 0; t < INK2_GLUE_T; ++t) {
        x[3 + t] = t < T ? (x0 && t == 0 ? *x0 : cur[(int64_t) t * C + c]) : 0.0f;
    }
    float k[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        k[j] = kern[c * 4 + j];
    }
    const int h = dyn ? c / (C / n_heads) : 0;
#pragma unroll
    for (int t = 0; t < INK2_GLUE_T; ++t) {
        if (t < T) {
            float o = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o += x[t + j] * k[j];
            }
            if (dyn) {
                const float * dt = dyn + ((int64_t) t * n_heads + h) * 4;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    o += x[t + 3 - lag] * dt[lag];
                }
            }
            // the residual added to the rounded output, as the separate ggml_add(res, conv) did (no contraction)
            const float v = __fmul_rn(x[3 + t] + o, scale);
            y[(int64_t) t * C + c] = res ? __fadd_rn(res[(int64_t) t * C + c], v) : v;
        }
    }
    for (int s = 0; s < n_snap; ++s) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < 3 + INK2_GLUE_T; ++q) {
                if (q == T - s + j) {
                    v = x[q];
                }
            }
            sa.snap[s][c * 3 + j] = v;
        }
    }
}

static __global__ void k_ink2_conv(const float * cur, const float * past, int64_t ps, const float * kern,
                                   const float * dyn, int n_heads, const ink2_conv_args sa, int n_snap, float * y,
                                   int C, int T, float scale, const float * res) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    ink2_conv_chan(cur, past, ps, kern, dyn, n_heads, sa, n_snap, y, C, T, scale, c, res);
}

// one token: the MoE slot sum (k_ink2_slotsum_t<NU>'s weights and sums, in its order) as the convolution's input,
// then the convolution, its state snapshot and the residual, in one launch; the slot sum never goes to memory
template <int NU>
static __global__ void k_ink2_slotsum_conv(const float * dn, const float * logits, const int32_t * ids, int n_exp,
                                           float ss_scale, const float * past, int64_t ps, const float * kern,
                                           const ink2_conv_args sa, int n_snap, float * y, int C, float scale,
                                           const float * res) {
    __shared__ float wt[NU];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const float * d = dn + c;
    float dv[NU];
    if (c < C) {
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            dv[s] = d[(int64_t) s * C];
        }
    }
    if (threadIdx.x == 0) {
        int id[NU];
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            id[s] = ids[s];
        }
        float l[NU];
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            l[s] = logits[id[s]];
        }
        float p[NU];
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            p[s] = ink2_sigmoid(l[s]);
            sum += p[s];
        }
        sum = sum * 1.0f + 1e-20f;
#pragma unroll
        for (int s = 0; s < NU; ++s) {
            wt[s] = (p[s] / sum) * ss_scale;
        }
    }
    __syncthreads();
    if (c >= C) {
        return;
    }
    float acc = __fmul_rn(dv[0], wt[0]);
#pragma unroll
    for (int s = 1; s < NU; ++s) {
        acc += dv[s] * wt[s];
    }
    ink2_conv_chan(nullptr, past, ps, kern, nullptr, 1, sa, n_snap, y, C, 1, scale, c, res, &acc);
}

// the K and V convolutions of one layer visit (same channel count, scale and snapshot count) in one launch: set
// blockIdx.y
struct ink2_conv2_set {
    const float * cur, * past, * kern, * dyn;
    float * y;
    int64_t ps;
    int n_heads;
    ink2_conv_args sa;
};

struct ink2_conv2_args {
    ink2_conv2_set s[2];
};

static __global__ void k_ink2_conv2(const ink2_conv2_args a, int n_snap, int C, int T, float scale) {
    const ink2_conv2_set & s = a.s[blockIdx.y];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    ink2_conv_chan(s.cur, s.past, s.ps, s.kern, s.dyn, s.n_heads, s.sa, n_snap, s.y, C, T, scale, c);
}

// ---- prefill convolution (any T; flag 0x800): one thread a channel and INK2_CONV_PF_RUN tokens of a block row. The
// first row reads the 3 inputs before its tokens from the past, the others from cur, and writes the state snapshot
// after its own reads of the past (the same channel's memory). Bitwise to the op chain it replaces: ssm_conv's taps
// from 0 in ascending order (fmaf), its bias (0), then the dynamic taps as separately rounded products and sums,
// the scale, and the residual.
#define INK2_CONV_PF_RUN 32
static __global__ void k_ink2_conv_pf(const float * cur, const float * past, int64_t ps, const float * kern,
                                      const float * dyn, int n_heads, const ink2_conv_args sa, int n_snap, float * y,
                                      int C, int T, float scale, const float * res) {
    const int c  = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * INK2_CONV_PF_RUN;
    if (c >= C) {
        return;
    }
    // x[k]: the padded input (3 past inputs, then cur) at token t0 - 3 + k
    float x[3 + INK2_CONV_PF_RUN];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        x[j] = t0 == 0 ? past[c * ps + j] : cur[(int64_t) (t0 - 3 + j) * C + c];
    }
#pragma unroll
    for (int i = 0; i < INK2_CONV_PF_RUN; ++i) {
        x[3 + i] = t0 + i < T ? cur[(int64_t) (t0 + i) * C + c] : 0.0f;
    }
    if (blockIdx.y == 0) {
        for (int s = 0; s < n_snap; ++s) {
            for (int j = 0; j < 3; ++j) {
                sa.snap[s][c * 3 + j] = cur[(int64_t) (T - s + j - 3) * C + c];
            }
        }
    }
    float k[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        k[j] = kern[c * 4 + j];
    }
    const int h = dyn ? c / (C / n_heads) : 0;
#pragma unroll
    for (int i = 0; i < INK2_CONV_PF_RUN; ++i) {
        const int t = t0 + i;
        if (t < T) {
            float o = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o = fmaf(x[i + j], k[j], o);
            }
            o += 0.0f; // ssm_conv's bias
            if (dyn) {
                const float * dt = dyn + ((int64_t) t * n_heads + h) * 4;
#pragma unroll
                for (int lag = 0; lag < 4; ++lag) {
                    o = __fadd_rn(o, __fmul_rn(x[i + 3 - lag], dt[lag]));
                }
            }
            const float v = __fmul_rn(__fadd_rn(x[i + 3], o), scale);
            y[(int64_t) t * C + c] = res ? __fadd_rn(res[(int64_t) t * C + c], v) : v;
        }
    }
}

// ---- two f16 cache stores (the K and V set_rows of one layer visit) in one launch: store blockIdx.y; each element
// converted as k_set_rows converts it
struct ink2_set_rows_set {
    const float * src;
    const void  * idx;
    half        * dst;
    int64_t       s01, s10, s1; // src row, idx and dst row strides, in elements
    int           n, rows, idx64;
};

struct ink2_set_rows2_args {
    ink2_set_rows_set s[2];
};

static __device__ __forceinline__ void ink2_set_rows_elem(const ink2_set_rows_set & s, const int64_t i) {
    if (i >= (int64_t) s.n * s.rows) {
        return;
    }
    const int64_t i00 = i % s.n, i01 = i / s.n;
    const int64_t dst_row = s.idx64 ? ((const int64_t *) s.idx)[i01 * s.s10] : ((const int32_t *) s.idx)[i01 * s.s10];
    s.dst[dst_row * s.s1 + i00] = ggml_cuda_cast<half>(s.src[i01 * s.s01 + i00]);
}

static __global__ void k_ink2_set_rows2(const ink2_set_rows2_args a) {
    ink2_set_rows_elem(a.s[blockIdx.y], (int64_t) blockDim.x * blockIdx.x + threadIdx.x);
}

// one-token decode: the bias table and the K/V cache stores in one launch (INK2_GLUE_TABLE_SR2). Blocks
// [0, ntx * HT) are k_ink2_table's (xb, ht) blocks; then nsr blocks of each store (k_ink2_set_rows2's blockIdx.x, y)
struct ink2_table_sr2_args {
    const float * proj, * r, * sink;
    float       * y;
    int           d_rel, ext, ntx, HT, nsr;
    ink2_set_rows2_args sr;
};

static __global__ void __launch_bounds__(256) k_ink2_table_sr2(const ink2_table_sr2_args a) {
    extern __shared__ float rs[]; // [d_rel]
    const int bx = blockIdx.x, nt = a.ntx * a.HT;
    if (bx < nt) {
        ink2_table_block(a.proj, a.r, a.sink, a.y, a.d_rel, a.ext, bx / a.ntx, bx % a.ntx, rs);
        return;
    }
    const int b = bx - nt;
    const int z = b >= a.nsr ? 1 : 0;
    ink2_set_rows_elem(a.sr.s[z], (int64_t) blockDim.x * (b - z * a.nsr) + threadIdx.x);
}

static int64_t ink2_row_stride(const ggml_tensor * t) {
    GGML_ASSERT(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float));
    return t->ne[1] > 1 ? (int64_t) (t->nb[1] / sizeof(float)) : t->ne[0];
}

// The depth mix's output product for one query (n_q = 1, S even, S <= 64) in mul_mat_vec_f<float, float, 1, 32>'s
// arithmetic, which is what ggml_cuda_mul_mat runs for it on sm_60: the warp's lane l < S/2 takes the pair k = 2l, 2l+1
// (x and the scores), accumulates the two products from +0 in that order (ggml_cuda_mad), then the warp's xor
// butterfly folds at 16, 8, 4, 2, 1. One thread per (e, t) replays that tree on the states in their own layout
// (states [n, S, T]), so no transposed copy is made. Bitwise to the mul_mat it replaces.
// The same butterfly, evaluated depth-first: W<O, L> is lane L's value after the folds at offsets 16 .. O, so
// W<O, L> = W<2O, L> + W<2O, L + O> and W<1, 0> is the warp's sum. Each subtree is computed in registers as the
// recursion reaches it; the 32-entry array of k_ink2_mix_mv_arr sat in local memory instead.
template <int O, int L>
struct ink2_mix_tree {
    static __device__ __forceinline__ float f(const float * x, const float * q, int64_t n, int S) {
        return __fadd_rn(ink2_mix_tree<2 * O, L>::f(x, q, n, S), ink2_mix_tree<2 * O, L + O>::f(x, q, n, S));
    }
};
template <int L>
struct ink2_mix_tree<32, L> {
    static __device__ __forceinline__ float f(const float * x, const float * q, int64_t n, int S) {
        float a = 0.0f;
        if (2*L < S) {
            a = __fmaf_rn(x[(int64_t) (2*L)*n],   q[2*L],   a);
            a = __fmaf_rn(x[(int64_t) (2*L+1)*n], q[2*L+1], a);
        }
        return a;
    }
};

// Four queries (S = 2 only): the K = 2 product of the cuBLAS mul_mat that the four-query mix ran before. cuBLAS rounds
// each product and sums them from +0 (no fma): bitwise to it for T = 4, 9, 508, 512, 1024 (zero-injected states too).
static __device__ __forceinline__ float ink2_mix_pair(const float * x, const float * q, int64_t n) {
    return __fadd_rn(__fadd_rn(0.0f, __fmul_rn(x[0], q[0])), __fmul_rn(x[n], q[1]));
}

// NQ queries per token: scores [S, NQ, T], output [n, T, NQ] (query k's rows at (k*T + t)*n)
static __global__ void __launch_bounds__(256) k_ink2_mix_mv(const float * s, const float * p, float * y, int n,
                                                             int64_t NT, int S, int NQ, int T) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NT) {
        return;
    }
    const int64_t e = idx % n;
    const int64_t t = idx / n;
    const float * x = s + t * S * n + e; // x[k*n]: state k of row e
    for (int k = 0; k < NQ; ++k) {
        const float * q = p + (t * NQ + k) * S; // the scores of token t, query k
        y[((int64_t) k * T + t) * n + e] = NQ == 4 ? ink2_mix_pair(x, q, n) : ink2_mix_tree<1, 0>::f(x, q, n, S);
    }
}

// The product for an odd state count (S <= 7): one thread per (e, t) sums the products left to right from +0.
static __global__ void __launch_bounds__(256) k_ink2_mix_mv_odd(const float * s, const float * p, float * y, int n,
                                                                 int64_t NT, int S, int NQ, int T) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NT) {
        return;
    }
    const int64_t e = idx % n;
    const int64_t t = idx / n;
    const float * x = s + t * S * n + e; // x[k*n]: state k of row e
    for (int qk = 0; qk < NQ; ++qk) {
        const float * q = p + (t * NQ + qk) * S; // the scores of token t, query qk
        float a = 0.0f;
        for (int k = 0; k < S; ++k) {
            a = __fadd_rn(a, __fmul_rn(x[(int64_t) k*n], q[k]));
        }
        y[((int64_t) qk * T + t) * n + e] = a;
    }
}

// INK2_MIX_MV_ARR=1: the array form of the same tree (leave-one-out control)
static __global__ void __launch_bounds__(256) k_ink2_mix_mv_arr(const float * s, const float * p, float * y, int n,
                                                                 int64_t NT, int S, int NQ, int T) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NT) {
        return;
    }
    const int64_t e = idx % n;
    const int64_t t = idx / n;
    const float * x = s + t * S * n + e; // x[k*n]: state k of row e
    for (int qk = 0; qk < NQ; ++qk) {
        const float * q = p + (t * NQ + qk) * S; // the scores of token t, query qk
        float v[32];
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            float a = 0.0f;
            if (2*l < S) {
                a = __fmaf_rn(x[(int64_t) (2*l)*n],   q[2*l],   a);
                a = __fmaf_rn(x[(int64_t) (2*l+1)*n], q[2*l+1], a);
            }
            v[l] = a;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
            for (int l = 0; l < off; ++l) {
                v[l] = __fadd_rn(v[l], v[l + off]);
            }
        }
        y[((int64_t) qk * T + t) * n + e] = v[0];
    }
}

void ggml_cuda_op_ink2_glue(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int op = ggml_get_op_params_i32(dst, 0);
    const int i0 = ggml_get_op_params_i32(dst, 1);
    const float f0 = ggml_get_op_params_f32(dst, 2);
    cudaStream_t stream = ctx.stream();
    ggml_tensor ** src = dst->src;
    float * y = (float *) dst->data;

    switch (op) {
        case GGML_INK2_GLUE_CLIP: {
            const ggml_tensor * x = src[0];
            GGML_ASSERT(ggml_is_contiguous(x) && x->ne[0] <= 4 * WARP_SIZE);
            const int d = x->ne[0], H = x->ne[1];
            const int rows = (int) (ggml_nelements(x) / d);
            const float * sc = src[1] ? (const float *) src[1]->data : nullptr;
            const int sc_n = src[1] ? (int) ggml_nelements(src[1]) : 0;
            GGML_ASSERT(!sc || sc_n == d || sc_n == d * H);
            const float * tau = src[2] ? (const float *) src[2]->data : nullptr;
            const int threads = 256, rpb = threads / WARP_SIZE;
            k_ink2_clip<<<(rows + rpb - 1) / rpb, threads, 0, stream>>>((const float *) x->data, sc, sc_n, tau, y, d, H,
                                                                        rows, f0);
        } break;
        case GGML_INK2_GLUE_CLIP3: {
            ink2_clip3_args a = {};
            const int threads = 256, rpb = threads / WARP_SIZE;
            int max_rows = 0;
            int64_t off = 0;
            for (int i = 0; i < 3; ++i) {
                const ggml_tensor * x = src[3 * i], * sct = src[3 * i + 1], * taut = src[3 * i + 2];
                GGML_ASSERT(ggml_is_contiguous(x) && x->ne[0] <= 4 * WARP_SIZE);
                ink2_clip_set & c = a.c[i];
                c.x    = (const float *) x->data;
                c.sc   = sct ? (const float *) sct->data : nullptr;
                c.sc_n = sct ? (int) ggml_nelements(sct) : 0;
                c.tau  = taut ? (const float *) taut->data : nullptr;
                c.y    = y + off;
                c.d    = x->ne[0];
                c.H    = x->ne[1];
                c.rows = (int) (ggml_nelements(x) / c.d);
                c.thr  = ggml_get_op_params_f32(dst, 3 + i);
                GGML_ASSERT(!c.sc || c.sc_n == c.d || c.sc_n == c.d * c.H);
                off += ggml_nelements(x);
                max_rows = std::max(max_rows, c.rows);
            }
            GGML_ASSERT(off == ggml_nelements(dst));
            k_ink2_clip3<<<dim3((max_rows + rpb - 1) / rpb, 3), threads, 0, stream>>>(a);
        } break;
        case GGML_INK2_GLUE_SET_ROWS2: {
            ink2_set_rows2_args a = {};
            int64_t n_max = 0;
            for (int z = 0; z < 2; ++z) {
                const ggml_tensor * rows = src[3 * z], * idx = src[3 * z + 1], * cache = src[3 * z + 2];
                GGML_ASSERT(rows->type == GGML_TYPE_F32 && cache->type == GGML_TYPE_F16 && rows->nb[0] == sizeof(float));
                GGML_ASSERT(idx->type == GGML_TYPE_I64 || idx->type == GGML_TYPE_I32);
                GGML_ASSERT(rows->ne[0] == cache->ne[0] && rows->ne[1] == idx->ne[0] && cache->nb[0] == sizeof(half));
                GGML_ASSERT(rows->ne[2] == 1 && rows->ne[3] == 1 && cache->ne[2] == 1 && cache->ne[3] == 1);
                GGML_ASSERT(idx->ne[1] == 1 && idx->ne[2] == 1 && idx->ne[3] == 1);
                ink2_set_rows_set & st = a.s[z];
                st.src   = (const float *) rows->data;
                st.idx   = idx->data;
                st.dst   = (half *) cache->data;
                st.s01   = (int64_t) (rows->nb[1] / sizeof(float));
                st.s10   = (int64_t) (idx->nb[0] / ggml_element_size(idx));
                st.s1    = (int64_t) (cache->nb[1] / sizeof(half));
                st.n     = (int) rows->ne[0];
                st.rows  = (int) rows->ne[1];
                st.idx64 = idx->type == GGML_TYPE_I64;
                n_max = std::max(n_max, (int64_t) st.n * st.rows);
            }
            k_ink2_set_rows2<<<dim3((unsigned) ((n_max + 255) / 256), 2), 256, 0, stream>>>(a);
        } break;
        case GGML_INK2_GLUE_MIX: {
            const ggml_tensor * q = src[0];
            const int n = q->ne[0];
            // i0 > 0: groups of i0 queries (one loop pass's per-layer message queries), each mixed as its own call
            const int NQ_all = (int) (ggml_nelements(q) / n);
            const int NQ = i0 > 0 ? i0 : NQ_all, G = NQ_all / NQ;
            GGML_ASSERT(ggml_is_contiguous(q) && NQ <= INK2_MIX_Q && G * NQ == NQ_all);
            ink2_mix_args a = {};
            int S = 0;
            for (int i = 1; i < GGML_MAX_SRC && src[i]; ++i) {
                GGML_ASSERT(S < INK2_MIX_S && src[i]->ne[0] == n);
                a.s[S]  = (const float *) src[i]->data;
                a.st[S] = ink2_row_stride(src[i]);
                ++S;
            }
            const int T = dst->ne[1];
            GGML_ASSERT(T <= INK2_GLUE_T);
            const float scale = 1.0f / sqrtf((float) n);
            if (!(ink2_glue_rt_mask() & 8) && n <= 32 * INK2_MIX_W * INK2_MIX_J) {
                ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) G * T * INK2_MIX_W * INK2_MIX_NP);
                k_ink2_mix_part<<<dim3(INK2_MIX_W, T, G), 128, 0, stream>>>(a, (const float *) q->data, part.get(), n, S, NQ);
                k_ink2_mix_out<<<dim3((n + 127) / 128, T, G), 128, 0, stream>>>(a, part.get(), y, n, T, S, NQ, 1e-6f, scale);
                break;
            }
            for (int g = 0; g < G; ++g) {
                k_ink2_mix<<<dim3(8, T), 512, 0, stream>>>(a, (const float *) q->data + (int64_t) g * NQ * n,
                                                            y + (int64_t) g * NQ * T * n, n, T, S, NQ, 1e-6f, scale);
            }
        } break;
        case GGML_INK2_GLUE_MIX_MV: {
            const ggml_tensor * st = src[0];
            const ggml_tensor * sc = src[1];
            const int n = st->ne[0], S = st->ne[1], T = st->ne[2], NQ = dst->ne[2];
            GGML_ASSERT(st->type == GGML_TYPE_F32 && ggml_is_contiguous(st) && ggml_is_contiguous(sc));
            GGML_ASSERT((S % 2 == 0 && S <= 64) || (S % 2 == 1 && S <= 7));
            GGML_ASSERT(NQ >= 1 && NQ <= 4 && (NQ <= 3 || S == 2) && sc->ne[0] == S && sc->ne[1] == NQ && sc->ne[2] == T);
            GGML_ASSERT(dst->ne[1] == T && dst->ne[0] == n);
            const int64_t NT = (int64_t) n * T;
            static const bool mix_mv_arr = getenv("INK2_MIX_MV_ARR") != nullptr;
            if (S % 2 == 1) {
                k_ink2_mix_mv_odd<<<(unsigned) ((NT + 255) / 256), 256, 0, stream>>>(
                    (const float *) st->data, (const float *) sc->data, y, n, NT, S, NQ, T);
            } else if (mix_mv_arr && NQ <= 3) { // the four-query pair is k_ink2_mix_mv's only
                k_ink2_mix_mv_arr<<<(unsigned) ((NT + 255) / 256), 256, 0, stream>>>(
                    (const float *) st->data, (const float *) sc->data, y, n, NT, S, NQ, T);
            } else {
                k_ink2_mix_mv<<<(unsigned) ((NT + 255) / 256), 256, 0, stream>>>(
                    (const float *) st->data, (const float *) sc->data, y, n, NT, S, NQ, T);
            }
        } break;
        case GGML_INK2_GLUE_CTL_DOWN: {
            if (i0 & 0x100) {
                // the three input controls of a gated visit: srcs cur (its three slices when i0 & 0x200, else one
                // shared row set), the messages (control z reads slice (i0 & 0xff) + z) and the three downs
                const ggml_tensor * cur = src[0], * msgs = src[1];
                const int n = cur->ne[0], T = cur->ne[1], R = src[2]->ne[1];
                GGML_ASSERT(T <= INK2_GLUE_T && dst->ne[0] == 2 * R * INK2_CTL_S + 2 * INK2_CTL_S && dst->ne[2] == 3);
                for (int z = 0; z < 3; ++z) {
                    GGML_ASSERT(src[2 + z]->ne[0] == 2 * n && src[2 + z]->ne[1] == R && ggml_is_contiguous(src[2 + z]));
                }
                GGML_ASSERT(cur->nb[0] == sizeof(float) && msgs->nb[0] == sizeof(float) && msgs->ne[0] == n);
                const float * cd = (const float *) cur->data;
                const float * md = (const float *) msgs->data + (int64_t) (i0 & 0xff) * (msgs->nb[2] / sizeof(float));
                const int64_t cz = (i0 & 0x200) ? (int64_t) (cur->nb[2] / sizeof(float)) : 0;
                const int64_t mz = (int64_t) (msgs->nb[2] / sizeof(float));
                const int64_t cs = ink2_row_stride(cur), ms = ink2_row_stride(msgs);
                const int64_t pz = (int64_t) (dst->nb[2] / sizeof(float));
                const float * d0 = (const float *) src[2]->data, * d1 = (const float *) src[3]->data;
                const float * d2 = (const float *) src[4]->data;
                const int wpb = 4;
                if (!(ink2_glue_rt_mask() & 1) && n == 2304) {
                    constexpr int CLEN = 2304 / INK2_CTL_S;
                    const dim3 grid(INK2_CTL_S, (R + wpb - 1) / wpb, 3);
                    const int nt = wpb * WARP_SIZE;
                    switch (T) {
                        case 1: k_ink2_ctl_part3_t<1, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                        case 2: k_ink2_ctl_part3_t<2, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                        case 3: k_ink2_ctl_part3_t<3, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                        case 4: k_ink2_ctl_part3_t<4, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                        case 5: k_ink2_ctl_part3_t<5, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                        case 6: k_ink2_ctl_part3_t<6, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                        case 7: k_ink2_ctl_part3_t<7, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                        default: k_ink2_ctl_part3_t<8, CLEN><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, d0, d1, d2, y, pz, n, R); break;
                    }
                    break;
                }
                const float * dz[3] = { d0, d1, d2 };
                for (int z = 0; z < 3; ++z) {
                    k_ink2_ctl_part<<<dim3(INK2_CTL_S, (R + wpb - 1) / wpb), wpb * WARP_SIZE, 0, stream>>>(
                        cd + z * cz, cs, md + z * mz, ms, dz[z], y + z * pz, n, R, T);
                }
                break;
            }
            const ggml_tensor * cur = src[0], * msg = src[1], * down = src[2];
            const int n = cur->ne[0], T = cur->ne[1], R = down->ne[1];
            GGML_ASSERT(T <= INK2_GLUE_T && down->ne[0] == 2 * n && ggml_is_contiguous(down));
            GGML_ASSERT(dst->ne[0] == 2 * R * INK2_CTL_S + 2 * INK2_CTL_S);
            const int wpb = 4;
            const dim3 grid(INK2_CTL_S, (R + wpb - 1) / wpb);
            if (!(ink2_glue_rt_mask() & 1) && n == 2304) {
                constexpr int CLEN = 2304 / INK2_CTL_S;
                const float * cd = (const float *) cur->data, * md = (const float *) msg->data;
                const float * dd = (const float *) down->data;
                const int64_t cs = ink2_row_stride(cur), ms = ink2_row_stride(msg);
                switch (T) {
                    case 1: k_ink2_ctl_part_t<1, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                    case 2: k_ink2_ctl_part_t<2, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                    case 3: k_ink2_ctl_part_t<3, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                    case 4: k_ink2_ctl_part_t<4, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                    case 5: k_ink2_ctl_part_t<5, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                    case 6: k_ink2_ctl_part_t<6, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                    case 7: k_ink2_ctl_part_t<7, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                    default: k_ink2_ctl_part_t<8, CLEN><<<grid, wpb * WARP_SIZE, 0, stream>>>(cd, cs, md, ms, dd, y, n, R); break;
                }
                break;
            }
            k_ink2_ctl_part<<<dim3(INK2_CTL_S, (R + wpb - 1) / wpb), wpb * WARP_SIZE, 0, stream>>>(
                (const float *) cur->data, ink2_row_stride(cur), (const float *) msg->data, ink2_row_stride(msg),
                (const float *) down->data, y, n, R, T);
        } break;
        case GGML_INK2_GLUE_CTL_BLEND: {
            if (i0 & 0x100) {
                // the three controls' blends: srcs cur and the messages as for CTL_DOWN, the batched partials, the
                // three gains, the three forgets; output z at slice z of dst [n, T, 3]
                const ggml_tensor * cur = src[0], * msgs = src[1], * g = src[2];
                const int n = cur->ne[0], T = cur->ne[1], R = src[3]->ne[0];
                GGML_ASSERT(T <= INK2_GLUE_T && g->ne[0] == 2 * R * INK2_CTL_S + 2 * INK2_CTL_S && g->ne[2] == 3);
                GGML_ASSERT(ggml_is_contiguous(g) && dst->ne[2] == 3 && ggml_is_contiguous(dst));
                for (int z = 0; z < 3; ++z) {
                    GGML_ASSERT(src[3 + z]->ne[0] == R && src[3 + z]->ne[1] == n && ggml_is_contiguous(src[3 + z]));
                    GGML_ASSERT(src[6 + z]->ne[0] == R && ggml_is_contiguous(src[6 + z]));
                }
                GGML_ASSERT(cur->nb[0] == sizeof(float) && msgs->nb[0] == sizeof(float) && msgs->ne[0] == n);
                const float * cd = (const float *) cur->data;
                const float * md = (const float *) msgs->data + (int64_t) (i0 & 0xff) * (msgs->nb[2] / sizeof(float));
                const int64_t cz = (i0 & 0x200) ? (int64_t) (cur->nb[2] / sizeof(float)) : 0;
                const int64_t mz = (int64_t) (msgs->nb[2] / sizeof(float));
                const int64_t cs = ink2_row_stride(cur), ms = ink2_row_stride(msgs);
                const int64_t pz = (int64_t) (g->nb[2] / sizeof(float)), yz = (int64_t) (dst->nb[2] / sizeof(float));
                const float * gd = (const float *) g->data;
                const float * g0 = (const float *) src[3]->data, * g1 = (const float *) src[4]->data;
                const float * g2 = (const float *) src[5]->data;
                const float * f0 = (const float *) src[6]->data, * f1 = (const float *) src[7]->data;
                const float * f2 = (const float *) src[8]->data;
                const int wpb = 16;
                if (!(ink2_glue_rt_mask() & 2) && R == 64 && T < 8 && (uintptr_t) gd % 16 == 0 && pz % 4 == 0) {
                    const dim3 grid((n + wpb - 1) / wpb, 1, 3);
                    const int nt = wpb * WARP_SIZE;
                    switch (T) {
                        case 1: k_ink2_ctl_blend3_t<1, 64><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, gd, pz, g0, g1, g2, f0, f1, f2, y, yz, n, 1e-6f); break;
                        case 2: k_ink2_ctl_blend3_t<2, 64><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, gd, pz, g0, g1, g2, f0, f1, f2, y, yz, n, 1e-6f); break;
                        case 3: k_ink2_ctl_blend3_t<3, 64><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, gd, pz, g0, g1, g2, f0, f1, f2, y, yz, n, 1e-6f); break;
                        case 4: k_ink2_ctl_blend3_t<4, 64><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, gd, pz, g0, g1, g2, f0, f1, f2, y, yz, n, 1e-6f); break;
                        case 5: k_ink2_ctl_blend3_t<5, 64><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, gd, pz, g0, g1, g2, f0, f1, f2, y, yz, n, 1e-6f); break;
                        case 6: k_ink2_ctl_blend3_t<6, 64><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, gd, pz, g0, g1, g2, f0, f1, f2, y, yz, n, 1e-6f); break;
                        default: k_ink2_ctl_blend3_t<7, 64><<<grid, nt, 0, stream>>>(cd, cz, cs, md, mz, ms, gd, pz, g0, g1, g2, f0, f1, f2, y, yz, n, 1e-6f); break;
                    }
                    break;
                }
                const float * gz[3] = { g0, g1, g2 }, * fz[3] = { f0, f1, f2 };
                for (int z = 0; z < 3; ++z) {
                    k_ink2_ctl_blend<<<(n + wpb - 1) / wpb, wpb * WARP_SIZE, R * T * sizeof(float), stream>>>(
                        cd + z * cz, cs, md + z * mz, ms, gd + z * pz, INK2_CTL_S, gz[z], fz[z], y + z * yz, n, R, T,
                        1e-6f);
                }
                break;
            }
            const ggml_tensor * cur = src[0], * msg = src[1], * g = src[2], * gain = src[3], * forget = src[4];
            const int n = cur->ne[0], T = cur->ne[1], R = gain->ne[0];
            GGML_ASSERT(T <= INK2_GLUE_T && forget->ne[0] == R && gain->ne[1] == n);
            GGML_ASSERT(g->ne[0] == 2 * R * INK2_CTL_S + 2 * INK2_CTL_S);
            GGML_ASSERT(ggml_is_contiguous(g) && ggml_is_contiguous(gain) && ggml_is_contiguous(forget));
            const int wpb = 16;
            if (!(ink2_glue_rt_mask() & 2) && R == 64 && T < 8 && (uintptr_t) g->data % 16 == 0) {
                const float * cd = (const float *) cur->data, * md = (const float *) msg->data;
                const float * gd = (const float *) g->data, * ga = (const float *) gain->data;
                const float * fo = (const float *) forget->data;
                const int64_t cs = ink2_row_stride(cur), ms = ink2_row_stride(msg);
                const int nb = (n + wpb - 1) / wpb, nt = wpb * WARP_SIZE;
                switch (T) {
                    case 1: k_ink2_ctl_blend_t<1, 64><<<nb, nt, 0, stream>>>(cd, cs, md, ms, gd, ga, fo, y, n, 1e-6f); break;
                    case 2: k_ink2_ctl_blend_t<2, 64><<<nb, nt, 0, stream>>>(cd, cs, md, ms, gd, ga, fo, y, n, 1e-6f); break;
                    case 3: k_ink2_ctl_blend_t<3, 64><<<nb, nt, 0, stream>>>(cd, cs, md, ms, gd, ga, fo, y, n, 1e-6f); break;
                    case 4: k_ink2_ctl_blend_t<4, 64><<<nb, nt, 0, stream>>>(cd, cs, md, ms, gd, ga, fo, y, n, 1e-6f); break;
                    case 5: k_ink2_ctl_blend_t<5, 64><<<nb, nt, 0, stream>>>(cd, cs, md, ms, gd, ga, fo, y, n, 1e-6f); break;
                    case 6: k_ink2_ctl_blend_t<6, 64><<<nb, nt, 0, stream>>>(cd, cs, md, ms, gd, ga, fo, y, n, 1e-6f); break;
                    default: k_ink2_ctl_blend_t<7, 64><<<nb, nt, 0, stream>>>(cd, cs, md, ms, gd, ga, fo, y, n, 1e-6f); break;
                }
                break;
            }
            k_ink2_ctl_blend<<<(n + wpb - 1) / wpb, wpb * WARP_SIZE, R * T * sizeof(float), stream>>>(
                (const float *) cur->data, ink2_row_stride(cur), (const float *) msg->data, ink2_row_stride(msg),
                (const float *) g->data, INK2_CTL_S, (const float *) gain->data, (const float *) forget->data, y, n, R,
                T, 1e-6f);
        } break;
        case GGML_INK2_GLUE_SWIGLU: {
            const ggml_tensor * gu = src[0];
            GGML_ASSERT(ggml_is_contiguous(gu));
            const int n_ff = dst->ne[0];
            const int64_t n = ggml_nelements(dst);
            k_ink2_swiglu<<<(n + 255) / 256, 256, 0, stream>>>((const float *) gu->data, y, n_ff, n);
        } break;
        case GGML_INK2_GLUE_TOPK: {
            const ggml_tensor * logits = src[0], * bias = src[1];
            const int n_exp = logits->ne[0], T = logits->ne[1];
            GGML_ASSERT(ggml_is_contiguous(logits) && n_exp <= INK2_TOPK_PER_LANE * WARP_SIZE && i0 <= n_exp);
            const int wpb = 4;
            k_ink2_topk<<<(T + wpb - 1) / wpb, wpb * WARP_SIZE, 0, stream>>>(
                (const float *) logits->data, (const float *) bias->data, (int32_t *) dst->data, n_exp, i0, T);
        } break;
        case GGML_INK2_GLUE_SLOTSUM: {
            const ggml_tensor * dn = src[0], * logits = src[1], * ids = src[2];
            const int n = dn->ne[0], n_used = dn->ne[1], T = dn->ne[2];
            GGML_ASSERT(ggml_is_contiguous(dn) && n_used <= 32 && ids->ne[0] == n_used);
            if (!(ink2_glue_rt_mask() & 4) && n_used == 8) {
                k_ink2_slotsum_t<8><<<dim3((n + 255) / 256, T), 256, 0, stream>>>(
                    (const float *) dn->data, (const float *) logits->data, (const int32_t *) ids->data, y, n,
                    (int) logits->ne[0], f0);
                break;
            }
            k_ink2_slotsum<<<dim3((n + 255) / 256, T), 256, 0, stream>>>(
                (const float *) dn->data, (const float *) logits->data, (const int32_t *) ids->data, y, n, n_used,
                (int) logits->ne[0], f0);
        } break;
        case GGML_INK2_GLUE_CONV: {
            if (i0 & 0x100) {
                // pair: srcs cur, past, kernel, dynamic?, state view? of K, then the same of V; i0 & 0xff (0 or 1)
                // state views each; result [C, T, 2]
                const int n_snap = i0 & 0xff;
                const int C = src[0]->ne[0], T = src[0]->ne[1];
                GGML_ASSERT(n_snap <= 1 && n_snap <= T && T <= INK2_GLUE_T && dst->ne[0] == C && dst->ne[2] == 2);
                ink2_conv2_args a = {};
                for (int z = 0; z < 2; ++z) {
                    const ggml_tensor * cur = src[5 * z], * past = src[5 * z + 1], * kern = src[5 * z + 2];
                    const ggml_tensor * dyn = src[5 * z + 3];
                    GGML_ASSERT(ggml_is_contiguous(cur) && cur->ne[0] == C && cur->ne[1] == T);
                    GGML_ASSERT(past->nb[0] == sizeof(float));
                    GGML_ASSERT(kern->ne[0] == 4 && kern->ne[1] == C && ggml_is_contiguous(kern));
                    ink2_conv2_set & st = a.s[z];
                    st.cur  = (const float *) cur->data;
                    st.past = (const float *) past->data;
                    st.ps   = (int64_t) (past->nb[1] / sizeof(float));
                    st.kern = (const float *) kern->data;
                    st.dyn  = dyn ? (const float *) dyn->data : nullptr;
                    st.n_heads = dyn ? (int) (dyn->ne[0] / 4) : 1;
                    GGML_ASSERT(!dyn || (ggml_is_contiguous(dyn) && C % st.n_heads == 0));
                    st.y = y + (int64_t) z * C * T;
                    if (n_snap) {
                        st.sa.snap[0] = (float *) src[5 * z + 4]->data;
                    }
                }
                const int nt = ink2_conv_nt();
                k_ink2_conv2<<<dim3((C + nt - 1) / nt, 2), nt, 0, stream>>>(a, n_snap, C, T, f0);
                break;
            }
            // i0 & 0xff state views at src[4..]; i0 & 0x200: residual [C, T] at src[8], added to the output;
            // i0 & 0x400 (one token, at most one state view): cur is a slot sum, src[0] dn [C, 8, 1], src[5] logits,
            // src[6] ids, its scale in op param 3
            const int n_snap = i0 & 0xff;
            const ggml_tensor * cur = src[0], * past = src[1], * kern = src[2], * dyn = src[3];
            const ggml_tensor * res = (i0 & 0x200) ? src[8] : nullptr;
            const int C = dst->ne[0], T = dst->ne[1];
            GGML_ASSERT(ggml_is_contiguous(cur) && (T <= INK2_GLUE_T || (i0 & 0x800)) && past->nb[0] == sizeof(float));
            GGML_ASSERT(kern->ne[0] == 4 && kern->ne[1] == C && ggml_is_contiguous(kern));
            GGML_ASSERT(n_snap <= 4 && n_snap <= T);
            GGML_ASSERT(!res || (ggml_is_contiguous(res) && res->ne[0] == C && ggml_nelements(res) == (int64_t) C * T));
            ink2_conv_args sa = {};
            for (int s = 0; s < n_snap; ++s) {
                sa.snap[s] = (float *) src[4 + s]->data;
            }
            if (i0 & 0x800) {
                // prefill (any T, flag 0x800): the convolution, its dynamic taps, the snapshots and the residual in one launch
                GGML_ASSERT(cur->ne[0] == C && cur->ne[1] == T && T >= 3 && !(i0 & 0x400));
                GGML_ASSERT(!dyn || (ggml_is_contiguous(dyn) && C % (int) (dyn->ne[0] / 4) == 0));
                const int nt = ink2_conv_nt();
                k_ink2_conv_pf<<<dim3((C + nt - 1) / nt, (T + INK2_CONV_PF_RUN - 1) / INK2_CONV_PF_RUN), nt, 0, stream>>>(
                    (const float *) cur->data, (const float *) past->data, (int64_t) (past->nb[1] / sizeof(float)),
                    (const float *) kern->data, dyn ? (const float *) dyn->data : nullptr,
                    dyn ? (int) (dyn->ne[0] / 4) : 1, sa, n_snap, y, C, T, f0,
                    res ? (const float *) res->data : nullptr);
                break;
            }
            GGML_ASSERT(T <= INK2_GLUE_T);
            if (i0 & 0x400) {
                const ggml_tensor * logits = src[5], * ids = src[6];
                GGML_ASSERT(T == 1 && n_snap <= 1 && !dyn && cur->ne[0] == C && cur->ne[1] == 8 && cur->ne[2] == 1);
                GGML_ASSERT(ids->ne[0] == 8 && ggml_is_contiguous(logits));
                const float ss_scale = ggml_get_op_params_f32(dst, 3);
                const int nt = ink2_conv_nt();
                k_ink2_slotsum_conv<8><<<(C + nt - 1) / nt, nt, 0, stream>>>(
                    (const float *) cur->data, (const float *) logits->data, (const int32_t *) ids->data,
                    (int) logits->ne[0], ss_scale, (const float *) past->data,
                    (int64_t) (past->nb[1] / sizeof(float)), (const float *) kern->data, sa, n_snap, y, C, f0,
                    res ? (const float *) res->data : nullptr);
                break;
            }
            GGML_ASSERT(cur->ne[0] == C && cur->ne[1] == T);
            const int n_heads = dyn ? (int) (dyn->ne[0] / 4) : 1;
            GGML_ASSERT(!dyn || (ggml_is_contiguous(dyn) && C % n_heads == 0));
            const int nt = ink2_conv_nt();
            k_ink2_conv<<<(C + nt - 1) / nt, nt, 0, stream>>>(
                (const float *) cur->data, (const float *) past->data, (int64_t) (past->nb[1] / sizeof(float)),
                (const float *) kern->data, dyn ? (const float *) dyn->data : nullptr, n_heads, sa, n_snap, y, C, T, f0,
                res ? (const float *) res->data : nullptr);
        } break;
        case GGML_INK2_GLUE_TABLE: {
            const ggml_tensor * proj = src[0], * r = src[1], * sink = src[2];
            const int d_rel = proj->ne[0], ext = proj->ne[1];
            const int HT = (int) (ggml_nelements(r) / d_rel);
            GGML_ASSERT(ggml_is_contiguous(proj) && ggml_is_contiguous(r) && ggml_is_contiguous(sink));
            GGML_ASSERT(r->ne[0] == d_rel && ggml_nelements(sink) == HT && dst->ne[0] == ext + 1);
            GGML_ASSERT(d_rel != 16 || (uintptr_t) proj->data % 16 == 0);
            k_ink2_table<<<dim3((ext + 1 + 255) / 256, HT), 256, d_rel * sizeof(float), stream>>>(
                (const float *) proj->data, (const float *) r->data, (const float *) sink->data, y, d_rel, ext, HT);
        } break;
        case INK2_GLUE_CLIP3X: {
            ink2_clip3x_args a = {};
            const int threads = 256, rpb = threads / WARP_SIZE;
            int max_rows = 0;
            int64_t off = 0;
            const ggml_tensor * cx[3] = { src[0], src[3], src[4] };
            const ggml_tensor * cs[3] = { src[1], nullptr, src[5] };
            const ggml_tensor * ct[3] = { src[2], nullptr, src[2] };
            for (int i = 0; i < 3; ++i) {
                const ggml_tensor * x = cx[i], * sct = cs[i], * taut = ct[i];
                GGML_ASSERT(ggml_is_contiguous(x) && x->ne[0] <= 4 * WARP_SIZE);
                ink2_clip_set & c = a.c[i];
                c.x    = (const float *) x->data;
                c.sc   = sct ? (const float *) sct->data : nullptr;
                c.sc_n = sct ? (int) ggml_nelements(sct) : 0;
                c.tau  = taut ? (const float *) taut->data : nullptr;
                c.y    = y + off;
                c.d    = x->ne[0];
                c.H    = x->ne[1];
                c.rows = (int) (ggml_nelements(x) / c.d);
                c.thr  = ggml_get_op_params_f32(dst, 3 + i);
                GGML_ASSERT(!c.sc || c.sc_n == c.d || c.sc_n == c.d * c.H);
                off += ggml_nelements(x);
                max_rows = std::max(max_rows, c.rows);
            }
            a.nbc = (max_rows + rpb - 1) / rpb;
            // V: [ncols, rows, 1, 1] as ggml_cuda_op_rms_norm sees it (one channel and sample)
            const ggml_tensor * v = src[6];
            GGML_ASSERT(v->type == GGML_TYPE_F32 && v->nb[0] == sizeof(float) && v->ne[2] == 1 && v->ne[3] == 1);
            GGML_ASSERT(v->ne[0] < 1024);
            a.vx = (const float *) v->data;
            a.vy = y + off;
            a.v_stride_row = (int64_t) (v->nb[1] / sizeof(float));
            a.v_ncols = (int) v->ne[0];
            a.v_rows  = (int) v->ne[1];
            a.eps = ggml_get_op_params_f32(dst, 6);
            off += ggml_nelements(v);
            // sink: weight [n, rows] f32 contiguous, x [n] f32 contiguous
            const ggml_tensor * sw = src[7], * sx = src[8];
            GGML_ASSERT(sw->type == GGML_TYPE_F32 && ggml_is_contiguous(sw) && sx->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(sx) && ggml_nelements(sx) == sw->ne[0] && sw->ne[0] % 2 == 0);
            a.sw = (const float *) sw->data;
            a.sy = (const float *) sx->data;
            a.sd = y + off;
            a.s_ncols2 = (int) (sw->ne[0] / 2);
            a.s_stride_row = (int) (sw->nb[1] / sizeof(float));
            a.s_rows = (int) sw->ne[1];
            off += sw->ne[1];
            GGML_ASSERT(off == ggml_nelements(dst));
            k_ink2_clip3x<<<a.s_rows + a.v_rows + 3 * a.nbc, threads, 0, stream>>>(a);
        } break;
        case INK2_GLUE_TABLE_SR2: {
            ink2_table_sr2_args a = {};
            const ggml_tensor * proj = src[0], * r = src[1], * sink = src[2];
            const int d_rel = proj->ne[0], ext = proj->ne[1];
            const int HT = (int) (ggml_nelements(r) / d_rel);
            GGML_ASSERT(ggml_is_contiguous(proj) && ggml_is_contiguous(r) && ggml_is_contiguous(sink));
            GGML_ASSERT(r->ne[0] == d_rel && ggml_nelements(sink) == HT && dst->ne[0] == ext + 1);
            GGML_ASSERT(d_rel != 16 || (uintptr_t) proj->data % 16 == 0);
            a.proj = (const float *) proj->data;
            a.r    = (const float *) r->data;
            a.sink = (const float *) sink->data;
            a.y    = y;
            a.d_rel = d_rel;
            a.ext   = ext;
            a.ntx   = (ext + 1 + 255) / 256;
            a.HT    = HT;
            int64_t n_max = 0;
            for (int z = 0; z < 2; ++z) {
                const ggml_tensor * rows = src[3 + 3 * z], * idx = src[4 + 3 * z], * cache = src[5 + 3 * z];
                GGML_ASSERT(rows->type == GGML_TYPE_F32 && cache->type == GGML_TYPE_F16 && rows->nb[0] == sizeof(float));
                GGML_ASSERT(idx->type == GGML_TYPE_I64 || idx->type == GGML_TYPE_I32);
                GGML_ASSERT(rows->ne[0] == cache->ne[0] && rows->ne[1] == idx->ne[0] && cache->nb[0] == sizeof(half));
                GGML_ASSERT(rows->ne[2] == 1 && rows->ne[3] == 1 && cache->ne[2] == 1 && cache->ne[3] == 1);
                GGML_ASSERT(idx->ne[1] == 1 && idx->ne[2] == 1 && idx->ne[3] == 1);
                ink2_set_rows_set & st = a.sr.s[z];
                st.src   = (const float *) rows->data;
                st.idx   = idx->data;
                st.dst   = (half *) cache->data;
                st.s01   = (int64_t) (rows->nb[1] / sizeof(float));
                st.s10   = (int64_t) (idx->nb[0] / ggml_element_size(idx));
                st.s1    = (int64_t) (cache->nb[1] / sizeof(half));
                st.n     = (int) rows->ne[0];
                st.rows  = (int) rows->ne[1];
                st.idx64 = idx->type == GGML_TYPE_I64;
                n_max = std::max(n_max, (int64_t) st.n * st.rows);
            }
            a.nsr = (int) ((n_max + 255) / 256);
            k_ink2_table_sr2<<<a.ntx * HT + 2 * a.nsr, 256, d_rel * sizeof(float), stream>>>(a);
        } break;
        case INK2_GLUE_RHT_ROUTER: {
            const ggml_tensor * x = src[0], * Bt = src[1], * si = src[2], * w = src[3];
            const int n = (int) x->ne[0];
            GGML_ASSERT(i0 == 32 && Bt->ne[0] == 72 && Bt->ne[1] == 72 && n == 2304 && ggml_nelements(x) == n);
            GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(Bt) && si && ggml_nelements(si) == n);
            GGML_ASSERT(w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == n);
            GGML_ASSERT((uintptr_t) x->data % 16 == 0 && (uintptr_t) Bt->data % 16 == 0 && (uintptr_t) si->data % 16 == 0);
            GGML_ASSERT(ggml_nelements(dst) == n + w->ne[1]);
            ink2_rht_router_launch((const float *) x->data, (const float *) Bt->data, (const float *) si->data, f0, y,
                                   (const float *) w->data, (const float *) x->data, y + n, n,
                                   (int) (w->nb[1] / sizeof(float)), (int) w->ne[1], stream);
        } break;
        case INK2_GLUE_SCALE_SIGN: {
            // prefill rotations (ink2-pf.cu): the input is contiguous and the sign vector is one row
            const ggml_tensor * x = src[0], * s = src[1];
            const int n = (int) dst->ne[0];
            GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(dst) && s->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_nelements(s) == n && ggml_nelements(x) == ggml_nelements(dst) && n > 0);
            ink2_pf_scale_sign_launch((const float *) x->data, (const float *) s->data, y, n,
                                      ggml_nelements(x) / n, f0, i0 & 1, stream);
        } break;
        case INK2_GLUE_TPERM_SCALE: {
            // prefill rotation's output transpose with its scale (ink2-pf.cu): z [a, b*cnt] contiguous, a in i0
            const ggml_tensor * z = src[0];
            const int a = i0;
            const int n = (int) dst->ne[0];
            GGML_ASSERT(ggml_is_contiguous(z) && ggml_is_contiguous(dst) && a > 0 && n > 0 && n % a == 0);
            GGML_ASSERT(ggml_nelements(z) == ggml_nelements(dst) && ggml_nelements(dst) % n == 0);
            ink2_pf_tperm_scale_launch((const float *) z->data, y, a, n / a, ggml_nelements(dst) / n, f0, stream);
        } break;
        case INK2_GLUE_TPERM_RSWAP:
        case INK2_GLUE_TPERM_RSWAP_SIGN: {
            // prefill rotation's output transpose after the swapped first product (ink2-pf.cu): z [a, cnt*b] contiguous,
            // a in i0; the _SIGN variant multiplies the scaled output by the sign vector src[1]
            const ggml_tensor * z = src[0];
            const ggml_tensor * s = op == INK2_GLUE_TPERM_RSWAP_SIGN ? src[1] : nullptr;
            const int a = i0;
            const int n = (int) dst->ne[0];
            GGML_ASSERT(ggml_is_contiguous(z) && ggml_is_contiguous(dst) && a > 0 && n > 0 && n % a == 0);
            GGML_ASSERT(ggml_nelements(z) == ggml_nelements(dst) && ggml_nelements(dst) % n == 0);
            GGML_ASSERT(!s || (s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) && ggml_nelements(s) == n));
            ink2_pf_tperm_rswap_launch((const float *) z->data, s ? (const float *) s->data : nullptr, y, a, n / a,
                                       ggml_nelements(dst) / n, f0, stream);
        } break;
        case INK2_GLUE_DN_ROT_LIVE: {
            // prefill MoE down input rotation for the live slots (ink2-pf.cu): act [n, n_used*T] and the signs, B and A
            // factors, with ids [n_used, T] and the side's map; a = i0, the scale f0
            const ggml_tensor * act = src[0], * ids = src[1], * map = src[2], * sg = src[3], * B = src[4], * A = src[5];
            const int n = (int) dst->ne[0];
            GGML_ASSERT(ggml_is_contiguous(act) && ggml_is_contiguous(dst) && ids->type == GGML_TYPE_I32);
            GGML_ASSERT(map->type == GGML_TYPE_I16 && sg->type == GGML_TYPE_F32 && B->type == GGML_TYPE_F32 && A->type == GGML_TYPE_F32);
            GGML_ASSERT(i0 == 16 && n == i0 * 72 && ggml_nelements(sg) == n && ggml_nelements(act) == ggml_nelements(dst));
            ink2_pf_dn_rot_live_launch((const float *) act->data, (const int32_t *) ids->data, (const int16_t *) map->data,
                                       INK2_NVFP4, (const float *) sg->data, (const float *) B->data,
                                       (const float *) A->data, y, ggml_nelements(dst) / n, f0, stream);
        } break;
        case INK2_GLUE_CTL_PF: {
            // prefill control() tail (ink2-pf.cu): cur, message, gain and forget, all contiguous [n, T]
            const ggml_tensor * cur = src[0], * msg = src[1], * gp = src[2], * fp = src[3];
            const int64_t ne = ggml_nelements(dst);
            GGML_ASSERT(ggml_is_contiguous(cur) && ggml_is_contiguous(msg) && ggml_is_contiguous(gp) &&
                        ggml_is_contiguous(fp) && ggml_is_contiguous(dst));
            GGML_ASSERT(ggml_nelements(cur) == ne && ggml_nelements(msg) == ne && ggml_nelements(gp) == ne &&
                        ggml_nelements(fp) == ne);
            ink2_pf_ctl_launch((const float *) cur->data, (const float *) msg->data, (const float *) gp->data,
                               (const float *) fp->data, y, ne, stream);
        } break;
        case INK2_GLUE_SLOTSUM_PF: {
            // prefill MoE slot sum (ink2-pf.cu): dn [n, n_used, T] and the routing weights w [1, n_used, T]
            const ggml_tensor * dn = src[0], * w = src[1];
            const int n = (int) dst->ne[0], n_used = (int) dn->ne[1];
            const int64_t T = dn->ne[2];
            GGML_ASSERT(ggml_is_contiguous(dn) && ggml_is_contiguous(w) && ggml_is_contiguous(dst));
            GGML_ASSERT(dn->ne[0] == n && dst->ne[1] == T && ggml_nelements(w) == n_used * T);
            ink2_pf_slotsum_launch((const float *) dn->data, (const float *) w->data, y, n, n_used, T, stream);
        } break;
        case INK2_GLUE_NORM2_PF: {
            // prefill control() gate norms (ink2-pf.cu): cur and message [n, T] (rows strided), the result [2n, T]
            const ggml_tensor * a = src[0], * b = src[1];
            const int n = (int) a->ne[0];
            GGML_ASSERT(n >= 1024 && a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
            GGML_ASSERT(b->ne[0] == n && dst->ne[0] == 2 * n && a->ne[1] == dst->ne[1] && b->ne[1] == dst->ne[1]);
            ink2_pf_norm2_launch((const float *) a->data, a->nb[1] / sizeof(float), (const float *) b->data,
                                 b->nb[1] / sizeof(float), y, n, dst->ne[1], f0, stream);
        } break;
        default:
            GGML_ABORT("ink2_glue: unknown sub-op %d", op);
    }
    CUDA_CHECK(cudaGetLastError());
}
