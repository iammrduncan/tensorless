// GGML_INK2_GLUE_SCALE_SIGN (prefill, n_tokens > 8, GPU weights): a rotation's sign multiply, and on its output side the
// scale before it, in one launch: y = (x * scale) * s[j] for x [n, rows] (scale only when do_scale). It does the same two
// fp32 multiplies in the same order as the ggml_scale and ggml_mul chain it replaces, so it is bitwise to that chain.
// It lives in its own translation unit so that no decode kernel shares a unit with it.

#include "ink2.cuh"

#define INK2_PF_SS_T 256

static __global__ void __launch_bounds__(INK2_PF_SS_T) k_ink2_pf_scale_sign(const float * x, const float * s, float * y,
                                                                              int n, int64_t rows, float scale,
                                                                              int do_scale) {
    const int j = blockIdx.x * INK2_PF_SS_T + threadIdx.x;
    if (j >= n) {
        return;
    }
    const float sj = s[j];
    for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
        const int64_t i = r * n + j;
        const float v = do_scale ? x[i] * scale : x[i];
        y[i] = v * sj;
    }
}

void ink2_pf_scale_sign_launch(const float * x, const float * s, float * y, int n, int64_t rows, float scale,
                               int do_scale, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) {
        return;
    }
    const dim3 grid((n + INK2_PF_SS_T - 1) / INK2_PF_SS_T, (unsigned) (rows < 65535 ? rows : 65535));
    k_ink2_pf_scale_sign<<<grid, INK2_PF_SS_T, 0, stream>>>(x, s, y, n, rows, scale, do_scale);
}

// GGML_INK2_GLUE_CTL_PF: control()'s tail. The products and sums are __fmul_rn / __fadd_rn / __fsub_rn, so no
// multiply-add is contracted: each rounds as its own ggml op does in the chain this replaces.
#define INK2_PF_EW_T 256

static __global__ void __launch_bounds__(INK2_PF_EW_T) k_ink2_pf_ctl(const float * cur, const float * msg,
                                                                      const float * gp, const float * fp, float * y,
                                                                      int64_t ne) {
    for (int64_t i = (int64_t) blockIdx.x * INK2_PF_EW_T + threadIdx.x; i < ne; i += (int64_t) gridDim.x * INK2_PF_EW_T) {
        const float c = cur[i];
        const float f = tanhf(fp[i]);
        const float g = tanhf(gp[i]);
        y[i] = __fadd_rn(__fsub_rn(c, __fmul_rn(f, c)), __fmul_rn(g, msg[i]));
    }
}

void ink2_pf_ctl_launch(const float * cur, const float * msg, const float * gp, const float * fp, float * y, int64_t ne,
                        cudaStream_t stream) {
    if (ne <= 0) {
        return;
    }
    const int64_t blocks = (ne + INK2_PF_EW_T - 1) / INK2_PF_EW_T;
    k_ink2_pf_ctl<<<(unsigned) (blocks < 65535 ? blocks : 65535), INK2_PF_EW_T, 0, stream>>>(cur, msg, gp, fp, y, ne);
}

// GGML_INK2_GLUE_SLOTSUM_PF: the routed outputs dn [n, n_used, T] times their weights w [n_used, T], summed over the
// slots in ascending order: acc = dn0 * w0, then acc = acc + dn_s * w_s. Same roundings as the mul, cont and add chain.
static __global__ void __launch_bounds__(INK2_PF_EW_T) k_ink2_pf_slotsum(const float * dn, const float * w, float * y,
                                                                          int n, int n_used, int64_t T) {
    const int i = blockIdx.x * INK2_PF_EW_T + threadIdx.x;
    if (i >= n) {
        return;
    }
    for (int64_t t = blockIdx.y; t < T; t += gridDim.y) {
        const float * d = dn + t * n_used * n + i;
        const float * wt = w + t * n_used;
        float acc = __fmul_rn(d[0], wt[0]);
        for (int s = 1; s < n_used; ++s) {
            acc = __fadd_rn(acc, __fmul_rn(d[(int64_t) s * n], wt[s]));
        }
        y[t * n + i] = acc;
    }
}

void ink2_pf_slotsum_launch(const float * dn, const float * w, float * y, int n, int n_used, int64_t T,
                            cudaStream_t stream) {
    if (T <= 0 || n <= 0 || n_used <= 0) {
        return;
    }
    const dim3 grid((n + INK2_PF_EW_T - 1) / INK2_PF_EW_T, (unsigned) (T < 65535 ? T : 65535));
    k_ink2_pf_slotsum<<<grid, INK2_PF_EW_T, 0, stream>>>(dn, w, y, n, n_used, T);
}

// GGML_INK2_GLUE_TPERM_SCALE: the second Hadamard stage's transpose, z [a, b] -> y [b, a] per block, with the scale on the
// way out. It is a 32x32 tile transpose through shared memory (padded to avoid bank conflicts): one copy and one fp32
// multiply per element, no sums, so the result is bitwise to the cont(permute) then ggml_scale chain it replaces.
#define INK2_PF_TP_T 32

static __global__ void __launch_bounds__(INK2_PF_TP_T * 8) k_ink2_pf_tperm_scale(const float * z, float * y, int a, int b,
                                                                                  int64_t cnt, float scale) {
    __shared__ float tile[INK2_PF_TP_T][INK2_PF_TP_T + 1];
    const int64_t nab = (int64_t) a * b;
    const int ai0 = blockIdx.x * INK2_PF_TP_T;
    const int bi0 = blockIdx.y * INK2_PF_TP_T;
    for (int64_t c = blockIdx.z; c < cnt; c += gridDim.z) {
        const float * zc = z + c * nab;
        float * yc = y + c * nab;
        for (int r = threadIdx.y; r < INK2_PF_TP_T; r += 8) {
            const int ai = ai0 + threadIdx.x, bi = bi0 + r;
            if (ai < a && bi < b) {
                tile[r][threadIdx.x] = zc[ai + (int64_t) a * bi];
            }
        }
        __syncthreads();
        for (int r = threadIdx.y; r < INK2_PF_TP_T; r += 8) {
            const int bi = bi0 + threadIdx.x, ai = ai0 + r;
            if (ai < a && bi < b) {
                yc[bi + (int64_t) b * ai] = tile[threadIdx.x][r] * scale;
            }
        }
        __syncthreads();
    }
}

void ink2_pf_tperm_scale_launch(const float * z, float * y, int a, int b, int64_t cnt, float scale, cudaStream_t stream) {
    if (cnt <= 0 || a <= 0 || b <= 0) {
        return;
    }
    const dim3 grid((a + INK2_PF_TP_T - 1) / INK2_PF_TP_T, (b + INK2_PF_TP_T - 1) / INK2_PF_TP_T,
                    (unsigned) (cnt < 65535 ? cnt : 65535));
    k_ink2_pf_tperm_scale<<<grid, dim3(INK2_PF_TP_T, 8), 0, stream>>>(z, y, a, b, cnt, scale);
}

// GGML_INK2_GLUE_TPERM_RSWAP[_SIGN]: the same transpose tile for a first product whose operands were swapped: z [a, cnt*b]
// holds element (ai, bi) of block c at ai + a*(c + cnt*bi), so a block's tile reads a column stride of a*cnt. The scale
// and the sign are one fp32 multiply each, applied in the order of the chain they replace ((z * scale) * s).
template <bool SIGN>
static __global__ void __launch_bounds__(INK2_PF_TP_T * 8) k_ink2_pf_tperm_rswap(const float * z, const float * s, float * y,
                                                                                  int a, int b, int64_t cnt, float scale) {
    __shared__ float tile[INK2_PF_TP_T][INK2_PF_TP_T + 1];
    const int64_t nab = (int64_t) a * b;
    const int ai0 = blockIdx.x * INK2_PF_TP_T;
    const int bi0 = blockIdx.y * INK2_PF_TP_T;
    for (int64_t c = blockIdx.z; c < cnt; c += gridDim.z) {
        const float * zc = z + (int64_t) a * c;
        float * yc = y + c * nab;
        for (int r = threadIdx.y; r < INK2_PF_TP_T; r += 8) {
            const int ai = ai0 + threadIdx.x, bi = bi0 + r;
            if (ai < a && bi < b) {
                tile[r][threadIdx.x] = zc[ai + (int64_t) a * cnt * bi];
            }
        }
        __syncthreads();
        for (int r = threadIdx.y; r < INK2_PF_TP_T; r += 8) {
            const int bi = bi0 + threadIdx.x, ai = ai0 + r;
            if (ai < a && bi < b) {
                const int64_t j = bi + (int64_t) b * ai;
                const float v = tile[threadIdx.x][r] * scale;
                yc[j] = SIGN ? v * s[j] : v;
            }
        }
        __syncthreads();
    }
}

// GGML_INK2_GLUE_DN_ROT_LIVE: the MoE down input rotation (a = 16, b = 72) for the live slots only. A block takes
// INK2_PF_DR_R slots; the slot's expert is live when its format is not NVFP4 (map[2e], the route kernel's test), and a
// dead slot's row is never read. Thread (r, jb) owns output column jb of the B factor for its row: v[ia] = sum_ib
// B[ib + b*jb] * (x * s)[ib + b*ia], then y[jb + b*ja] = (sum_ia A[ia + a*ja] * v[ia]) * scale, the composition's operands.
#define INK2_PF_DR_R 2
#define INK2_PF_DR_A 16
#define INK2_PF_DR_B 72
#define INK2_PF_DR_N (INK2_PF_DR_A * INK2_PF_DR_B)
#define INK2_PF_DR_T (INK2_PF_DR_R * INK2_PF_DR_B)
#define INK2_PF_DR_GRID 224

static __global__ void __launch_bounds__(INK2_PF_DR_T) k_ink2_pf_dn_rot_live(const float * x, const int32_t * ids,
                                                                              const int16_t * map, int fmt_skip,
                                                                              const float * s, const float * Bm,
                                                                              const float * Am, float * y, int64_t rows,
                                                                              float scale) {
    __shared__ __align__(16) float us[INK2_PF_DR_R][INK2_PF_DR_N];
    __shared__ __align__(16) float As[INK2_PF_DR_A * INK2_PF_DR_A];
    __shared__ int lv[INK2_PF_DR_R];
    const int r = threadIdx.x / INK2_PF_DR_B, jb = threadIdx.x % INK2_PF_DR_B;
    // this thread's column of B: bc[ib] = B[ib + b*jb], kept in registers for every slot the block takes
    float bc[INK2_PF_DR_B];
#pragma unroll
    for (int ib = 0; ib < INK2_PF_DR_B; ++ib) {
        bc[ib] = Bm[ib + INK2_PF_DR_B * jb];
    }
    for (int i = threadIdx.x; i < INK2_PF_DR_A * INK2_PF_DR_A; i += INK2_PF_DR_T) {
        As[i] = Am[i];
    }
    const int64_t npairs = (rows + INK2_PF_DR_R - 1) / INK2_PF_DR_R;
    for (int64_t p = blockIdx.x; p < npairs; p += gridDim.x) {
        const int64_t row0 = p * INK2_PF_DR_R;
        if (threadIdx.x < INK2_PF_DR_R) {
            const int64_t rr = row0 + threadIdx.x;
            lv[threadIdx.x] = rr < rows && map[2 * ids[rr]] != fmt_skip;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < INK2_PF_DR_R * INK2_PF_DR_N; i += INK2_PF_DR_T) {
            const int rr = i / INK2_PF_DR_N, n = i % INK2_PF_DR_N;
            if (lv[rr]) {
                us[rr][n] = x[(row0 + rr) * INK2_PF_DR_N + n] * s[n];
            }
        }
        __syncthreads();
        if (lv[r]) {
            // v[ia] = sum_ib B[ib + b*jb] * us[ib + b*ia]: 16 independent chains, the slot's row read as float4 broadcasts
            const float4 * u4 = reinterpret_cast<const float4 *>(us[r]);
            float v[INK2_PF_DR_A];
#pragma unroll
            for (int ia = 0; ia < INK2_PF_DR_A; ++ia) {
                float acc = 0.0f;
#pragma unroll
                for (int q = 0; q < INK2_PF_DR_B / 4; ++q) {
                    const float4 u = u4[ia * (INK2_PF_DR_B / 4) + q];
                    acc += bc[4 * q] * u.x;
                    acc += bc[4 * q + 1] * u.y;
                    acc += bc[4 * q + 2] * u.z;
                    acc += bc[4 * q + 3] * u.w;
                }
                v[ia] = acc;
            }
            float * yr = y + (row0 + r) * INK2_PF_DR_N;
            const float4 * a4 = reinterpret_cast<const float4 *>(As);
#pragma unroll
            for (int ja = 0; ja < INK2_PF_DR_A; ++ja) {
                float acc = 0.0f;
#pragma unroll
                for (int q = 0; q < INK2_PF_DR_A / 4; ++q) {
                    const float4 a = a4[ja * (INK2_PF_DR_A / 4) + q];
                    acc += a.x * v[4 * q];
                    acc += a.y * v[4 * q + 1];
                    acc += a.z * v[4 * q + 2];
                    acc += a.w * v[4 * q + 3];
                }
                yr[jb + INK2_PF_DR_B * ja] = acc * scale;
            }
        }
        __syncthreads();
    }
}

void ink2_pf_dn_rot_live_launch(const float * x, const int32_t * ids, const int16_t * map, int fmt_skip, const float * s,
                                const float * Bm, const float * Am, float * y, int64_t rows, float scale,
                                cudaStream_t stream) {
    k_ink2_pf_dn_rot_live<<<INK2_PF_DR_GRID, INK2_PF_DR_T, 0, stream>>>(x, ids, map, fmt_skip, s, Bm, Am, y, rows, scale);
}

// The slab form of the same transpose (one block per column c, used when a % 4 == 0 and the slab fits in shared memory):
// the block loads its b rows of a floats with float4 reads (row bi is z + a * (c + cnt * bi), contiguous) into shared
// memory with row stride a + 1, then writes the output in order, so the global reads are whole rows instead of the tile
// form's column strides. Each output is the same (z * scale) (* s) in the same order, so the result is bitwise the same.
#define INK2_PF_SLAB_T         256
#define INK2_PF_SLAB_SHM_MAX   (48 * 1024)

template <bool SIGN>
static __global__ void __launch_bounds__(INK2_PF_SLAB_T) k_ink2_pf_tperm_rswap_slab(const float * z, const float * s, float * y,
                                                                                    int a, int b, int64_t cnt, float scale) {
    extern __shared__ float slab[];
    const int ap = a + 1;
    const int a4 = a / 4;
    const int nab = a * b;
    for (int64_t c = blockIdx.x; c < cnt; c += gridDim.x) {
        const float * zc = z + (int64_t) a * c;
        float * yc = y + c * nab;
        for (int idx = threadIdx.x; idx < b * a4; idx += INK2_PF_SLAB_T) {
            const int bi = idx / a4, q = idx - bi * a4;
            const float4 v = *(const float4 *) (zc + (int64_t) a * cnt * bi + 4 * q);
            float * dst = slab + bi * ap + 4 * q;
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < nab; j += INK2_PF_SLAB_T) {
            // j = bi + b * ai: the output's column ai of row bi
            const int ai = j / b, bi = j - ai * b;
            const float v = slab[bi * ap + ai] * scale;
            yc[j] = SIGN ? v * s[j] : v;
        }
        __syncthreads();
    }
}

void ink2_pf_tperm_rswap_launch(const float * z, const float * s, float * y, int a, int b, int64_t cnt, float scale,
                                cudaStream_t stream) {
    if (cnt <= 0 || a <= 0 || b <= 0) {
        return;
    }
    // GGML_INK2_NO_PF_SLAB keeps the tile form (dev arm)
    static const bool no_slab = getenv("GGML_INK2_NO_PF_SLAB") != nullptr;
    const size_t slab_shm = (size_t) b * (a + 1) * sizeof(float);
    if (!no_slab && a % 4 == 0 && slab_shm <= INK2_PF_SLAB_SHM_MAX && ((uintptr_t) z & 15) == 0 &&
        (int64_t) a * b <= 0x7fffffff) {
        const unsigned blocks = (unsigned) (cnt < 65535 ? cnt : 65535);
        if (s) {
            k_ink2_pf_tperm_rswap_slab<true><<<blocks, INK2_PF_SLAB_T, slab_shm, stream>>>(z, s, y, a, b, cnt, scale);
        } else {
            k_ink2_pf_tperm_rswap_slab<false><<<blocks, INK2_PF_SLAB_T, slab_shm, stream>>>(z, nullptr, y, a, b, cnt, scale);
        }
        return;
    }
    const dim3 grid((a + INK2_PF_TP_T - 1) / INK2_PF_TP_T, (b + INK2_PF_TP_T - 1) / INK2_PF_TP_T,
                    (unsigned) (cnt < 65535 ? cnt : 65535));
    if (s) {
        k_ink2_pf_tperm_rswap<true><<<grid, dim3(INK2_PF_TP_T, 8), 0, stream>>>(z, s, y, a, b, cnt, scale);
    } else {
        k_ink2_pf_tperm_rswap<false><<<grid, dim3(INK2_PF_TP_T, 8), 0, stream>>>(z, nullptr, y, a, b, cnt, scale);
    }
}

// GGML_INK2_GLUE_NORM2_PF: control()'s two gate norms. One block of 1024 threads per (row, input), block y = the input.
// The thread partition, the sum of squares (tmp += xi * xi in column order), block_reduce and the store (scale * xi) are
// rms_norm_f32<1024>'s, the instantiation ggml takes for ncols >= 1024, so each half is bitwise that norm's output.
#define INK2_PF_NORM_T 1024

static __global__ void __launch_bounds__(INK2_PF_NORM_T) k_ink2_pf_norm2(const float * a, int64_t sa, const float * b,
                                                                          int64_t sb, float * y, int n, float eps) {
    __shared__ float s_sum[INK2_PF_NORM_T / WARP_SIZE];
    const int tid  = threadIdx.x;
    const int half = blockIdx.y;
    const float * x   = (half == 0 ? a + (int64_t) blockIdx.x * sa : b + (int64_t) blockIdx.x * sb);
    float *       dst = y + (int64_t) blockIdx.x * 2 * n + half * n;

    float tmp = 0.0f;
    for (int col = tid; col < n; col += INK2_PF_NORM_T) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, INK2_PF_NORM_T>(tmp, s_sum);

    const float mean  = tmp / n;
    const float scale = rsqrtf(mean + eps);
    for (int col = tid; col < n; col += INK2_PF_NORM_T) {
        dst[col] = scale * x[col];
    }
}

void ink2_pf_norm2_launch(const float * a, int64_t sa, const float * b, int64_t sb, float * y, int n, int64_t T, float eps,
                          cudaStream_t stream) {
    if (T <= 0) {
        return;
    }
    k_ink2_pf_norm2<<<dim3((unsigned) T, 2), INK2_PF_NORM_T, 0, stream>>>(a, sa, b, sb, y, n, eps);
}
