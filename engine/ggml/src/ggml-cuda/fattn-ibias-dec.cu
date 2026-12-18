// One-query flash attention with the indexed bias (ggml_flash_attn_ext_add_indexed_bias) for decode:
// f16 K/V, D = 128, one CTA per (KV head, KV split) serving all G query heads of the GQA group, so each K/V row is
// read once per group instead of once per query head (the TILE kernel falls to ncols2 = 1 for G = 3).
// K/V chunks of 32 keys are staged in shared memory, the next chunk prefetched into registers while the current one
// is used; a chunk the mask hides entirely (-inf on all 32 keys, e.g. outside the sliding window) is skipped, as it
// adds exp(-inf) = 0. KQ, softmax and VKQ in F32. Splits merge in flash_attn_combine_results.
// GGML_CUDA_FATTN_IBIAS_DEC=0 sends decode back to the TILE kernel.

#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-ibias-dec.cuh"

#include <cstdlib>

#define IBD_D      128
#define IBD_CH     32
#define IBD_NWARPS 4

template <int G>
static __global__ void __launch_bounds__(IBD_NWARPS*WARP_SIZE)
flash_attn_ibias_dec1(
        const char * __restrict__ Q,
        const char * __restrict__ K,
        const char * __restrict__ V,
        const char * __restrict__ mask,
        const char * __restrict__ sinks,
        const int  * __restrict__ KV_max,
        float      * __restrict__ dst,
        float2     * __restrict__ dst_meta,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33,
        const fattn_ibias ibias) {
    GGML_UNUSED_VARS(KV_max, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne03, nb01, nb03, ne10, ne13,
        ne31, ne32, nb31, nb32);
    constexpr int D  = IBD_D;
    constexpr int CH = IBD_CH;
    constexpr int NT = IBD_NWARPS*WARP_SIZE;
    constexpr int D2 = D/2;          // half2 per row
    constexpr int KS = D2 + 1;       // padded K row stride in words: lanes reading 32 rows hit 32 banks
    constexpr int NP = CH*D*2/16/NT; // 16-byte pieces per thread for one K (or V) chunk
    static_assert(G <= IBD_NWARPS, "one warp per query head for the softmax");
    static_assert(NP*NT*16 == CH*D*2, "bad piece split");

    __shared__ float   Qs[G][D];
    __shared__ uint32_t Ks[CH*KS];
    __shared__ uint4   Vs[CH*D2/4];
    __shared__ float   red[IBD_NWARPS][G][CH];
    __shared__ float   Ps[G][CH];
    __shared__ float   alpha_s[G];
    __shared__ float   M_s[G];
    __shared__ float   L_s[G];

    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int tid  = w*WARP_SIZE + lane;

    const int sequence = blockIdx.z / ne12;
    const int kvh      = blockIdx.z - sequence*ne12;
    const int head0    = kvh*G;

    const float * Q_f = (const float *) (Q + nb03*sequence + (int64_t) nb02*head0);
    const char  * K_c = K + nb13*sequence + (int64_t) nb12*kvh;
    const char  * V_c = V + nb23*sequence + (int64_t) nb22*kvh;
    const half  * maskh = (const half *) (mask + nb33*(sequence % ne33));

    const int jq = sequence*int(ne01.z);
    const float * tbl = ibias.table + (int64_t) jq*ibias.s_q + (int64_t) head0*ibias.s_head;
    const int   * idx = ibias.idx   + (int64_t) jq*ibias.s_idx;

    for (int i = tid; i < G*D; i += NT) {
        const int h = i / D;
        const int d = i - h*D;
        Qs[h][d] = Q_f[h*(nb02/sizeof(float)) + d] * scale;
    }
    if (tid < G) {
        M_s[tid] = -FLT_MAX/2.0f;
        L_s[tid] = 0.0f;
    }

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        acc[h] = 0.0f;
    }

    const int nchunks = ne11 / CH;
    const int step    = gridDim.y;

    // next chunk at or after c (in this block's stride) with a visible key; nchunks if none
    auto next_visible = [&](int c) {
        for (; c < nchunks; c += step) {
            const bool vis = __half2float(maskh[c*CH + lane]) != -INFINITY;
            if (__any_sync(0xFFFFFFFF, vis)) {
                break;
            }
        }
        return c;
    };

    uint4 kr[NP];
    uint4 vr[NP];
    auto load_chunk = [&](int c) {
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int p   = tid + i*NT;
            const int row = p / (D*2/16);
            const int col = p - row*(D*2/16);
            kr[i] = *((const uint4 *) (K_c + (int64_t) (c*CH + row)*nb11) + col);
            vr[i] = *((const uint4 *) (V_c + (int64_t) (c*CH + row)*nb21) + col);
        }
    };

    int c = next_visible(blockIdx.y);
    if (c < nchunks) {
        load_chunk(c);
    }

    while (c < nchunks) {
        // stage the current chunk
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            const int p   = tid + i*NT;
            const int row = p / (D*2/16);
            const int col = p - row*(D*2/16);
            uint32_t * kd = Ks + row*KS + col*4;
            kd[0] = kr[i].x; kd[1] = kr[i].y; kd[2] = kr[i].z; kd[3] = kr[i].w;
            Vs[p] = vr[i];
        }
        __syncthreads();

        const int k0 = c*CH;
        const int cn = next_visible(c + step);
        if (cn < nchunks) {
            load_chunk(cn); // in flight while this chunk is used
        }

        // KQ partials: lane = key, warp = quarter of D
        {
            float s[G];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                s[h] = 0.0f;
            }
            const uint32_t * kp = Ks + lane*KS + w*(D2/IBD_NWARPS);
#pragma unroll
            for (int i = 0; i < D2/IBD_NWARPS; ++i) {
                const uint32_t u = kp[i];
                const float2 kf = __half22float2(*(const half2 *) &u);
                const int d = 2*(w*(D2/IBD_NWARPS) + i);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float2 q = *(const float2 *) &Qs[h][d];
                    s[h] = fmaf(q.x, kf.x, s[h]);
                    s[h] = fmaf(q.y, kf.y, s[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                red[w][h][lane] = s[h];
            }
        }
        __syncthreads();

        // softmax update: warp h serves query head h
        if (w < G) {
            const int h = w;
            float s = red[0][h][lane];
#pragma unroll
            for (int ww = 1; ww < IBD_NWARPS; ++ww) {
                s += red[ww][h][lane];
            }
            const int k = k0 + lane;
            s += __half2float(maskh[k]) + tbl[h*ibias.s_head + idx[k]];

            const float m_old = M_s[h];
            const float m_new = fmaxf(m_old, warp_reduce_max<WARP_SIZE>(s));
            const float a     = expf(m_old - m_new);
            const float p     = expf(s - m_new);
            const float ps    = warp_reduce_sum<WARP_SIZE>(p);
            Ps[h][lane] = p;
            __syncwarp();
            if (lane == 0) {
                alpha_s[h] = a;
                M_s[h]     = m_new;
                L_s[h]     = L_s[h]*a + ps;
            }
        }
        __syncthreads();

        // VKQ: thread = output dim
        {
            const half * vh = (const half *) Vs;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                acc[h] *= alpha_s[h];
            }
#pragma unroll 8
            for (int k = 0; k < CH; ++k) {
                const float v = __half2float(vh[k*D + tid]);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    acc[h] = fmaf(Ps[h][k], v, acc[h]);
                }
            }
        }
        __syncthreads();
        c = cn;
    }

    // attention sink, first split only
    if (sinks && blockIdx.y == 0) {
        __syncthreads();
        if (tid < G) {
            const float sink  = ((const float *) sinks)[head0 + tid];
            const float m_new = fmaxf(M_s[tid], sink);
            const float a     = expf(M_s[tid] - m_new);
            alpha_s[tid] = a;
            L_s[tid]     = L_s[tid]*a + expf(sink - m_new);
            M_s[tid]     = m_new;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) {
            acc[h] *= alpha_s[h];
        }
    }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int j_dst_unrolled = (jq*ne02 + head0 + h)*gridDim.y + blockIdx.y;
        if (gridDim.y == 1) {
            dst[j_dst_unrolled*D + tid] = acc[h] / L_s[h];
        } else {
            dst[j_dst_unrolled*D + tid] = acc[h];
            if (tid == 0) {
                dst_meta[j_dst_unrolled] = make_float2(M_s[h], L_s[h]);
            }
        }
    }
}

bool ggml_cuda_fattn_ibias_dec_applicable(const ggml_tensor * dst) {
    static const bool off = [] {
        const char * e = getenv("GGML_CUDA_FATTN_IBIAS_DEC");
        return e != nullptr && atoi(e) == 0;
    }();
    if (off) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (dst->src[6] == nullptr || mask == nullptr || mask->type != GGML_TYPE_F16) {
        return false;
    }
    if (Q->ne[1] != 1 || Q->ne[3] != 1 || Q->ne[0] != IBD_D || V->ne[0] != IBD_D) {
        return false;
    }
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    if (K->ne[1] % IBD_CH != 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if (K->nb[1] % 16 != 0 || V->nb[1] % 16 != 0 || K->nb[2] % 16 != 0 || V->nb[2] % 16 != 0 ||
        (uintptr_t) K->data % 16 != 0 || (uintptr_t) V->data % 16 != 0) {
        return false;
    }
    const int gqa = Q->ne[2] / K->ne[2];
    if (gqa < 1 || gqa > 4) {
        return false;
    }
    float max_bias, logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return max_bias == 0.0f && logit_softcap == 0.0f;
}

template <int G>
static void launch_ibias_dec1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    launch_fattn<IBD_D, 1, G>(ctx, dst, flash_attn_ibias_dec1<G>, IBD_NWARPS, 0, IBD_CH,
        /*need_f16_K =*/ false, /*need_f16_V =*/ false, /*stream_k =*/ false, /*use_sparse =*/ false, WARP_SIZE);
}

void ggml_cuda_fattn_ibias_dec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int gqa = dst->src[0]->ne[2] / dst->src[1]->ne[2];
    switch (gqa) {
        case 1: launch_ibias_dec1<1>(ctx, dst); break;
        case 2: launch_ibias_dec1<2>(ctx, dst); break;
        case 3: launch_ibias_dec1<3>(ctx, dst); break;
        case 4: launch_ibias_dec1<4>(ctx, dst); break;
        default: GGML_ABORT("fatal error");
    }
}
