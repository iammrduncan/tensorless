#pragma once

// Row decoders for LookAtMyQuant's packed Inkling-2-Mini formats (inkling2-packed-v1), exact ports of
// runtime_cuda/inkling/formats.py: every value is the code's table value times the row's f16 scale, in float32,
// in the stored (rotated) basis. Header-only so that host code and CUDA kernels share one definition.
//
// Format ids: trellis 0-6 (ht1, ht2, ht3, rtr1, rtr2, rtr3, rtr4: the pack's own ids), NVFP4 7, lm6 8, lm8 9.

#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define INK2_FN static __host__ __device__ inline
#else
#define INK2_FN static inline
#endif

enum ink2_fmt {
    INK2_HT1 = 0, INK2_HT2 = 1, INK2_HT3 = 2,
    INK2_RTR1 = 3, INK2_RTR2 = 4, INK2_RTR3 = 5, INK2_RTR4 = 6,
    INK2_NVFP4 = 7, INK2_LM6 = 8, INK2_LM8 = 9,
};

// Extra GGML_INK2_GLUE sub-ops (ggml_ink2_glue takes any int as op; numbered here so ggml.h stays unchanged).
// One-token decode sibling bundles: kernels that are ready together share one launch through extra 256-thread
// blocks, each replaying the replaced kernel's thread partition and reduction tree (bitwise).
// INK2_GLUE_CLIP3X: the q/k/rel clips (as GGML_INK2_GLUE_CLIP3) plus the per-head V rms_norm (rms_norm_f32<256>)
//   and the sink GEMV (mul_mat_vec_f<float, float, 1, 256>). srcs: q, q_scale, tau, k, rel, rel_scale, v, sink
//   weight [n, H], x [n]; op params 3..5 the clip thresholds, 6 the norm eps; result [q | k | rel | v | sink].
// INK2_GLUE_TABLE_SR2: the relative-bias table (GGML_INK2_GLUE_TABLE) plus the K and V f16 cache stores
//   (GGML_INK2_GLUE_SET_ROWS2). srcs: proj, r, sink, then the srcs of the two set_rows; result: the table.
#define INK2_GLUE_CLIP3X    11
#define INK2_GLUE_TABLE_SR2 12
// INK2_GLUE_RHT_ROUTER: the gu input rotation of a 2304-wide x (ink2_rht_split_t_kernel<32, 72, 2>) plus the router
//   GEMV on the same x (mul_mat_vec_f<float, float, 1, 256>). srcs: x, Bt, signs_in, router weight [n, n_exp];
//   i0 = a (32), f0 = the rotation scale; result [rot(x) | logits].
#define INK2_GLUE_RHT_ROUTER 13
// INK2_GLUE_SCALE_SIGN (prefill, n_tokens > 8): a rotation's sign multiply, and on its output side the scale before it:
//   y = (x * f0) * s[j] when i0 & 1, else y = x * s[j]; x [n, rows] contiguous, s [n]; result [n, rows] (the chains of
//   inkling2-loop.cpp's rot() it replaces, bitwise)
#define INK2_GLUE_SCALE_SIGN 15
// INK2_GLUE_CTL_PF (prefill, n_tokens > 8): control()'s elementwise tail with its two gate projections made already:
//   y = (cur - tanh(forget) * cur) + tanh(gain) * message; srcs cur, message, gain, forget (all [n, T] contiguous);
//   result [n, T]. Each product and sum is rounded as a separate fp32 op (no contraction), bitwise to the chain it replaces.
#define INK2_GLUE_CTL_PF 16
// INK2_GLUE_SLOTSUM_PF (prefill, n_tokens > 8): the routed-expert output scaled by its routing weights and summed over the
//   slots in order: y[i, t] = ((dn[i,0,t] * w[0,t]) + (dn[i,1,t] * w[1,t])) + ...; srcs dn [n, n_used, T] contiguous,
//   w [1, n_used, T] contiguous; result [n, T]. Bitwise to the mul, cont and adds chain it replaces.
#define INK2_GLUE_SLOTSUM_PF 17
// INK2_GLUE_TPERM_SCALE (prefill, n_tokens > 8, input rotations): the second Hadamard stage's transpose with its scale:
//   y[bi + b*ai, c] = z[ai + a*bi, c] * f0 for z [a, b*cnt] contiguous, a = i0, b = n / a; result [n, cnt]. The copy is
//   exact and the scale is the one fp32 multiply ggml_scale did, so bitwise to the cont, reshape and scale chain it replaces.
#define INK2_GLUE_TPERM_SCALE 18
// INK2_GLUE_NORM2_PF (prefill, n_tokens > 8): control()'s two gate norms in one launch, each written to its half of the
//   gate's concat buffer: y[t, h*n + c] = rms_norm(src h)[t, c] with eps f0; srcs cur [n, T] and message [n, T] (elements
//   contiguous, rows strided); result [2n, T]. Each row's sum and scale are the rms_norm_f32<1024> chain's, so it is bitwise
//   to the two norms and the concat they replace.
#define INK2_GLUE_NORM2_PF 19
// INK2_GLUE_TPERM_RSWAP (prefill, n_tokens > 8, rotations with the first product's operands swapped): the output transpose
//   with the scale: y[bi + b*ai, c] = z[ai + a*(c + cnt*bi)] * f0 for z [a, cnt*b] contiguous, a = i0, b = n / a, cnt = the
//   column blocks; result [n, cnt]. INK2_GLUE_TPERM_RSWAP_SIGN also multiplies by s[bi + b*ai] (srcs z, s [n]) after the scale.
#define INK2_GLUE_TPERM_RSWAP      20
#define INK2_GLUE_TPERM_RSWAP_SIGN 21
// INK2_GLUE_DN_ROT_LIVE (prefill, n_tokens > 8, the MoE down input's rotation): the same Hadamard rotation as rot() makes
//   for the slots whose expert is not NVFP4 (only those read it); srcs act [n, n_used*T], ids [n_used, T] (I32), the
//   side's map (I16, map[2e] the expert's format), signs [n], B [b, b], A [a, a]; a = i0, b = n / a, f0 the scale. A row's
//   result is scale * A(B(x * signs)) with the composition's index order; rows of NVFP4 experts are left unwritten.
#define INK2_GLUE_DN_ROT_LIVE 22

// (k bits per weight, g weights per state, log2 of the table size, hashed)
struct ink2_trellis_params { int k, g, log2K, hashed; };

INK2_FN struct ink2_trellis_params ink2_trellis(int fmt) {
    struct ink2_trellis_params p = {0, 0, 0, 0};
    switch (fmt) {
        case INK2_HT1:  p.k = 1; p.g = 4; p.log2K =  9; p.hashed = 1; break;
        case INK2_HT2:  p.k = 2; p.g = 4; p.log2K =  9; p.hashed = 1; break;
        case INK2_HT3:  p.k = 3; p.g = 2; p.log2K = 10; p.hashed = 1; break;
        case INK2_RTR1: p.k = 1; p.g = 1; p.log2K = 12; p.hashed = 0; break;
        case INK2_RTR2: p.k = 2; p.g = 1; p.log2K = 12; p.hashed = 0; break;
        case INK2_RTR3: p.k = 3; p.g = 1; p.log2K = 12; p.hashed = 0; break;
        case INK2_RTR4: p.k = 4; p.g = 1; p.log2K = 12; p.hashed = 0; break;
        default: break;
    }
    return p;
}

INK2_FN int ink2_is_trellis(int fmt) { return fmt >= 0 && fmt <= 6; }

INK2_FN float ink2_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else { // subnormal: normalize
            int e = -1;
            do { mant <<= 1; e++; } while ((mant & 0x400u) == 0);
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// The table index of the group of g columns ending at column `last`, for a row of n weights stored as n*k/32 words.
INK2_FN uint32_t ink2_trellis_index(const uint32_t * words, int n, int last, struct ink2_trellis_params p) {
    const int wpr = (n * p.k) / 32;
    const int bp  = (n - 1 - last) * p.k;
    const int wi  = bp >> 5, off = bp & 31;
    const uint64_t lo = words[wi];
    const uint64_t hi = wi + 1 < wpr ? (uint64_t) words[wi + 1] : 0; // bits past the end read as zero
    const uint32_t state = (uint32_t) (((lo | (hi << 32)) >> off) & 4095u);
    if (!p.hashed) {
        return state;
    }
    return (uint32_t) (state * 0x9E3779B1u) >> (32 - p.log2K);
}

// One trellis row: out[j] = lut[idx(j)][j % g] * scale. lut is f16 [K, g].
INK2_FN void ink2_decode_trellis_row(const uint32_t * words, uint16_t scale_f16, const uint16_t * lut, int fmt, int n,
                                     float * out) {
    const struct ink2_trellis_params p = ink2_trellis(fmt);
    const float s = ink2_f16_to_f32(scale_f16);
    for (int j = 0; j < n; j += p.g) {
        const uint32_t idx = ink2_trellis_index(words, n, j + p.g - 1, p);
        for (int t = 0; t < p.g; ++t) {
            out[j + t] = ink2_f16_to_f32(lut[idx * p.g + t]) * s;
        }
    }
}

// Lloyd-Max index j of a row (row bytes start at the row's first code byte; n is a multiple of 4 for lm6).
INK2_FN int ink2_lm_index(const uint8_t * row, int k, int j) {
    if (k == 8) {
        return row[j];
    }
    const uint8_t * t = row + (j >> 2) * 3;
    const uint32_t v = (uint32_t) t[0] | ((uint32_t) t[1] << 8) | ((uint32_t) t[2] << 16);
    return (int) ((v >> (6 * (j & 3))) & 63u);
}

// One Lloyd-Max row: out[j] = levels[idx] * scale. codes is the matrix's flat code bytes.
INK2_FN void ink2_decode_lm_row(const uint8_t * codes, uint16_t scale_f16, const float * levels, int k, int n, int64_t r,
                                float * out) {
    const uint8_t * row = codes + (r * (int64_t) n * k) / 8;
    const float s = ink2_f16_to_f32(scale_f16);
    for (int j = 0; j < n; ++j) {
        out[j] = levels[ink2_lm_index(row, k, j)] * s;
    }
}

// One NVFP4 row: (e2m1[nibble] * e4m3[block scale]) * outer, low nibble first, 16 weights a block.
INK2_FN void ink2_decode_nvfp4_row(const uint8_t * codes_row, const uint8_t * scales_row, float outer,
                                   const float * e2m1, const float * e4m3, int n, float * out) {
    for (int j = 0; j < n; ++j) {
        const uint8_t c = codes_row[j >> 1];
        const float v = e2m1[(j & 1) ? (c >> 4) : (c & 0xF)];
        out[j] = (v * e4m3[scales_row[j >> 4]]) * outer;
    }
}

// The base of matrix `e` of a slab (or the matrix itself when e < 0), and its row scales, for any format.
// Rows of a matrix: trellis n*k/32 words, Lloyd-Max n*k/8 bytes, NVFP4 n/2 bytes (and n/16 scale bytes).
struct ink2_matrix {
    int fmt, n;               // format and columns
    const uint8_t  * codes;   // first code byte of the matrix
    const uint8_t  * scales;  // f16 row scales, or NVFP4 block scales
    const void     * table;   // f16 LUT, f32 levels
    const float    * e4m3;    // NVFP4
    float            outer;   // NVFP4
};

INK2_FN void ink2_decode_row(const struct ink2_matrix * m, int64_t r, float * out) {
    const int n = m->n;
    if (ink2_is_trellis(m->fmt)) {
        const struct ink2_trellis_params p = ink2_trellis(m->fmt);
        const int64_t wpr = (int64_t) n * p.k / 32;
        ink2_decode_trellis_row((const uint32_t *) m->codes + r * wpr, ((const uint16_t *) m->scales)[r],
                                (const uint16_t *) m->table, m->fmt, n, out);
    } else if (m->fmt == INK2_LM6 || m->fmt == INK2_LM8) {
        ink2_decode_lm_row(m->codes, ((const uint16_t *) m->scales)[r], (const float *) m->table,
                           m->fmt == INK2_LM6 ? 6 : 8, n, r, out);
    } else {
        const float e2m1[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
        ink2_decode_nvfp4_row(m->codes + r * (n / 2), m->scales + r * (n / 16), m->outer, e2m1, m->e4m3, n, out);
    }
}
