# Engine provenance: engine-v0.4.2

This directory is the tensorless engine at release **engine-v0.4.2**: a fork of llama.cpp for the NVIDIA Tesla P100 (sm_60). Its kernels were developed and hill-climbed in automated campaigns; this release adds faster decode and prefill for Inkling-2-Mini (and a bitwise-equivalent 256-thread RMS norm for small decode batches) plus sm_60 `Q2_0` / MTP decode, Qwen3.5 decode fusions, and `Q2_0` half2 prefill for Ternary-Bonsai-2.5-27B to engine-v0.4.1.

| Item | Value |
|---|---|
| Upstream base | [JakeATX/llamAmpere](https://github.com/JakeATX/llamAmpere) `2cb16936b5d081a92f1d0369954561efb6d1e2c7` (MIT), itself a fork of [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) |
| Hill-climb commits | Inkling-2-Mini decode: `cef3e6020f8279f6ee3b918a228bc1a57b11a00e` (engine tree `ee55cdf9`, champion 19 on `2de2132a`); Inkling-2-Mini prefill: `0d02a9905416d20ac3f2e0f2db4bf84078b07df1` (engine tree `e196bdee`, champion 37 on `055cd3f1`); Ternary-Bonsai-2.5-27B goal + decode: `04815e675e209d4f05f7676eb809d873688b8537` → `c01614cb5e7c04e32c6ddcdb59bdb17e479ba9c4` (engine tree `96480d04`, champion 7 on engine-v0.4.1 `8a0a93ce`); Ternary-Bonsai-2.5-27B prefill: `b50c8bf4623d30c9a504671906f0f2015c9987ec` (engine tree `36092ec6`, champion 3 on `14949c7d`) |
| Previous release | engine-v0.4.1 (tensorless commit `8a0a93ce`, hill-climb commit `1bfd3d6b`, tree `44809b93`) |
| Files changed from engine-v0.4.1 | 43 source/doc/config files (9 new: `fattn-ibias-dec.cu`, `fattn-ibias-dec.cuh`, `mmvq-q2-sm60.cu`, `mmvq-q2-sm60.cuh`, `engine/draft/p100-mtp.json`, `ink2-pf.cu`, `ink2-tile.cu`, `prefill-chunk-launch.cu`, `prefill-chunk-launch.cuh`), and this file |

## What this fork adds

- **P100 decode kernels** (opt-in through `GGML_CUDA_*` switches): split-KV q4_0 flash-decoding attention (`fattn-sm60`), sm_60 quantized GEMVs and an IQ3_XXS fp16-table GEMV (`mmvh-sm60`, `mmvq` paths), Q3_K/Q4_K/Q6_K and output-head kernels, prefill dequantization and chunked GEMM, norm fusions, and the Qwen3.5-architecture graph changes they need.
- **The PN weight types** `pn3t` (124) and `pn4t` (125), with their CPU reference, CUDA dequantization and sm_60 GEMV kernels (`ggml-cuda/pn-sm60.cu`). The format is specified in tensorless `docs/pn-format.md`.
- **The PN prefill path** (from engine-v0.2.0, on by default; `ggml-cuda/pn-gemm-sm60.cu`): what a batched PN `MUL_MAT` (more than 4 tokens, so every prompt ubatch) runs instead of dequantize-to-fp32 plus cuBLAS SGEMM.
  - An exact-order fp32 GEMM for the m = 5120 and 12288 shapes, and a cuBLASLt route for the other large shapes. Both give the same bits as the cuBLAS call they replace.
  - A half2 (fp16) GEMM with fp32 accumulation across windows for the weights of blocks 31 and up, except `attn_k` and `attn_v`, and a shorter-chain precision tier for blocks 27 to 30 in the ubatches that are neither a prompt's first 512 tokens nor its final ubatch.
  - Vectorized PN dequantization, to fp32 and to fp16, prefetched on a side stream while the previous GEMM runs.
  - A fused SwiGLU epilogue for the FFN gate/up pair, and smaller changes to concat, RMS norm, the gated delta net and the flash-attention tile on the batched path.
  - In `llama_context::decode`, two consecutive prompt batches with no outputs run as one ubatch of up to twice `n_ubatch` tokens.
  - For T = 1 decode, `ssm_beta` and `ssm_alpha` load as views of one tensor and run as one GEMV.
- `tools/tf-logits` (teacher-forced logits) and `tests/test-pn-format.cpp`.

The PN kernels are the result of two automated hill climbs, each holding the model's numerics against its starting point:
- **Decode** (engine-v0.1.0): 131 judged attempts, 28 confirmed improvements, PN3M19 decode on one P100 from 7.74 to about 30 tok/s at short context.
- **Prefill** (engine-v0.2.0): 369 attempts, 26 promoted improvements, PN3M19 prefill on one P100 from 121.4 to 200.1 tok/s on a cold prompt of about 4,100 tokens, with the decode held within 1% of its starting point.

## New in engine-v0.4.2: Inkling-2-Mini prefill

The result of an automated prefill hill climb on Thinking Machines' Inkling-2-Mini in LookAtMyQuant's 12.8 GB pack, on one P100, starting from engine-v0.4.2's Inkling decode import (`055cd3f1`). Its judge measured cold 4,096-token prompt prefill (`prefill_tps`), held streamed greedy decode (`decode_tps`, 512 and 32,000 tokens) within 1% per step / 1% total of the starting point, peak card memory at most 15,800 MiB at 32K context, and fidelity against the pack's own float32 reference.

- **The climb:** 281 submissions, 36 confirmed improvements (champions 2 through 37), cold 4,096-token prefill from 239.6 to 597.98 tok/s (+149.1%, 2.491×, the product of the confirmed gains; TTFT 17.09 s to 6.85 s in the last confirmation), decode 47.33 to 47.87 tok/s (50.66 after 512 tokens, 45.28 after 32,000), 100% greedy match, 530 MiB free at 32K.
- **What changed,** on by default with no new required switch:
  - **Tiled sm_60 prefill dense & routed expert cores** (`ink2-tile.cu`, `ink2.cu`, `ink2.cuh`): 64×64 dense and routed expert cores, overflow-safe fp16 HFMA2 NVFP4 8×8 / h2 cores (`128×64` tile, plain-half activation tile and half2 byte-LUT store), fp16 HFMA2 trellis cores covering all seven trellis formats (`HT1`–`HT3`, `RTR1`–`RTR4`, dev mask `GGML_INK2_TRELLIS_H2_MASK`), `float4` epilogue stores, routed-work tile sizing and ballot-ranked routed pair compaction.
  - **Prefill glue, rotations & single-launch chunk cuBLAS** (`ink2-pf.cu`, `ink2-glue.cu`, `prefill-chunk-launch.cu`, `prefill-chunk-launch.cuh`, `concat.cu`, `ggml-inkling2.h`, `ggml.h`, `inkling2-loop.cpp`): fused prefill depth-mix (`GGML_INK2_GLUE_MIX_MV`), prefill MoE SwiGLU, chain-exact prefill conv, fused gate norms (`GGML_INK2_GLUE_NORM2_PF`), slab-resident `TPERM_RSWAP` / `TPERM_SCALE` transposes, NVFP4 down-projection rotation skip (`INK2_GLUE_DN_ROT_LIVE`), single-launch learned cuBLAS chunk rotations, and single-GEMM sink-folded relative-position bias table (`k_table_sink_fill`).
  - **Flash-attention live-chunk mask & ubatch pairing** (`fattn-tile.cuh`, `fattn-common.cuh`, `llama-context.cpp`, `llama-context.h`, `llama-cparams.h`, `llama-kv-cache.cpp`, `llama-kv-cache-iswa.cpp`, `inkling-logits.cpp`): per-graph live-chunk KV bitmap skipping fully masked 64-key chunks (64+ queries), early indexed-bias prefetch in `flash_attn_tile_iter`, dense state-hoisted KQ/rel-pos mask fills, and pairing outputless 512-token ubatches up to 7 pending ubatches.
  - **Shared runtime defaults** (`ggml-cuda.cu`): per-thread CUDA stack reserve lowered from 1 KiB to 256 B (`GGML_CUDA_STACK_BYTES` overrides; frees ~84 MiB on a 56-SM P100), and default `GGML_CUDA_SYNC_SCHED` changed from `blocking` to `spin` (the three released recipes continue to set `auto`).
- **Rebuilt from the run's export:** the 36-patch ancestry chain from `055cd3f1` to champion 37 (`0d02a990`), checked blob for blob against every patch's index lines (95 blobs, 0 mismatches, engine tree `e196bdee`). Includes carrier `a-971191c0711dcd2b` (five-set attention descriptor table, `not_confirmed` on its own, parent of confirmed champion 10). Off-branch champion 25 (f16 dense-core trellis table) was re-ported in champion 26, so every confirmed gain of all 36 promotions is present. Stacked onto `release/engine-v0.4.2` with 19 source files byte-for-byte identical to champion 37 and disjoint hunks merged cleanly in `ggml-cuda.cu`. Scanned for lab-only and private terms: 0 hits.
- **Output:** champions 2 through 30 kept bitwise-identical logits; champions 31 through 37 introduced fp16 HFMA2 prefill accumulation for NVFP4 and trellis formats within the pack's float32 reference KL/top-1 bounds (100% greedy match in the final confirmation).

## New in engine-v0.4.2: Ternary-Bonsai-2.5-27B Q2_0 prefill

The result of an automated prefill hill climb on PrismML's Ternary-Bonsai-2.5-27B `Q2_0`, on one P100, starting from engine-v0.4.2's Bonsai decode import (`14949c7d`). Its judge measured cold 4,096-token prompt prefill (`prefill_tps`), held MTP decode (`decode_mtp_tps`) and plain decode (`decode_tps`) within 1%, peak card memory at most 15,800 MiB at 64K context, and output fidelity against stock llama.cpp v1.1.0 CPU reference.

- **The climb:** 39 submissions, 2 confirmed improvements (champions 2 and 3), cold 4,096-token prefill from 143.4 to 256.71 tok/s (+78.9%, 1.789×, the product of the confirmed gains; TTFT 28.56 s to 15.96 s in the last confirmation), MTP decode 60.19 to 60.27 tok/s, plain decode 34.97 to 35.16 tok/s (39.85 after 512 tokens, 31.01 after 32,000), draft acceptance 67.94%, free card memory improved from 2,174 to 2,454 MiB at 64K.
- **What changed,** all on by default on sm_60:
  - **Batched `Q2_0` half2 prefill GEMM & direct fp16 conversion** (`convert.cu`, `pn-gemm-sm60.cu`, `pn-gemm-sm60.cuh`, `ggml-cuda.cu`): adds a vectorized `Q2_0 -> fp16` converter (`dequantize_block_q2_0_f16`), routes batched `Q2_0` prefill `MUL_MAT` (`n > 8`) through the existing sm_60 half2 GEMM (`ggml_cuda_q2_h2_sm60_applies`, `seg = 0` at every depth), and enables the fused SwiGLU epilogue (`ggml_cuda_try_pn_glu`) for batched `Q2_0` gate/up pairs.
- **Rebuilt from the run's export:** the 2-patch ancestry chain from `14949c7d` through `ba900cc1` to champion 3 (`b50c8bf4`), checked blob for blob against every patch's index lines (5 blobs, 0 mismatches, engine tree `36092ec6`). All 4 files match champion 3 byte for byte before merging Inkling-2-Mini prefill's disjoint hunks in `ggml-cuda.cu`. Scanned for lab-only and private terms: 0 hits.
- **Output:** switching batched `Q2_0` prefill from fp32 cuBLAS to fp16 half2 accumulation stays within the judge's KL and top-1 limits (greedy match 84.375%, draft acceptance 67.94% in the final confirmation).

## New in engine-v0.4.2: Inkling-2-Mini decode

The result of an automated decode hill climb on Thinking Machines' Inkling-2-Mini in LookAtMyQuant's 12.8 GB pack, on one P100, which started from engine-v0.4.0's import (`2de2132a`). Its judge measured streamed greedy decode after a 512- and a 32,000-token prompt (the geometric mean of the two medians) and held cold 4,096-token prefill within 2% per step / 3% total, peak card memory at most 15,800 MiB at 32K context, and the output against the pack's own float32 reference (prefill mean KL at most 0.001 nat, top-1 agreement at least 98.5%, at least 3 of 4 greedy chat replies matching, decode KL at most 0.001 nat, no NaN/Inf logits).

- **The climb:** 102 submissions, 18 confirmed improvements, decode from 26.95 to 47.33 tok/s (+76.66%, the product of the confirmed gains; 28.55 to 49.98 tok/s after 512 tokens and 25.45 to 44.80 after 32,000, in the last confirmation), prefill held at 239.57 tok/s (from 239.95), 100% greedy match, 2,120 MiB free at 32K.
- **What changed,** all on by default with no new required switch (env vars only turn individual paths off):
  - **One-query indexed-bias decode flash attention** (`fattn-ibias-dec.cu`, `fattn-ibias-dec.cuh`, `fattn.cu`): replaces TILE on one-query decode with f16 K/V and D = 128; one CTA per (KV head, KV split) covers the whole GQA group, accumulates KQ/softmax/VKQ in F32, and skips fully masked chunks outside the sliding window. `GGML_CUDA_FATTN_IBIAS_DEC=0` restores TILE. Prefill is unchanged.
  - **Trellis & packed decode GEMV kernels** (`ink2.cu`, `ink2.cuh`): trellis code tables (`ht*`, `rtr*`) staged in shared memory as exact f16 bits widened on read (`GGML_INK2_TAB16=0` restores f32); `x` staged with a 20-float stride per 16-weight chunk to eliminate 4-way shared-memory bank conflicts (`GGML_INK2_XPAD=0` restores dense); `ht3` state table pre-hashed into a 16 KiB device table built once on first decode (`GGML_INK2_PREHASH=0` turns it off); per-format launch shapes (2 rows/pass for NVFP4 experts, 4 rows/pass for the output head, next-chunk code prefetch for `ht3`/`lm6`); early f16 scale prefetch before table/`x` staging; and merged dense decode GEMVs (`mul_mat_multi` in `inkling2-loop.cpp`, `ink2_mul_mat_multi_kernel` in `ink2.cu`, `INK2_MULTI_OFF=1` turns it off) combining q/rel/o-gate into one launch and k/v into another.
  - **Templated & batched Hadamard rotations** (`ink2.cu`, `ggml.c`, `ggml-cpu/ops.cpp`, `ggml.h`, `ggml-cuda.cu`): multi-set input rotations (`ggml_ink2_rht_sets`, `INK2_RHT_NO_MULTI=1` turns it off), templated split RHT (`ink2_rht_split_t_kernel<A, B, BW>` with odd-padded rows and register butterflies, `BW = 6` for 32×72, `GGML_INK2_RHT_NO_SPLIT_T=1` turns it off), mixed-size attention output rotations (`ink2_rht_mixed_kernel`, `INK2_RHT_NO_MIXED=1` turns it off), and producer-prologue rotation bridges (`ggml_ink2_rht_pro`, fusing SwiGLU into trellis down-expert input RHT and `sigmoid(og) * attn` into `o`'s input RHT).
  - **Decode glue, launch batching & sibling bundles** (`ink2-glue.cu`, `ggml-inkling2.h`, `inkling2-loop.cpp`): compile-time glue kernels (`k_ink2_ctl_part_t`, `k_ink2_ctl_blend_t`, `k_ink2_slotsum_t`, `GGML_INK2_GLUE_RT` selects runtime originals); two-kernel depth mix (`k_ink2_mix_part` + `k_ink2_mix_out`); batched gated-visit front ends (message mix per loop pass, 3-way control down/blend, 3-row fused RMS norm); in-place conv history views (`ink2_rs_identity`, skipping 47 per-visit `GET_ROWS` gathers per token, `INK2_RS_GATHER=1` restores gathers); residual adds and MoE slot sum folded into the 64-thread conv glue kernel; sibling bundles (`k_ink2_clip3x`, `k_ink2_table_sr2`, `ink2_rht_router_kernel` with batched router GEMV pair loads, `INK2_NO_BUNDLE=1` turns them off).
  - **256-thread bitwise-equivalent RMS norm, shared across models** (`norm.cu`, `rms_norm_f32_v1024<NS, pre_add>`): for 1 to 24 rows (1 row in the pre-add form) with `ncols` in `(1024, 8192]`, replaces the 1024-thread block with 256 threads replaying four virtual warps each in the same summation order, producing identical bits. Applies to every model using `rms_norm_mul_f32_cuda` or `rms_norm_f32_plain_cuda` in that range; `GGML_CUDA_RMS_V1024=0` restores the 1024-thread kernels.
- **External ideas credited (no code copied):**
  - Padded `x` in shared memory for packed expert GEMVs and the single-launch multi-matrix decode pattern draw on [Megla123/Scream-P100](https://github.com/Megla123/Scream-P100) (MIT, branch `inkling2`, `engine-inkling2/src-1c`) and [KaneQuah/p100-optimization-q8](https://github.com/KaneQuah/p100-optimization-q8) (MIT, `ggml_cuda_try_fuse_mmvq_multi`).
  - Skipping redundant per-layer recurrent-state gathers on single-sequence decode draws on upstream llama.cpp discussion (issue #28841, PR #30139, MIT).
- **Rebuilt from the run's export:** the 14-patch ancestry chain from `2de2132a` to champion 19 (`cef3e602`), checked blob for blob against every patch's index lines (51 blobs, 0 mismatches, engine tree `ee55cdf9`). All four off-branch champions (6, 8, 11, 15) were ported onto the chain before champion 19, so every confirmed gain of the run is present. Applied onto engine-v0.4.1 with zero source-file overlap (all 13 code files match champion 19 byte for byte, and all 7 of engine-v0.4.1's North-Mini-Code prefill files are untouched). Scanned for lab-only and private terms: 0 hits.
- **Output:** champion 2 (`fattn-ibias-dec.cu`) switched decode attention accumulation from half2 to F32 inside the pack's reference limits; champions 3 through 19 keep bitwise-identical logits to champion 2. These numbers are the climb's, on engine-v0.4.0's base; the release gate measures this engine.

## New in engine-v0.4.2: Ternary-Bonsai-2.5-27B Q2_0 & MTP decode

The combined result of an automated goal campaign and decode hill climb on PrismML's Ternary-Bonsai-2.5-27B (`qwen35`, 64 hybrid full-attention/GDN blocks plus block 64 MTP draft head in `Q4_0`, 402 `Q2_0` ternary tensors in a block-1024 Hadamard-rotated basis) on one P100, starting from engine-v0.4.1 (`8a0a93ce`). Its judge measured streamed greedy decode with MTP drafting on 12 realistic chat, code and prose prompts (`decode_mtp_tps`), held plain decode (`decode_tps`, 512 and 32K) and cold 4,096-token prefill (`prefill_tps`) within 2% per step / 3% total, peak card memory at most 15,800 MiB at 64K context, and every reply against stock llama.cpp v1.1.0 CPU reference (at least 3 of 4 greedy replies matching with and without drafting, decode KL ≤ 0.001 nat, prefill bounds met, no NaN/Inf logits).

- **The runs:**
  - **Goal campaign** (champion 2, commit `04815e67`): met all 7 goals, taking plain decode to 38.73 / 30.28 tok/s (vs stock llama.cpp v1.1.0's 17.77 / 15.97) and MTP decode to 52.57 tok/s on the hill-climb cell (vs stock's 24.42 tok/s).
  - **Decode hill climb:** 32 submissions, 6 confirmed improvements, MTP decode from 52.57 to 59.83 tok/s (+13.27%, product of confirmed gains; 2.45× stock llama.cpp v1.1.0), plain decode from 34.13 to 35.54 tok/s (40.37 after 512 tokens, 31.28 after 32,000), prefill held at 143.68 tok/s (from 143.52), draft acceptance held at 68.07%, 100% greedy match, 2,174 MiB free at 64K.
- **What changed,** all on by default on sm_60 (switches only turn paths off):
  - **Exact-integer HFMA2 `Q2_0` GEMV for sm_60** (`mmvq-q2-sm60.cu`, `mmvq-q2-sm60.cuh`, `mmvq.cu`, `common.cuh`, `ggml-cuda.cu`, `norm.cu`): replaces emulated-DP4A `Q2_0` MMVQ for 1 to 8 columns when `K % 1024 == 0` (exact integer dot per 32-weight block, one-time per-tensor ternary scan cached per pointer; `GGML_CUDA_Q2_SM60=0` restores stock MMVQ). For 3 to 8 verify columns, stages activation words once per call in a pre-pass fused into `q8_1` quantization and cached across sibling matmuls (`GGML_CUDA_Q2S_STAGE=0` turns it off), with PTX odd-t lane sum reduction in `mmv_q2_0_sm60_pre<3,4>`.
  - **Load-time fused Qwen3.5 decode projections** (`llama-model.cpp`, `llama-model-loader.cpp`, `llama-model-loader.h`, `llama-graph.cpp`, `qwen35.cpp`): fuses `attn_q|k|v` (16 full-attention layers) and `ffn_gate|up` (all 64 layers) into single parent tensors on GPU layers for decode and draft-verify batches (`n_tokens <= 8`, skipped when LoRA adapters are loaded), and allows `ssm_beta|ssm_alpha` fusion when both share the same Hadamard transform.
  - **GDN launch-count fusions** (`ggml-cuda.cu`, `chain.cu`, `chain.cuh`): fuses `RMS_NORM -> SCALE`, and extends `k_elem_chain` with row-period broadcast (`bcast = 2`) to fold GDN `alpha + ssm_dt` bias at verify widths `T > 1`.
  - **Drafting settings & docs/tests** (`engine/draft/p100-mtp.json`: `draft-mtp`, `n_min 0`, `n_max 2`, `p_min 0.1`; `engine/docs/bonsai2.md`; `engine/tests/test-backend-ops.cpp`).
- **Rebuilt from the runs' exports:** the 6-patch ancestry chain from engine-v0.4.1 (`8a0a93ce`) through `04815e67` to champion 7 (`c01614cb`), checked blob for blob against every patch's index lines (26 blobs, 0 mismatches, engine tree `96480d04`). Champion 7 ported off-branch champion 5 onto champion 6, so every confirmed gain is present. Stacked onto `release/engine-v0.4.2` cleanly with 14 files matching champion 7 byte for byte and disjoint hunks merged cleanly in `ggml-cuda.cu` and `norm.cu`. Scanned for lab-only and private terms: 0 hits.
- **Output:** exact-integer `Q2_0` dot products and bitwise-equivalent decode fusions keep `draft_accept_pct` at 68.0711% and 100% greedy match across all 6 promotions. These numbers are the climb's on engine-v0.4.1's base; the release gate measures this combined engine.

## From engine-v0.4.1: North-Mini-Code-1.0 prefill

The result of an automated prefill hill climb on North-Mini-Code-1.0 in Unsloth's UD-IQ3_XXS file, on one P100, which started from engine-v0.3.0 with the fix for a load with no GPU (tensorless `6ca26460`). Its judge measured the time to first token of a cold 4,096- and 32,768-token code prompt (their geometric mean) and held decode to 1% below the starting point, sampled decode to 3%, the teacher-forced output against the starting point's own (mean KL at most 0.005 nat, top-1 agreement at least 97.5%), and the card's free memory.

- **The climb:** 62 submissions, 6 confirmed improvements, prefill from 386.67 to 527.96 tok/s (+36.6%, the product of the confirmed gains; 446.5 to 642.1 tok/s at 4K and 334.8 to 434.2 at 32K, in the last confirmation), decode 72.84 to 72.70 tok/s.
- **What changed,** all in the sm_60 CUDA code for prompt processing, on by default (no new switch):
  - the MMQ tile table for IQ2_S and IQ3_S on sm_60: I = 32 in place of 64 for the non-fallback rows (`mmq-config-pascal-older.cuh`);
  - for a batched `MUL_MAT_ID`, a list built on the device of the non-empty (expert, column tile) pairs, so the expert MMQ launches only those tiles (`mmid.cu`, `mmq.cu`, `mmq.cuh`);
  - the MMQ dot kernels: a guard for the columns past the tile's last, and bodies specialised at compile time by a warp's number of active columns, with no column branch (`mmq-vec-dot.cuh`);
  - on sm_60, which has no DP4A instruction, the MMQ dot of four int8 pairs as four 16-bit multiply-adds (`mad.wide.s16`) after a byte permute, in place of four VMADs; the integer sum is exact, so it equals `ggml_cuda_dp4a`, which the decode kernels keep (`mmq-vec-dot.cuh`);
  - min-blocks 1 for the D = 128 many-query flash-attention tile, which engine-v0.3.0 gave only to D = 256 under `GGML_CUDA_FATTN_TILE_OCC1`: its shared memory already allows one block per SM, and min-blocks 2 capped it at 128 registers (`fattn-tile.cuh`).
- **Not included:** the climb's sixth gain, a skip of fully masked key chunks in the flash-attention tile (+1.3%), is not in the last champion, which was built on the champion before it. The two were never measured together.
- **Rebuilt from the run's export:** the champion's patch against `6ca26460`, whose result is the champion's tree, `44809b93`, exactly. Then the change was applied onto engine-v0.4.0: six files are the champion's byte for byte, and `fattn-tile.cuh` keeps engine-v0.4.0's indexed-bias code with the champion's two-line change. Scanned for lab-only and private terms: 0 hits.
- **Output:** each change was made to keep the arithmetic's order, and the judge's teacher-forced checks held. These numbers are the climb's, on engine-v0.3.0's base; the release gate measures this engine.

## From engine-v0.4.0: Inkling-2-Mini

The result of an automated goal campaign on one P100, which started from engine-v0.3.0: make the engine run Thinking Machines' Inkling-2-Mini (`inkling2_loop`: 24 layers, 8 of 128 experts per token, a core of middle layers run three times) from LookAtMyQuant's 12.8 GB pack (`inkling2-packed-v1`, 63 files), read in place, at a 32K context on the card. Its judge held the output against the pack's own float32 reference; champion 7 met all seven of the campaign's goals and passed the held-out checks.

- **What it adds:** the `inkling2_loop` model, which memory-maps the pack's files in place; the pack's trellis, Lloyd-Max and NVFP4 decoders for the CPU and for sm_60; flash attention with an indexed relative-position bias; a prepare step, `tools/inkling-prepare/prepare.py` (python3 and numpy only), which writes a small GGUF naming the pack's arrays by file and offset; and `tools/inkling-dump`. The new model code takes effect only for `inkling2_loop`, and the indexed bias only when a graph passes one.
- **Where it comes from:**
  - `ggml/include/ggml-inkling2.h`, `tools/inkling-dump/check_rows.py`: ports of LookAtMyQuant's
    `runtime_cuda/inkling/formats.py` and `format_metadata.py` decoders (github.com/ShinMegamiBoson/lookatmyquant, MIT;
    its notice is the repository's `LICENSES/lookatmyquant-MIT.txt`).
  - `src/models/inkling2-loop.cpp`: written for this tree after transformers' `modeling_inkling2_loop.py` (Apache-2.0) and
    the design of upstream llama.cpp's `src/models/inkling2.cpp` / `inkling2-loop.cpp` (MIT): slot numbering, depth mix,
    message gates, convolutions with recurrent state, the sink folded into the bias table.
  - `tests/inkling2/reference_logits.py` wraps LookAtMyQuant's `reference.py` with the embedding kept in float32.
  - `ggml_flash_attn_ext_add_indexed_bias` (`ggml.c`, CPU `ops.cpp`, CUDA TILE kernel): the contract of upstream llama.cpp
    PR 32740 (MIT), F32 table [n_bins, n_head, T] and I32 index [n_kv, T]; inkling2_loop feeds it its sink-folded relative
    bias table and the relative-position index, so attention runs as flash attention without a dense KQ bias.
- **The host sync schedule, for every model** (`ggml-cuda.cu`): `GGML_CUDA_SYNC_SCHED` sets how the host thread waits in a CUDA synchronize: `blocking` (sleep until the GPU signals), `yield`, `spin`, or `auto`, the CUDA driver's default, which engine-v0.3.0 and earlier always used. Engine-v0.4.0 defaulted to `blocking`; engine-v0.4.2 defaults to `spin` (from the Inkling-2-Mini prefill hill climb). On the release gate's P100, `blocking` read about 1% slower than `auto` for Qwen3.8-27B-PN3, so the three released recipes set `auto`; the Inkling-2-Mini recipe keeps the default.
- **Rebuilt from the run's export:** the 4-patch attempt chain from engine-v0.3.0 to champion 7, checked blob for blob against every patch's index lines. One file of the champion is left out, `tests/inkling2/g3.sh`, a scratch script with a development machine's paths; nothing else differs from the champion's engine tree.

## From engine-v0.3.0: North-Mini-Code-1.0 decode

The result of an automated decode hill climb on CohereLabs' North-Mini-Code-1.0 (cohere2moe: 128 experts, 8 active, a 4,096-token sliding window on 36 of 49 layers) in Unsloth's UD-IQ3_XXS file, on one P100. Its judge measured greedy decode after a cold 4,096- and 32,768-token code prompt, and held every change's teacher-forced output against the starting point's own (mean KL at most 0.003 nat, top-1 agreement at least 98%).

- **The starting point** (engine-v0.2.0 plus one fix): the sliding-window KV cache keeps room for two ubatches, so a prompt longer than the window no longer streams nothing (`src/llama-kv-cache-iswa.cpp`).
- **The climb:** 127 judged submissions, 22 confirmed improvements, decode from 42.03 to 72.62 tok/s (+74.25%, the product of the confirmed gains; 49.28 to 79.77 after a 4K prompt, 35.83 to 66.06 after 32K), sampled decode +61.7%, prefill unchanged. 0 of the judge's greedy replies changed.
- **What changed,** all on the CUDA path and on by default for this model (switches only turn them off):
  - flash attention for one decoded token with a q8_0 KV cache at head size 128: a 16-lane KQ mapping, one K load shared by the two query heads of a group (and a four-head path for long contexts), a transposed reduction, whole-row KQ, and the KV split count chosen by context length (`fattn-vec.cuh`, `fattn-common.cuh`);
  - the Q6_K attention projections: rows per warp from the device fill, a fused activation prep, a prep cache shared by Q, K and V, a load-time merge of Q, K and V into one GEMV, and the router GEMV as tail CTAs of that launch (`mmvh-sm60.cu`; `GGML_CUDA_MMV_SM60_QKV_ROUTER=0` turns the last off);
  - the experts: IQ3_S rows owned by a warp for the down projection, a leaner IQ2_S dot product for gate and up (`GGML_CUDA_IQ2S_NO_DIET` at build time turns it off), one q8_1 quantization shared by gate and up, and SwiGLU writing q8_1 for the down projection (`mmvq.cu`, `vecdotq.cuh`, `unary.cu`; `GGML_CUDA_SWIGLU_Q8_OFF=1` turns the last off);
  - the MoE tail (router weights, sum and the residual add) as one kernel (`moe-weighted-reduction.cu`), and the Q and K RoPE fused with the q8_0 KV cache write (`rope.cu`);
  - graph order in `src/models/cohere2moe.cpp` and contiguous one-token Q/K/V views in `src/llama-graph.cpp`, so the fusions above can match.
- **Output over long contexts:** below about 8,192 tokens of context the output is bit-identical to the starting point's. Above it, kernels chosen by context length change the summation order, and the output differs from the starting point's inside the climb's limits.
- **Rebuilt from the run's export:** the 17-patch attempt chain from the starting point to the champion, checked blob for blob against every patch's index lines, then scanned for lab-only and private terms (0 hits).

## From engine-v0.2.0

### What the export changed

Research-only files were left out: `.auto/`, `v2-lane.env`, `verdict.txt`, `HISTORY-MAP.tsv` (9 files: autoresearch state, the research lane's switch file, a status note, a commit map).

Comment lines that pointed into the private research repository were rewritten, one line for one line, so line numbers and compiled code are unchanged:
- `ggml/src/ggml-cuda/fattn-sm60.cu:2`
- `ggml/src/ggml-cuda/mmvh-sm60.cu:2`
- `ggml/src/ggml-cuda/mmvh-sm60.cuh:1`
- `ggml/src/ggml-cuda/pn-sm60.cu:3`
- `ggml/src/ggml-quants.c:169`
- `tests/test-pn-format.cpp:3`

### Changed after the export

One fix was made in this repository, on top of the exported research commit. It is not part of what the hill climb's judge measured:

- **A held prompt batch reported the wrong minimum position** (`src/llama-context.cpp`, with `seq_pos_min_is_last()` in `src/llama-memory.h`, `llama-memory-recurrent.h`, `llama-memory-hybrid.h` and `llama-memory-hybrid-iswa.h`). While `llama_context::decode` holds a prompt batch, `llama_memory_seq_pos_min` has to answer for it. It answered with the batch's first position. A memory with a recurrent state reports its last position there, and `llama-server` records its context checkpoints with that value, so a checkpoint came out one token short. The next request that reused the prompt cache then asked for a rollback the recurrent state cannot do, and the server aborted with `failed to remove sequence`. The judge sent every prompt with `cache_prompt` false, so no judged run reached it. The fix reports the position the memory will report once the batch is applied.

## Changed after the import (engine-v0.3.0)

- **A load with no GPU aborted** (`src/models/cohere2moe.cpp`): the load-time merge of a layer's Q, K and V weights into one tensor made them views of it, and on the CPU the weights are mapped from the file tensor by tensor, where a view can't be mapped (`GGML_ASSERT(tensor->view_src == NULL)` in `ggml_backend_tensor_alloc`). The merge now happens only for a layer on a GPU, so a layer on the CPU loads its three weights as before. On the P100 every layer is on the GPU, so what the judge measured is unchanged. Checked with the release's image and no GPU: the model loads and answers.
- **A guard for the router CTAs** (`ggml/src/ggml-cuda/mmvh-sm60.cu`, `try_q6k`): the QKV-with-router launch now refuses, and its caller runs both nodes alone, when the activation pointer it would give the router is null. The checks before it already hold the router to the one-column case, so the branch is never taken and the output is unchanged; it keeps a later change to the fused-prep condition from handing the router a null pointer.

The upstream license is in `LICENSE`; tensorless's own changes are Apache-2.0 (see the repository's `NOTICE`).

## Known issue

The CPU backend's PN dot product (`ggml_vec_dot_pn_t_q8_0` in `ggml-cpu/quants.c`) shifts by element index instead of pair index and decodes most PN weights wrong. GPU paths are correct and every tensorless recipe runs the whole model on the GPU; do not run PN models on the CPU backend or with partial offload until it is fixed.
