# Receipt: shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB on one Tesla P100, engine-v0.4.2

What has been measured for `recipes/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB/p100.toml`, by whom, and on what. Numbers go here only with their scope.

**Status: draft. engine-v0.4.2's published image has not been measured with this model yet.** The numbers below are the research builds': the decode and prefill hill climbs' judges measured source builds of their champion commits on one P100. tensorless v0.4.2 was released with this recipe as a draft: the published image, `0.4.2-sm60` (`sha256:3b7e32653b76edad4b08a48155cfb448a6d4e58dd808dbd5fa0aa3a4ffc5e739`, built by CI as `0.4.2-rc3-sm60` from `f43ec9c` and promoted without a rebuild), has not yet passed the P100 release gate. The three released launch targets stay on `engine-v0.4.1` (`0.4.1-sm60`), and this recipe pins `0.4.2-sm60` as a draft (`--allow-draft`).

## What changed from engine-v0.4.0

engine-v0.4.2 adds two automated hill climbs on this model (`engine/PROVENANCE.md`), plus the Ternary-Bonsai-2.5-27B `Q2_0` campaigns and engine-v0.4.1's North-Mini-Code-1.0 prefill work:

- **Decode hill climb** (champion 19, commit `cef3e602`, 102 attempts, 18 confirmed improvements): one-query indexed-bias decode flash attention (`fattn-ibias-dec.cu`), fp16-table trellis and packed decode GEMVs with bank-conflict-free activation staging (`ink2.cu`), templated/batched Hadamard rotations, compiled decode glue and sibling bundles (`ink2-glue.cu`, `inkling2-loop.cpp`), and a bitwise-equivalent 256-thread RMS norm (`norm.cu`).
- **Prefill hill climb** (champion 37, commit `0d02a990`, 281 attempts, 36 confirmed improvements): 64×64 tiled dense/routed prefill cores and overflow-safe fp16 HFMA2 NVFP4 + trellis cores (`ink2-tile.cu`, `ink2.cu`), fused prefill depth-mix/conv/gate-norms and single-launch learned cuBLAS chunk rotations (`ink2-pf.cu`, `prefill-chunk-launch.cu`), live-chunk flash-attention KV masks (`fattn-tile.cuh`), outputless ubatch pairing (`llama-context.cpp`), 256-byte per-thread CUDA stack reserve, and default `GGML_CUDA_SYNC_SCHED` changed from `blocking` to `spin` (`ggml-cuda.cu`).

All changes are on by default with no new required recipe switch. `[run]` keeps the same flags and 21 engine switches as [engine-v0.4.0's receipt draft](../engine-v0.4.0/Inkling-2-Mini-LookAtMyQuant-12.8GB-p100.md).

## What the judges measured

Source builds of each climb's final champion on one Tesla P100, timed from outside the engine by the judge's client.

| Measure | engine-v0.4.0 goal (champ 7) | Decode climb (champ 19) | Prefill climb (champ 37) | Scope |
|---|---:|---:|---:|---|
| Decode after a 512-token prompt | 28.52 tok/s | 49.98 tok/s | **50.66 tok/s** | median of 3 greedy replies of 128 tokens, cold prompt |
| Decode after a 32,000-token prompt | 25.45 tok/s | 44.80 tok/s | **45.28 tok/s** | median of 2 greedy replies of 128 tokens, cold prompt |
| Geometric-mean decode metric | 26.95 tok/s | 47.33 tok/s (+76.7%) | **47.87 tok/s** | geomean of 512 and 32,000 medians |
| Prefill, 4,096-token prompt | 239.89 tok/s | 239.57 tok/s | **597.98 tok/s** (+149.1%) | cold prompt, median of 3 (TTFT 17.09 s → 6.85 s) |
| Least card memory free at 32K | 2,118 MiB | 2,120 MiB | 530 MiB | 32,768-token context, within the 15,800 MiB peak cap |
| Greedy chat replies matching reference | 4 / 4 (100%) | 4 / 4 (100%) | 4 / 4 (100%) | against LookAtMyQuant's float32 reference |

- Both climbs held every promotion to the pack's float32 reference guards (`kl_mean <= 0.001`, `kl_worst_ratio <= 0.25`, `top1_pct >= 98.5%`, `greedy_pass >= 3`, `decode_kl_mean <= 0.001`, `bad_positions == 0`, plus held-out confirmation on 8 held-out 512-token windows and 16 held-out greedy chats requiring at least 14 of 16 matches).
- Champions 2 through 30 of the prefill climb kept bitwise-identical logits; champions 31 through 37 introduced fp16 HFMA2 prefill accumulation for NVFP4 and trellis formats inside those reference bounds.
- The recipe's `decode_tps.short` (`50.66`), `decode_tps.ctx_32k` (`45.28`), and `prefill_tps.ctx_4k` (`597.98`) are from champion 37's final confirmation. Unlike the other recipes, `short` is after a 512-token prompt, not 4,096.

## Not measured yet

- **The published `0.4.2-sm60` image** (`sha256:3b7e32653b76edad4b08a48155cfb448a6d4e58dd808dbd5fa0aa3a4ffc5e739`) on a real P100, with Inkling-2-Mini or with any of the three released launch targets (which stay on `0.4.1-sm60` until gated).
- **The combined tree:** Inkling-2-Mini's prefill climb ran on `055cd3f1` (without Ternary-Bonsai-2.5-27B's `Q2_0` changes stacked on `release/engine-v0.4.2`). Those changes touch `Q2_0`, Qwen3.5 decode projections, and GDN kernels, and are disjoint from Inkling-2-Mini's code paths, but the combined image has not yet been measured on a P100.
- **`tensorless bench`** on this model, quality benchmarks (GSM8K, HumanEval), `/v1/chat/completions` thinking rendering, the prompt cache across turns, contexts above 32,768 tokens, speculative decoding, and a load with no GPU.
