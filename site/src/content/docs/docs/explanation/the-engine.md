---
title: "Where the engine comes from"
description: "The engine's lineage from llama.cpp, what the tensorless fork adds, and the automated hill climbs that made it fast."
type: explanation
sidebar:
  order: 3
---

The tensorless engine is a fork of llama.cpp, several forks deep, with kernels written for the Tesla P100. This page explains where it came from, what it adds, and how it was tuned by automated hill climbs and goal campaigns across Qwen3.8-27B-PN3, North-Mini-Code-1.0, Inkling-2-Mini and Ternary-Bonsai-2.5-27B.

## The lineage

```mermaid
flowchart LR
    A["llama.cpp / ggml<br/>ggml-org"] --> B["llama-cpp-turboquant<br/>TheTom"]
    B --> C["llamAmpere<br/>JakeATX, 2cb16936"]
    C --> D["tensorless engine<br/>engine-v0.4.2"]
```

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** is the foundation: the GGUF format, the quantization types, `llama-server` and the CUDA backend.
- **[llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)** added TurboQuant KV-cache types and native multi-token prediction.
- **[llamAmpere](https://github.com/JakeATX/llamAmpere)** added an EXL3 path and Qwen3.8 work. The tensorless engine starts from its commit `2cb16936`.

All three are MIT-licensed, and their notices travel with the engine. tensorless's own changes are Apache-2.0. The [credits](../project/credits.md) name everyone else whose work shaped it.

## What the fork adds

Compared with its upstream base, the engine at engine-v0.2.0 changed 64 files, engine-v0.3.0 changed 18 more from there, engine-v0.4.0 changed 41 more, 17 of them new, engine-v0.4.1 changed 7 more, and engine-v0.4.2 changes 43 more, 9 of them new. The main additions, listed in [`engine/PROVENANCE.md`](https://github.com/iammrduncan/tensorless/blob/main/engine/PROVENANCE.md):

- **P100 decode kernels.** Split-KV flash-decoding attention over a q4_0 KV cache, quantized GEMVs for `sm_60` (including an IQ3_XXS kernel that decodes through an fp16 table), Q3_K, Q4_K and Q6_K kernels, an output-head kernel, prefill dequantization and chunked GEMM, and fused norms.
- **The PN weight types,** `pn3t` and `pn4t`, with a CPU reference decoder, CUDA dequantization and `sm_60` GEMV kernels. See [Why a P100-native weight format](pn-format.md).
- **The PN prefill path,** new in engine-v0.2.0: GEMM kernels for a prompt's batched products of PN weights, in place of dequantize-to-fp32 plus cuBLAS SGEMM. See [The prefill climb](#the-prefill-climb).
- **Decode paths for North-Mini-Code-1.0,** new in engine-v0.3.0: one-token attention over a q8_0 KV cache, Q6_K, IQ2_S and IQ3_S GEMVs for its attention and its experts, and fusions for its mixture-of-experts layers. See [The North-Mini-Code climb](#the-north-mini-code-climb).
- **Inkling-2-Mini, read in place,** new in engine-v0.4.0: Thinking Machines' Inkling-2-Mini (`inkling2_loop`) from LookAtMyQuant's pack of 63 files, with the pack's trellis, Lloyd-Max and NVFP4 decoders for the CPU and for `sm_60`, flash attention with an indexed relative-position bias, and a prepare step that writes a small GGUF naming the pack's arrays. See [The Inkling-2-Mini campaign](#the-inkling-2-mini-campaign).
- **A host sync schedule,** new in engine-v0.4.0: `GGML_CUDA_SYNC_SCHED` sets how the host waits for the GPU. Its unset default was `blocking` in engine-v0.4.0 and engine-v0.4.1, and is `spin` in engine-v0.4.2; the released recipes keep `auto` ([Engine switches](../reference/engine-switches.md#the-host-sync-schedule)).
- **Prefill paths for North-Mini-Code-1.0,** new in engine-v0.4.1: a smaller MMQ tile for its IQ2_S and IQ3_S experts on `sm_60`, expert MMQ launched only for the tiles that hold tokens, MMQ dot kernels specialised by a warp's number of active columns and built from 16-bit multiply-adds where `sm_60` has no DP4A instruction, and more registers for the many-query flash-attention tile at head size 128. See [The North-Mini-Code prefill climb](#the-north-mini-code-prefill-climb).
- **Inkling-2-Mini decode and prefill, and Ternary-Bonsai-2.5-27B `Q2_0`,** new in engine-v0.4.2: one-query indexed-bias decode flash attention, fp16-table trellis and packed decode GEMVs, templated Hadamard rotations, tiled fp16 HFMA2 prefill cores, live-chunk flash-attention masks, exact-integer HFMA2 `Q2_0` `sm_60` GEMV, load-time fused Qwen3.5 decode projections, `Q2_0` half2 prefill, and a bitwise-equivalent 256-thread RMS norm for small decode batches. See [The Inkling-2-Mini and Bonsai climbs](#the-inkling-2-mini-and-bonsai-climbs).
- **Tools for checking it:** a teacher-forced logits tool and golden tests for the PN format.

The P100 kernels for standard weight types are opt-in. An environment variable such as `GGML_CUDA_FATTN_SM60=1` switches one on, and the recipe sets exactly the switches that were measured. The PN kernels, the prefill path included, run whenever a tensor is `pn3t` or `pn4t`, North-Mini-Code-1.0's decode and prefill paths are on by default, and a few exact changes, such as the IQ2 shared-memory codebook, are on by default on sm_60. The [engine switches reference](../reference/engine-switches.md) lists them.

## Tuned by automated hill climbs

Most of the engine's speed came from **hill climbs**: long runs in which AI agents proposed changes to the engine, and a judge measured each one and kept it only if it was faster and still correct. On Qwen3.8-27B-PN3, the first climb made decode faster and produced engine-v0.1.0. The second started from that release, made prefill faster, and produced engine-v0.2.0. The third started from engine-v0.2.0, made North-Mini-Code-1.0's decode faster, and produced engine-v0.3.0. A fourth campaign, not a climb but a goal campaign, started from engine-v0.3.0 and made the engine run a new model, Inkling-2-Mini: engine-v0.4.0. The fifth campaign, a fourth climb, started from engine-v0.3.0 with one fix and made North-Mini-Code-1.0's prefill faster; its champion, applied onto engine-v0.4.0, is engine-v0.4.1.

All three ran on [Thermite](https://usethermite.com), an open-source autoresearch harness ([source](https://github.com/iammrduncan/thermite)). Thermite's central idea is that the agents do not decide what counts as better:

- **Agents propose.** Each attempt is a change to the engine's code, proposed by an AI model.
- **A judge measures.** The judge builds the change, runs it on a real P100 and times it from outside the engine. The agents cannot see the judge's held-out checks or change how it measures.
- **Guards hold the numerics.** An attempt that is faster but changes the model's output beyond its bars is rejected, however fast it is.
- **Only confirmed wins are kept.** A faster attempt is measured again before it becomes the new best, the **champion**. Each new champion only has to beat the one before it.

### The decode climb

The numbers for the climb that produced engine-v0.1.0:

| | |
|---|---:|
| Judged attempts | 131 |
| Confirmed improvements | 28 |
| Qwen3.8-27B-PN3 decode at the start (code / prose prompt) | 7.74 / 7.73 tok/s |
| Qwen3.8-27B-PN3 decode at the end (code / prose prompt) | 30.06 / 30.18 tok/s |
| Speed-up | 3.89× |

Short context means 256 greedy tokens after a cold prompt of about 600 tokens, on one P100.

### The prefill climb

In engine-v0.1.0, every batched product of PN weights in a prompt dequantized the weight to fp32 and ran cuBLAS SGEMM. The second climb replaced that path. The numbers for the climb that produced engine-v0.2.0:

| | |
|---|---:|
| Attempts | 369 |
| Promoted improvements | 26 |
| Qwen3.8-27B-PN3 prefill at the start (code / prose prompt) | 121.4 / 119.6 tok/s |
| Qwen3.8-27B-PN3 prefill at the end (code / prose prompt) | 200.1 / 198.9 tok/s |
| Speed-up | 1.65× |
| Qwen3.8-27B-PN3 decode at the start and at the end (code prompt) | 29.95 and 30.43 tok/s |

Prefill is one cold prompt of about 4,100 tokens, timed from the request to the first token, on one P100. The decode was a guard in this climb: no step could leave it more than 1% below the starting point.

The first ten promotions left the arithmetic of a full 512-token batch as it was: faster dequantization, GEMM kernels that add each output's products in cuBLAS's order, and dequantizing the next weight while the current product runs. They reached 152 tok/s. The rest came from doing the deeper blocks' products on fp16 operands with fp32 sums (the P100 runs fp16 arithmetic at twice its fp32 rate), and from running two 512-token batches of a prompt as one. Those steps change the arithmetic, so the numerics bars below decided how far they could go. The plain fp16 products start at block 31, because the bars failed at block 30. Blocks 27 to 30 take a more careful version, with shorter fp16 sums, away from the start and the end of a prompt.

### The North-Mini-Code climb

North-Mini-Code-1.0 is a mixture-of-experts model: each token runs 8 of its 128 experts, and 36 of its 49 layers attend over a 4,096-token window. The numbers for the climb that produced engine-v0.3.0:

| | |
|---|---:|
| Judged submissions | 127 |
| Confirmed improvements | 22 |
| Decode after a 4,096-token prompt, at the start and at the end | 49.28 and 79.77 tok/s |
| Decode after a 32,768-token prompt, at the start and at the end | 35.83 and 66.06 tok/s |
| The climb's decode metric, both prompts | 42.03 to 72.62 tok/s, +74.25% |

Decode is 256 greedy tokens after a cold code prompt, on one P100. The gains came from attention for one token over the q8_0 KV cache, from merging the Q, K and V projections into one GEMV with the router's in the same launch, from leaner IQ2_S and IQ3_S GEMVs for the experts, and from fusing the mixture-of-experts tail and the RoPE step. This climb's guards were its own: mean KL divergence to the starting point's output at most 0.003 nat, the same top token at 98% or more of positions, and no greedy reply changed.

### The Inkling-2-Mini campaign

A goal campaign works toward a set of goals instead of one number. This one had seven, all met by its champion 7 on one P100: read LookAtMyQuant's Inkling-2-Mini pack losslessly; load it with a 32K context on the card; match the pack's own float32 reference in prefill and in greedy decode; and three speeds.

| | |
|---|---:|
| Mean KL divergence to the float32 reference, LookAtMyQuant's four prompts | 1.09e-4 |
| Same top token as the reference | 99.67% of positions |
| Greedy chat replies matching the reference's | 4 of 4 |
| Decode after a 512- / 32,000-token prompt | 28.52 / 25.45 tok/s |
| Prefill, a cold 4,096-token prompt | 239.89 tok/s |
| Peak card memory at a 32,768-token context | 14,151 MiB |

These are the research build's numbers. Its recipe is a draft, updated to engine-v0.4.2 after its decode and prefill climbs ([Launch targets](../reference/launch-targets.md#draft-in-v042-inkling-2-mini)).

### The North-Mini-Code prefill climb

The fourth climb went back to North-Mini-Code-1.0, this time for its prompts. It started from engine-v0.3.0 with the fix for a load with no GPU, and timed the first token of a cold code prompt of 4,096 and of 32,768 tokens. The numbers for the climb that produced engine-v0.4.1:

| | |
|---|---:|
| Submissions | 62 |
| Confirmed improvements | 6 |
| Prefill of a 4,096-token prompt, at the start and in the last confirmation | 446.5 and 642.1 tok/s |
| Prefill of a 32,768-token prompt, at the start and in the last confirmation | 334.8 and 434.2 tok/s |
| The climb's prefill metric, both prompts | 386.67 to 527.96 tok/s, +36.6% |
| The climb's decode metric, at the start and at the end | 72.84 and 72.70 tok/s |

The gains came from a smaller MMQ tile for the experts' IQ2_S and IQ3_S weights, from launching the experts' MMQ only for the tiles that hold tokens, from MMQ dot kernels with no branch on the column, built from 16-bit multiply-adds because the P100 has no DP4A instruction, and from letting the flash-attention tile at head size 128 use more registers. Each keeps the order of the arithmetic. This climb's guards were its own: decode no more than 1% below the starting point and sampled decode no more than 3%, mean KL divergence to the starting point's output at most 0.005 nat, the same top token at 97.5% or more of positions, and the card's free memory. Its sixth gain, a skip of fully masked key chunks in the flash-attention tile, is not in the last champion, so engine-v0.4.1 does not have it.

### The Inkling-2-Mini and Bonsai climbs

Four campaigns produced engine-v0.4.2 on top of engine-v0.4.1 ([`engine/PROVENANCE.md`](https://github.com/iammrduncan/tensorless/blob/main/engine/PROVENANCE.md)):

- **Inkling-2-Mini decode** (102 submissions, 18 confirmed improvements): decode from 26.95 to 47.33 tok/s (+76.7%: 49.98 after 512 tokens, 44.80 after 32,000), prefill held at 239.6 tok/s, 100% greedy match.
- **Inkling-2-Mini prefill** (281 submissions, 36 confirmed improvements): cold 4,096-token prefill from 239.6 to 597.98 tok/s (2.49×, TTFT 17.09 s to 6.85 s), decode rose to 47.87 tok/s (50.66 after 512 tokens, 45.28 after 32,000), 100% greedy match, 530 MiB free at 32K.
- **Ternary-Bonsai-2.5-27B `Q2_0` goal + decode** (all 7 goals met, then 32 submissions, 6 confirmed improvements): MTP decode from stock 24.42 to 59.83 tok/s (2.45× stock; plain decode 35.54 tok/s), draft acceptance 68.1%, 100% greedy match.
- **Ternary-Bonsai-2.5-27B `Q2_0` prefill** (39 submissions, 2 confirmed improvements): cold 4,096-token prefill from 143.4 to 256.71 tok/s (1.79×, TTFT 28.56 s to 15.96 s), MTP decode 60.27 tok/s, plain decode 35.16 tok/s, free memory at 64K improved from 2,174 to 2,454 MiB.

All of these numbers are the research builds' judge results. The published `0.4.2-sm60` image has not yet been gated on a P100, so the three released launch targets stay on `engine-v0.4.1` and only the Inkling-2-Mini draft moves to `engine-v0.4.2`.

### What the guards held

Speed alone is easy to fake: skip work, lose precision, return the wrong token faster. So every step of both Qwen3.8-27B climbs was held to these bars, against that climb's starting point:

- **Qwen3.8-27B-PN3's outputs:** KL divergence within 2.593e-3 over 128 forced prose tokens, the same top token at 95% or more of positions, and decode-path perplexity within 0.25%.
- **Qwen3.8-27B-UD-IQ3_XXS-Q3Floor's text:** bit-identical greedy output, every step. This model shares most of the engine's code paths, so a change that broke it was caught even when it was aimed at PN.
- **The PN format itself:** the golden test blocks, and one real tensor of each PN class, decoded bit-exactly on CPU and GPU.

The [receipts](../reference/receipts.md) have the full measurements.

### What a climb does not guarantee

A hill climb finds changes that help the case it measures. The decode climb measured decode at short context, and the prefill climb measured a prompt of about 4,100 tokens. Neither re-measured Qwen3.8-27B-PN3 at 32K and 65K contexts, where attention costs more of each token, so those numbers are still open ([Known limits](../project/known-limits.md)). Each climb also held the numerics against its own starting point, so the model's quality checks are the release gate's to repeat, and that is still outstanding too. And a judge only sees the requests it sends: the prefill climb's judge never sent a follow-up request on a cached prompt, and its champion aborted on one. A run of the engine before the release found it, and engine-v0.2.0 has the fix ([Receipts](../reference/receipts.md#a-fault-found-before-engine-v020s-release)). The North-Mini-Code climb's champion could not load without a GPU, which its judge never tried; engine-v0.3.0 has that fix too. The Inkling-2-Mini campaign changed how the host waits for the GPU for every model, which no judge of the other models measured; engine-v0.4.0's gate found it cost Qwen3.8-27B-PN3 about 1%, and the released recipes keep engine-v0.3.0's setting. The North-Mini-Code prefill climb's judge ran engine-v0.3.0's tree, not engine-v0.4.0's, onto which its champion was applied. engine-v0.4.1's gate measured the result next to engine-v0.4.0's image: the same greedy text, and prefill about 40% faster at 4,000 tokens and 22% faster at 32,000. See [How a release is made](releases-and-receipts.md).

## Earlier work

The PN kernels came from the Thermite climbs. Before that, earlier P100 kernel campaigns, run with [pi-autoresearch](https://github.com/davebcn87/pi-autoresearch), built kernels for the standard llama.cpp types, and Qwen3.8-27B-UD-IQ3_XXS-Q3Floor was the model they were first tuned on. That is why the Q3Floor model is also a launch target, and why it served as the comparison for every PN measurement.

## How the source gets here

The engine was developed in a separate research repository. At each release, its `engine/` folder is exported into tensorless at the exact commit that was measured. The export:

- leaves out research-only files (the harness's state and notes);
- rewrites a handful of comment lines that pointed into the research repository, one line for one line, so line numbers and compiled code do not change;
- refuses to finish if it finds a private name or path anywhere it should not be;
- writes `engine/PROVENANCE.md`: the upstream base, the research commit, a digest of the whole tree, and what was changed.

So the source in `engine/` is the code that was measured, and `PROVENANCE.md` says how to check that.
