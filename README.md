<p align="center"><img src="docs/assets/banner.png" alt="Bitsy, the tensorless mascot, beside the name tensorless, the line &quot;A $100 GPU card. We made it fly.&quot; and the command tensorless run iamMrDuncan/Qwen3.8-27B-PN3-GGUF, with the model drawn as a glowing tower of layers" width="100%"></p>

# tensorless

<p align="center"><a href="https://huggingface.co/collections/iamMrDuncan/tensorless"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md-dark.svg" alt="Models on Hugging Face" height="28"></a></p>

**The models are on [Hugging Face](https://huggingface.co/collections/iamMrDuncan/tensorless)**: every launch target, in one collection.

**Join us on [Discord](https://discord.gg/3Qs2uejUf9)**: questions, results from your own P100, and ideas.

**[Credits](CREDITS.md)**: the projects, papers, models, datasets and people tensorless is built on.

Custom engine + quant inference for P100s. A ~$100 GPU card, and we will make it fly.

tensorless runs a model that was tuned for your GPU, on the engine it was tuned with, in one command:

```sh
tensorless run iamMrDuncan/Qwen3.8-27B-PN3-GGUF
```

The first target is the NVIDIA Tesla P100 (16 GB, sm_60), running Qwen3.8-27B-PN3: a 3-bit quantization of Qwen3.8-27B made for this card, served by a llama.cpp-based engine with kernels written for Pascal.

**Status: v0.4.2 released.** The launcher, the engine image `0.4.2-sm60` and the models of all three launch targets are published. The three released launch targets stay pinned on `engine-v0.4.1` (`0.4.1-sm60`, measured on a real P100) until `0.4.2-sm60` is gated on a P100; the Inkling-2-Mini draft moves to `engine-v0.4.2`. How the pieces fit together, and how engine releases are made, is in [docs/design.md](docs/design.md).

**New in v0.4.2: Inkling-2-Mini decode and prefill, and Ternary-Bonsai-2.5-27B `Q2_0` on one P100.** Four campaigns stacked onto `engine-v0.4.1` ([`engine/PROVENANCE.md`](engine/PROVENANCE.md)):
- **Inkling-2-Mini:** a decode hill climb (18 confirmed improvements) took decode from 27.0 to 47.3 tok/s, and a prefill hill climb (36 confirmed improvements) took cold 4,096-token prefill from 240 to 598 tok/s (TTFT 17.1 s to 6.85 s) while decode rose to 47.9 tok/s (50.7 after 512 tokens, 45.3 after 32K) with 100% greedy match in the research builds. Its recipe stays a draft on `0.4.2-sm60` until the published image is measured on a P100 ([receipt draft](docs/receipts/engine-v0.4.2/Inkling-2-Mini-LookAtMyQuant-12.8GB-p100.md)).
- **Ternary-Bonsai-2.5-27B (`Q2_0`):** exact-integer HFMA2 `Q2_0` `sm_60` GEMV, load-time fused Qwen3.5 decode projections, and `Q2_0` half2 prefill (research builds: MTP decode from 24.4 to 60.3 tok/s, cold 4,096-token prefill from 143 to 257 tok/s; no launcher recipe yet).
- **Shared engine changes:** bitwise-equivalent 256-thread RMS norm for small decode batches, 256-byte per-thread CUDA stack reserve, and default `GGML_CUDA_SYNC_SCHED` changed from `blocking` to `spin`. The three released recipes stay on `engine-v0.4.1` (`0.4.1-sm60`, with `GGML_CUDA_SYNC_SCHED=auto`) until `engine-v0.4.2` is gated on a P100 ([receipts](docs/receipts/engine-v0.4.1/)).

v0.4.1 made North-Mini-Code-1.0's prompts faster: from 446 to 642 tok/s on a cold 4,096-token prompt, and from 434 to 600 tok/s on the published image ([receipts](docs/receipts/engine-v0.4.1/)). v0.4.0 added models that are more than one file: a recipe can name a pack, several files of a Hugging Face repository that the engine reads in place after a short prepare step ([recipe file](recipes/README.md#a-pack-instead-of-one-file)). v0.3.0 added North-Mini-Code-1.0, whose decode hill climb took it from 49 to 80 tok/s after a 4,096-token prompt ([receipt](docs/receipts/engine-v0.3.0/North-Mini-Code-1.0-GGUF-p100.md)). v0.2.0 made Qwen3.8-27B-PN3's prompts faster: from 121 to 200 tok/s on a 4,100-token prompt ([receipt](docs/receipts/engine-v0.2.0/Qwen3.8-27B-PN3-GGUF-p100.md)).

## Launch targets

Copy a command and run it. Each one is a recipe: the engine image, model file and settings that were measured on that card.

| Command | Card | Decode | Prefill | Decode at 32K |
|---|---|---:|---:|---:|
| `tensorless run iamMrDuncan/Qwen3.8-27B-PN3-GGUF` | 1× Tesla P100 16 GB | 30.4 | 200 | – |
| `tensorless run iamMrDuncan/Qwen3.8-27B-UD-IQ3_XXS-Q3Floor-GGUF` | 1× Tesla P100 16 GB | 26.5 | – | 24.5 |
| `tensorless run unsloth/North-Mini-Code-1.0-GGUF` | 1× Tesla P100 16 GB | 79.8 | 642 | 66.1 |
| `tensorless run shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB --allow-draft` (draft) | 1× Tesla P100 16 GB | 50.7 | 598 | 45.3 |

Card is how many cards and which: every launch target today runs on one. Tokens a second, greedy, from each recipe's `[receipt]`. Decode is measured after a short prompt (North-Mini-Code-1.0: 4,096 tokens), prefill on a cold prompt of about 4,000 tokens, and decode at 32K after a 32K prompt. – means not measured yet. A draft has not yet passed the release gate on its published image. The measurements in full, and the published image's own, are in [docs/receipts/](docs/receipts/) and on [Launch targets](https://tensorless.dev/docs/reference/launch-targets/). `tensorless models` lists the recipes your launcher knows.

## Quick start (Linux, Tesla P100)

You need:
- an NVIDIA driver from R525 to R580 (R580 is the last branch that supports Pascal);
- podman or docker;
- the NVIDIA container toolkit;
- about 13 GB of free disk space for the model, plus a few GB for the image.

```sh
# NVIDIA container support (once): podman uses CDI
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml

# the launcher: a single static binary
V=0.4.2
curl -fLO https://github.com/iammrduncan/tensorless/releases/download/v$V/tensorless-$V-linux-x86_64.tar.gz
curl -fLO https://github.com/iammrduncan/tensorless/releases/download/v$V/tensorless-$V-linux-x86_64.tar.gz.sha256
sha256sum -c tensorless-$V-linux-x86_64.tar.gz.sha256 && tar -xzf tensorless-$V-linux-x86_64.tar.gz
cd tensorless-$V-linux-x86_64

./tensorless doctor                                                # checks GPU, driver, runtime, GPU passthrough, disk
./tensorless run iamMrDuncan/Qwen3.8-27B-PN3-GGUF                  # pulls, verifies, serves on 127.0.0.1:8080
```

Then, from another terminal:

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"iamMrDuncan/Qwen3.8-27B-PN3-GGUF","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64}'
./tensorless bench iamMrDuncan/Qwen3.8-27B-PN3-GGUF                # decode tok/s, compared with the recipe's receipt
```

Stop the GPU's other users first: the model and its 65,536-token context take nearly all of the card's 16 GB. Every command is described in [docs/launcher.md](docs/launcher.md).

## How it fits together

- **Engine** (`engine/`): the inference engine source, a llama.cpp fork, published at each release.
- **Images**: one container image per engine release and GPU architecture, pinned by digest.
- **Recipes** (`recipes/<org>/<repo>/<card>.toml`): one model, named by its Hugging Face repository, on one card. A recipe names the exact image, model file, settings and measured numbers.
- **Launcher** (`tensorless`): detects your GPU, picks the recipe, pulls and verifies the image and the model, and starts an OpenAI-compatible server.

## License

Apache-2.0. The engine is derived from MIT-licensed projects (llama.cpp, llama-cpp-turboquant, llamAmpere); see [NOTICE](NOTICE) and [LICENSES/](LICENSES/). Model weights keep their own licenses.
