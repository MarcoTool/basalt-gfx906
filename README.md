# Basalt-gfx906

**DeepSeek-V4.1-Flash on two AMD Instinct MI50 with a 1M-token context: a HIP / ROCm port of [Basalt](https://github.com/jesdga95/basalt) for gfx906.**

[Results](#results) · [Tested models](#tested-models) · [Quick start](#quick-start) · [Build guide](docs/gfx906/building.md) · [How it works](#how-it-works)

## Overview

![llama.cpp vs Basalt-gfx906, same prompt](docs/gfx906/img/llamacpp-vs-basalt-gfx906.gif)

Same model file, same 2× MI50, same coding prompt, real time. llama.cpp 1.2.0 ([mixa3607 gfx906 build](https://github.com/mixa3607/ML-gfx906),
`--fit on`) vs Basalt-gfx906:

| | llama.cpp | Basalt-gfx906 |
|---|---|---|
| Decode | 2.1 tok/s | **54.6 tok/s** |
| Prefill, ~23K-token prompt | 4.1 tok/s | **1,039–1,063 tok/s** |

In [dsh](clients/dsh/README.md), with its 22.5K-token system prompt, real time:

![Basalt-gfx906 in dsh](docs/gfx906/img/dsh-basalt-gfx906.gif)

Recommended model: **DeepSeek-V4.1-Flash-1214 UD-IQ1_S** from
[unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), with its
[DSpark drafter](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf) and [mmproj](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/mmproj-F16.gguf). DeepSeek-V4.1-Flash UD-IQ1_S on 2× MI50 32 GB, `--gpu-mode split`, fp8 KV, 1M-token context:

| Metric | 2× MI50 32 GB |
|---|---|
| Decode, speculative (`--spec 3`), code | **50–60 tok/s** |
| Decode, speculative (`--spec 3`), English / Chinese text | **42–44 tok/s** |
| Decode, plain (`--spec 0`) | **31.5 tok/s** |
| Prefill, 128K prompt | **1,177 tok/s** |
| Prefill, full 1M prompt | **897 tok/s** |
| Prompt with 60 screenshots (54,863 tokens) | **1,001–1,101 tok/s** |
| KL divergence vs reference, fp8 KV | **≈ 0.010** |

Next to NVIDIA cards running upstream Basalt on the same model:

| GPU | CPU | System RAM | RAM bandwidth | Quant | Prefill 16K | Prefill 64K | Decode |
|---|---|---|---|---|---|---|---|
| **2× AMD MI50 32 GB (this fork)** | **Threadripper 1920X, 12 cores** | **125 GiB** | **56 GB/s** | **UD-IQ1_S** | **939** | **1,160** | **43–46** |
| RTX 5070 Ti 16 GB | Xeon Gold 6252, 48 cores | 187 GiB | 164 GB/s | IQ1_M | 957 | 1,187 | 51.8 |
| RTX PRO 4500 Blackwell 32 GB | Threadripper PRO 5975WX, 31 cores | 499 GiB | 112 GB/s | IQ2_XXS | 1,322 | 1,640 | 68.7 |
| RTX 5090 32 GB | Ryzen 9 7950X3D, 16 cores | 188 GiB | 54 GB/s | IQ2_XXS | 2,545 | 3,183 | 98.7 |
| RTX 5090 32 GB | Core Ultra 9 285K, 24 cores | 247 GiB | 74 GB/s | IQ2_XXS | 3,616 | 5,778 | 185.0 |

NVIDIA rows: upstream Basalt community runs with speculative decoding, "structured" decode column
([all runs](docs/community/runs/deepseek-v4.1-flash)). Experts that do not fit in VRAM run from system RAM, so RAM size
and bandwidth set how large a quant fits and how fast those experts are read.

Decode here is limited by the CPU, which runs the experts that do not fit in VRAM: a 12-core Zen 1 on the AVX2 path. A
faster CPU, or one with AVX-512 VBMI and VNNI for Basalt's AVX-512 expert kernels, decodes faster.

This project provides:

- Upstream Basalt `cc48d62` with the DeepSeek-V4.1 path ported to HIP for gfx906 (wave64, no matrix cores)
- gfx906 kernels for decode, prompt processing, attention, the routed experts and the vision encoder
- A build container, a [build guide](docs/gfx906/building.md) and a reference [dsh](clients/dsh/README.md) client
  configuration

## Results

Prefill by prompt length, CLI, 16,384-token chunks:

| Prompt | 4K | 16K | 32K | 64K | 128K | 256K | 512K | 1M |
|---|---|---|---|---|---|---|---|---|
| Prefill | 523 | 939 | 1,081 | 1,160 | 1,177 | 1,147 | 1,056 | 897 |

- Images: a 1078×904 screenshot (596 image tokens) takes about 5.7 s to first token when new, 0.33 s when cached.
- Accuracy: KL divergence against reference logits about 0.010 with fp8 KV (same top-1 token 94–95%), 0.0055–0.0073
  with fp16 KV.
- Concurrency: with `--max-running N`, total decode is 49–58 tok/s at N = 2, 54 at N = 3 and 64 at N = 4 (peak);
  prompts are read one at a time.

## Test hardware

| Component | Spec |
|---|---|
| GPU | 2× AMD Radeon Instinct MI50 32 GB (gfx906), HBM2, about 780–835 GB/s measured read per card |
| GPU link | PCIe 3.0 x16 per card, different root complexes, no peer-to-peer |
| CPU | AMD Ryzen Threadripper 1920X (Zen 1), 12 cores / 24 threads, AVX2 |
| RAM | 128 GB DDR4-2666, quad channel, about 56 GB/s measured read |
| Storage | NVMe SSD (PCIe 3.0) |
| Software | Ubuntu 22.04, in-kernel `amdgpu`; build and run in a ROCm 7.14 gfx906 container |

## Tested models

| Model | Files | GPUs |
|---|---|---|
| [DeepSeek-V4.1-Flash-1214 UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | [`UD-IQ1_S`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_S) (5 shards), [`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf), [`mmproj-F16.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/mmproj-F16.gguf) | 2× MI50 32 GB |
| [DeepSeek-V4.1-Flash-1017 UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | [`UD-IQ1_S`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ1_S) (5 shards), [`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf), [`mmproj-F16.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/mmproj-F16.gguf) | 2× MI50 32 GB |

## Requirements

| Item | Requirement |
|---|---|
| GPU | 2× MI50 32 GB |
| RAM | 128 GB; Basalt holds 82–86 GiB after load |
| CPU | x86-64 with AVX2 |
| Disk | About 242 GB for the GGUFs and 242.6 GB for the `.basalt` file |
| Software | Docker with `/dev/kfd` and `/dev/dri`, Python 3.12+ |

## Quick start

```bash
git clone https://github.com/MarcoTool/basalt-gfx906.git
cd basalt-gfx906

# Python 3.12+ venv for the server and the converter
/path/to/python3.13/bin/python3 -m venv /path/to/venv
/path/to/venv/bin/pip install Jinja2==3.1.6 MarkupSafe==3.0.4 numpy==2.5.5 pillow==13.0.0 \
  PyYAML==6.0.4 regex==2026.12.8 tqdm==4.70.1

# Convert the downloaded GGUFs to a .basalt file
/path/to/venv/bin/python tools/convert/convert.py \
  --gguf   /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf \
  --dspark /path/to/models/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --mmproj /path/to/models/mmproj-F16.gguf \
  --out    /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.basalt

# Build container, then the cmake build from the build guide inside it -> bin/basalt
docker build -t basalt-gfx906-build docker/gfx906

# Serve inside the build container with the `docker run` from section 7 of the build guide; its engine part:
#   bin/basalt serve /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.basalt \
#     --python /path/to/venv/bin/python --host 127.0.0.1 --port 8080 \
#     --gpu 0,1 --gpu-mode split --kv fp8 --max-context 1048576 \
#     --ram-reserve-mib 20480 --vram-reserve-mib 2048 --spec 3 --max-running 1 --vision dynamic
```

The server provides OpenAI- and Anthropic-compatible endpoints. No prebuilt images are provided; model download and the
full steps are in the [build guide](docs/gfx906/building.md).

## How it works

- **Split mode across two cards.** Layers 0–19, the [DSpark drafter](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/dspark/README.md), the KV cache and the vision encoder sit on the
  first card; layers 20–39 and the output head on the second. The remaining VRAM holds experts; the rest of the experts
  run on the CPU with Basalt's AVX2 kernel.
- **gfx906 kernels.** `g906_mv` (decode matvec, Q5_K / Q6_K / Q8_0), `mmq_g906` (prompt-path MoE and dense with int8
  `v_dot4`), `prefill_attn_g906` (prompt attention with fp16 `dot2`), routed-expert kernels for IQ1_S / IQ2_XXS and a
  gfx906 vision path. All matrix products run on `v_dot4` and `dot2`; no matrix cores are needed.
- **Compatibility layer.** `include/hip_compat.h` covers the CUDA intrinsics hipify leaves behind, and
  `include/warp32.h` runs 32-lane warps as two halves of a wave64.
- **Fixed allocations.** gfx906 has no virtual memory management, so the KV pool and the expert cache are allocated
  once at start.

`tests_hip/` holds parity tests and microbenchmarks for the new kernels.

## Known limitations

- Set `BASALT_PARK_FLOOR_MIB=2048`. Without it, the serving RAM guard uses `--ram-reserve-mib` as its floor and every
  request waits 30 s.
- Clear the vision and conversation cache directories when you switch model files.
- Concurrent requests share the prompt reader; prompts are read one at a time.

## Repository layout

```
docker/gfx906/      build container
docs/gfx906/        build, convert, run and verify
include/            hip_compat.h and warp32.h (CUDA compatibility on HIP)
src/                hipified engine and the gfx906 kernels (g906_mv, mmq_g906, prefill_attn_g906)
tests_hip/          parity tests and microbenchmarks
clients/dsh/        reference dsh client configuration
docs/upstream/      upstream Basalt README; docs/ outside gfx906/ is upstream's CUDA documentation
```

## License and acknowledgements

Released under the MIT License; the root [LICENSE](LICENSE) is upstream Basalt's with a copyright line for the gfx906
port. Third-party code and licence texts are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo, MIT License; upstream's notices are in
  [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **[ruby-gfx906](https://github.com/G0ldd1/ruby-gfx906)** by G0ldd1, MIT License: the items layout and the `Mmqk<T>`
  decoders in `mmq_g906.cu`, and the port of the row matvec used in `g906_mv.cuh`.
- **[mi50-playground](https://github.com/G0ldd1/mi50-playground)**, MIT License: the gfx906 llama.cpp row matvec that
  `g906_mv.cuh` derives from.
- **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**, MIT License, © The ggml authors: the GGUF block layouts
  and the code the above derives from.
- **[mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906)**, MIT License: the ROCm 7.14 gfx906 container image.
- **Unsloth** ([1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), [1017](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)): the UD-IQ1_S GGUFs, the DSpark drafter
  and the mmproj file.

The model weights are not part of this repository; DeepSeek-V4.1-Flash is released by DeepSeek under the MIT License.
