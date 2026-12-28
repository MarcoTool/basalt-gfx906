# Basalt-gfx906

**A HIP / ROCm port of [Basalt](https://github.com/jesdga95/basalt) that runs DeepSeek-V4.1-Flash on two AMD Instinct MI50 (gfx906).**

[Results](#results) · [How it works](#how-it-works-on-gfx906) · [Build guide](docs/gfx906/building.md) · [Known limitations](#known-limitations)

## Results

DeepSeek-V4.1-Flash UD-IQ1_S on 2× MI50 32 GB, 1M-token context.

| | |
|---|---|
| **Decode, speculative (`--spec 3`)** | **43–46 tok/s** |
| **Decode, plain (`--spec 0`)** | **31.5 tok/s** |
| **Prefill, peak** | **1,177 tok/s** (128K prompt) |
| **Prefill, full 1M prompt** | **897 tok/s** |
| **Accuracy (KL vs reference, fp8 KV)** | **≈ 0.010** |

### Reference hardware

The other rows are runs that upstream Basalt users submitted with `basalt-bench --community`
([docs/community/runs](docs/community/runs/deepseek-v4.1-flash)), on NVIDIA Blackwell cards with speculative decoding on.
The MI50 row comes from this fork's own runs, not from that benchmark. Its decode figure is the closest match, a code
answer with `--spec 3`, which lines up with the community "structured" column. Quantizations differ by row, so read this
as a rough guide, not a ranking.

| GPU | CPU | CPU expert path | RAM bandwidth | Quant | Prefill 16K | Prefill 64K | Decode, structured |
|---|---|---|---|---|---|---|---|
| **2× MI50 32 GB (this fork)** | **Threadripper 1920X, 12 cores (Zen 1)** | **AVX2** | **56 GB/s** | **UD-IQ1_S** | **939** | **1,160** | **43–46** |
| RTX 5060 Ti 16 GB | EPYC 7K62, 48 cores (Zen 2) | AVX2 | 115 GB/s | IQ1_M | 558 | 673 | 29.8 |
| RTX 5070 Ti 16 GB | Xeon Gold 6252, 48 cores (Cascade Lake) | AVX2 ¹ | 164 GB/s | IQ1_M | 957 | 1,187 | 51.8 |
| 2× RTX 5060 Ti 16 GB | Ryzen 9 9950X, 16 cores (Zen 5) | AVX-512 | 62 GB/s | IQ2_S | 693 | 1,359 | 77.3 |
| RTX PRO 4500 Blackwell 32 GB | Threadripper PRO 5975WX, 31 cores (Zen 3) | AVX2 | 112 GB/s | IQ2_XXS | 1,322 | 1,640 | 68.7 |
| RTX 5090 Laptop 24 GB | Core Ultra 9 275HX, 24 cores (Arrow Lake) | AVX-VNNI ² | 59 GB/s | IQ2_XXS | 956 | 1,097 | 18.8 |
| RTX 5090 32 GB | Ryzen 9 7950X3D, 16 cores (Zen 4) | AVX-512 | 54 GB/s | IQ2_XXS | 2,545 | 3,183 | 98.7 |

¹ Basalt's AVX-512 expert kernels need AVX-512 VBMI and VNNI. Cascade Lake has AVX-512 without VBMI, so it runs the AVX2
path. ² Inferred from the CPU's instruction set (AVX2 with AVX-VNNI, no AVX-512; Basalt's IQ kernels select their AVX-VNNI variant on such CPUs); the run file does not record
which path was used. The "CPU expert path" column for the other rows is inferred the same way.

### Details

Measured on the [test hardware](#test-hardware) with the reference settings. Some rows were measured on the earlier
DeepSeek-V4.1-Flash-1017 UD-IQ1_S file, which has the same architecture; the table says which.

#### Decode (tok/s)

| Workload | Model file | Decode |
|---|---|---|
| `--spec 0`, p50 over 128 generated tokens | 1017 | 31.5 |
| `--spec 3`, coding question, 300 generated tokens | 1214 | 43.4–44.6 |
| `--spec 3`, 4K code context, 1,000+ generated tokens | 1017 | 45.5–46.4 |
| `--spec 3`, 110,253-token code context | 1017 | 33.9 |

#### Prefill vs prompt length (tok/s)

CLI, fp8 KV, 16,384-token chunks, 1017 file:

| Prompt | 4K | 16K | 32K | 64K | 128K | 256K | 512K | 1M |
|---|---|---|---|---|---|---|---|---|
| Prefill | 523 | 939 | 1,081 | 1,160 | 1,177 | 1,147 | 1,056 | 897 |

#### Concurrency (`--max-running N`)

Server, `--spec 3`, 1017 file, measured on an earlier build of this fork (not re-measured on the current one). Output:
N short prompts sent together, 400 generated tokens each, temperature 0, thinking off, second (warm) round. Prompt reads: one
different prompt of about 16K tokens per request, all sent at once.

| N | Decode per request (tok/s) | Decode, all requests (tok/s) | Time to first token, 16K prompts (s) |
|---|---|---|---|
| 1 | 40–42 | 40–42 | — |
| 2 | 22.1 ¹ | 49–58 | 17.3 / 39.5 |
| 3 | 14.6 / 16.3 / 25.8 | 54 | 18.4 / 47.3 / 65.4 |
| 4 | 12.7–19.0 | 64 (peak) | 18.4 / 47.1 / 67.4 / 93.9 |

¹ The request whose output overlapped the other's for its whole length.

- Total output gains little past two requests. Probable cause, not profiled: requests in different conversations
  route to different experts, so batching rows does not cut the CPU expert work.
- Prompts are read one at a time, so time to first token grows with the queue. While a prompt is being read, the other
  requests decode at about 9 tok/s (N = 4).
- Load-time VRAM and RAM were the same with 4 slots as with 1 (`cuda0` 15.2 GiB, `cuda1` 15.9 GiB, RAM 84.7 GiB).

#### Images

A 1078×904 screenshot (596 image tokens): time to first token about 5.7 s for a new image, 0.33 s for the same image
again. Prefill and decode speed after the image are the same as without one.

#### Accuracy

Teacher-forced KL divergence over the last 256 positions of an 845-token prompt: about 0.010 with fp8 KV
(same top-1 token 94–95%), 0.0055–0.0073 with fp16 KV. TODO: confirm how the reference logits were produced
(believed to be a llama.cpp GPU run).

### Test hardware

| Part | Model | What matters for these numbers |
|---|---|---|
| GPU | 2× AMD Radeon Instinct MI50 32 GB (gfx906, Vega 20) | HBM2, 1,024 GB/s rated per card (about 780–835 GB/s measured streaming read). No matrix cores: int8 `v_dot4` and fp16 `v_dot2` do the math. |
| GPU link | PCIe 3.0 x16 per card | The two cards sit on different PCIe root complexes, no peer-to-peer; the split-mode handoff goes through host memory. |
| CPU | AMD Ryzen Threadripper 1920X (Zen 1), 12 cores / 24 threads | AVX2 only (no AVX-512, no VNNI). Runs the experts that do not fit in VRAM; the CPU expert path is compute-bound on IQ1_S decode. |
| RAM | 128 GB DDR4-2666, quad channel (8× 16 GB) | About 56 GB/s measured streaming read. Holds about 82 GiB of experts and engram after load. |
| Storage | NVMe SSD (PCIe 3.0) | Holds the 242 GB `.basalt` file; affects load time only. |
| Software | Ubuntu 22.04, in-kernel `amdgpu`; build and run inside a ROCm 7.14 gfx906 container (HIP 7.14, g++ 13, CMake 3.28) | No ROCm install on the host. |

## Overview

Upstream Basalt is a CUDA inference engine written for NVIDIA Blackwell. It keeps the dense part of a
mixture-of-experts model on the GPU and the experts that do not fit in VRAM in system RAM. That split is also what an
MI50 owner needs for DeepSeek-V4.1-Flash: two 32 GB cards cannot hold the experts, but they can hold the dense layers,
the KV cache and a good share of the experts, with the rest computed on the CPU.

This fork is upstream Basalt `cc48d62` plus one commit that ports the DeepSeek-V4.1 path to HIP for gfx906 (wave64,
no matrix cores, no virtual memory management). The reference setup is DeepSeek-V4.1-Flash-1214 UD-IQ1_S on 2× MI50
with split mode, fp8 KV, a 1M-token context, DSpark speculative decoding and image input.

The scope is deliberately narrow: **DeepSeek-V4.1-Flash only.** The other models upstream supports are not built
(`BASALT_MODELS` must be `deepseek41`), and nothing here targets other AMD architectures. The upstream README is kept
at [docs/upstream/README.md](docs/upstream/README.md); the rest of `docs/` is still upstream's CUDA documentation
unless it lives under `docs/gfx906/`.

## Status

| Configuration | Notes |
|---|---|
| DeepSeek-V4.1-Flash-1214 UD-IQ1_S, 2× MI50, `--gpu-mode split`, `--kv fp8`, `--spec 3`, `--vision dynamic`, `--max-running 1`, 1M context | Reference setup; the settings used in this README |
| Same, `--max-running 2`–`4` | Measured on the 1017 file with an earlier build; see [Concurrency](#concurrency---max-running-n) |
| One MI50, MI60, other quants, other host RAM sizes | Not tested |
| Any other model | Not built |

## How it works on gfx906

The port keeps upstream's engine (scheduler, expert tiering, server, tokenizer, `.basalt` file format) and replaces
what depends on Blackwell:

- **Hipified sources with a compatibility layer.** `include/hip_compat.h` covers the CUDA intrinsics hipify leaves
  behind (dp4a, byte-lane SIMD, PDL calls); `include/warp32.h` emulates a 32-lane warp as two halves of a wave64.
- **Blackwell-only paths replaced or gated off.** Thread-block clusters / DSMEM, TMA, cp.async, FP8/FP4 tensor ops and
  NVML are not available; their callers fall back to portable paths (single-block sampler, NVML-free memory queries,
  PDL as a no-op). The int8-MMA probe reports unavailable and the dp4a (`v_dot4`) kernels run instead.
- **No VMM.** MI50 reports no virtual memory management support, so the elastic KV pool and the expert cache are
  allocated once up front instead of growing and shrinking. `--vram-reserve-mib` matters more here than upstream.
- **New kernels for gfx906:**
  - `g906_mv`: decode matvec for Q5_K, Q6_K and Q8_0 dense weights (row kernel adapted from G0ldd1's gfx906 work, see
    [Credits](#credits-and-license)).
  - `mmq_g906`: prompt-path MoE and dense products with `v_dot4` instead of llama.cpp's mma-only MMQ (layout and
    decoders adapted from ruby-gfx906).
  - `prefill_attn_g906`: prompt attention (MQA) using `dot2`.
  - Cluster-free index keys, SWAR / "g9" routed-expert kernels for the IQ1_S / IQ2_XXS experts, and a gfx906 path for
    the vision encoder.
- **Split mode across two cards.** Layers 0–19 (about 8.5 GiB of dense weights) plus the DSpark drafter, KV cache and
  vision encoder sit on the first card; layers 20–39 (about 4.5 GiB) and the output head on the second. The remaining
  VRAM is filled with experts; experts that do not fit run on the CPU with Basalt's IQ1_S AVX2 kernel.

`tests_hip/` holds parity tests and microbenchmarks for the new kernels. Details and commands are in the
[build guide](docs/gfx906/building.md#verification).

## Requirements

These come from the test hardware, not tested minimums.

| Item | Needed |
|---|---|
| GPU | 2× MI50 32 GB (or another gfx906 card; only MI50 tested). The device check rejects non-gfx906 GPUs. |
| System RAM | Basalt itself holds 82–86 GiB after load with the reference settings. 128 GB works; 96 GB is untested and likely too tight. |
| Disk | About 242 GB for the downloaded GGUFs, about 242.6 GB for the converted `.basalt` file, and up to 80 GiB for the image and conversation caches if enabled (40 GiB each in the reference setup) |
| CPU | x86-64 with AVX2 (the CPU expert kernel uses it) |
| Software | Docker with `/dev/kfd` and `/dev/dri` access, a ROCm 7.x gfx906 build environment, Python 3.12+ for the server and the converter |

## Quick start

The full version with every flag explained is in [docs/gfx906/building.md](docs/gfx906/building.md). No prebuilt
images or binaries are published.

```bash
# 1. Source
git clone https://github.com/MarcoTool/basalt-gfx906.git /path/to/basalt-gfx906
cd /path/to/basalt-gfx906

# 2. Python 3.12+ venv for the server and the converter (Ubuntu 22.04's python3 is too old;
#    the venv and its base interpreter must also be mounted into the serve container, see the build guide)
/path/to/python3.13/bin/python3 -m venv /path/to/venv
/path/to/venv/bin/pip install Jinja2==3.1.6 MarkupSafe==3.0.4 numpy==2.5.5 pillow==13.0.0 \
  PyYAML==6.0.4 regex==2026.12.8 tqdm==4.70.1

# 3. Model files (about 242 GB) from unsloth/DeepSeek-V4.1-Flash-1214-GGUF
#    UD-IQ1_S/*-0000{1..5}-of-00005.gguf, dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf, mmproj-F16.gguf
#    into /path/to/models (see the build guide for the file list and sizes)

# 4. Convert to a .basalt file (on the host)
/path/to/venv/bin/python tools/convert/convert.py \
  --gguf   /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf \
  --dspark /path/to/models/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --mmproj /path/to/models/mmproj-F16.gguf \
  --out    /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.basalt

# 5. Build container and binary
docker build -t basalt-gfx906-build docker/gfx906
#    then run the cmake configure + build from the build guide inside it -> bin/basalt

# 6. Serve: the binary runs inside the build container (it needs the image's ROCm 7.14 / Ubuntu 24.04 runtime).
#    Use the complete `docker run` from section 7 of the build guide (devices, mounts, environment variables).
#    The engine part of it is:
#      bin/basalt serve /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.basalt \
#        --python /path/to/venv/bin/python --host 127.0.0.1 --port 8080 \
#        --gpu 0,1 --gpu-mode split --kv fp8 --max-context 1048576 \
#        --ram-reserve-mib 20480 --vram-reserve-mib 2048 --spec 3 --max-running 1 --vision dynamic
```

The server speaks the OpenAI and Anthropic APIs as upstream does.

## Known limitations

1. **No VMM on gfx906.** The KV pool and expert cache are one fixed allocation each. VRAM lent to the expert cache is not
   given back, so leave headroom with `--vram-reserve-mib` (2048 in the reference setup).
2. **Decode is bound by the CPU experts.** Experts that do not fit in VRAM run on the CPU, and the GPU waits for them.
3. **Concurrency does not scale well.** Total output was 49–58 tok/s with two requests, 54 with three and 64 at peak
   with four, and prompts are read one at a time. See [Concurrency](#concurrency---max-running-n). The reference setup uses `--max-running 1`.
4. **Set `BASALT_PARK_FLOOR_MIB`.** Without it, the serving RAM guard and the conversation cache take
   `--ram-reserve-mib` as their floor. That value is sized for loading and is never met again once the model is loaded
   on a 128 GB host, so the guard stays tripped: disk cache writes are refused and every request waits 30 s first. This
   fork adds the variable to set the serving floor separately (2048 MiB in the reference setup).
5. **Output is not bit-stable across settings.** Greedy output with `--spec 3` and `--spec 0` differs token by token for
   the same prompt, and so can greedy output with a 33K vs a 1M `--max-context`.
6. **Unported code.** 23 call sites still hit `BASALT_GFX906_STUB` and throw "not ported to gfx906 yet". The reference
   setup does not reach them. Several upstream targets and tools are not built at all (see the build guide).
7. **warp32 emulation.** Kernels with `blockDim.x = 32` waste half a wave64.
8. **Cache invalidation.** The image embedding cache is keyed on image content only. Clear both the vision and the
   conversation cache directories when you switch model files.

## Repository layout

What this fork adds or changes on top of upstream `cc48d62`:

```
README.md                         this file (upstream's is in docs/upstream/README.md)
THIRD_PARTY_NOTICES.md            third-party code in the gfx906 port and its licences
CMakeLists.txt                    reduced to the targets the deepseek41 build needs, HIP language, gfx906 default
cmake/target_arch.cmake           HIP architecture handling
include/hip_compat.h              CUDA intrinsics and PDL shims for HIP
include/warp32.h                  32-lane warp emulation on wave64
include/basalt/kernels/g906_mv.hpp
src/kernels/cuda/g906_mv.cu(h)    gfx906 decode matvec (Q5_K / Q6_K / Q8_0)
src/prefill/mmq/mmq_g906.cu       gfx906 prompt-path MMQ
src/models/deepseek41/kernels/prefill_attn_g906.cu   gfx906 prompt attention
tools/convert/model_sections.py   accepts the unsloth.reflink_pad metadata key of the 1214 GGUFs
tests_hip/                        parity tests and microbenchmarks for the new kernels
docker/gfx906/Dockerfile          build container (reconstructed, see the build guide)
docs/gfx906/building.md           build, convert, run and verify
clients/dsh/                      reference client configuration for dsh (not maintained, see its README)
```

Plus hipified edits across `src/` and `include/` (see `git show 1ead54a5 --stat`).

For long screenshot-heavy conversations from the dsh client, [clients/dsh/](clients/dsh/README.md) has reference
configuration that keeps the prompt prefix stable and raises client timeouts for long prefills.

## Credits and license

- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo, MIT License. This fork is Basalt with a HIP port; the
  root [LICENSE](LICENSE) is upstream's and is kept unchanged. Upstream's third-party notices are in
  [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **[ruby-gfx906](https://github.com/G0ldd1/ruby-gfx906)** by G0ldd1, MIT License: the items layout and the `Mmqk<T>`
  decoders in `mmq_g906.cu`, and the port of the row matvec used in `g906_mv.cuh`.
- **[mi50-playground](https://github.com/G0ldd1/mi50-playground)**, MIT License: the gfx906 llama.cpp row matvec
  (`g906-mmvq.cuh`) that `g906_mv.cuh` derives from.
- **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**, MIT License, © The ggml authors: the GGUF block layouts
  and the code the above derives from.
- **[mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906)**, MIT License: the ROCm 7.14 gfx906 container image the
  build container is based on.
- **[Unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)**: the UD-IQ1_S GGUFs, the DSpark drafter
  and the mmproj file this fork is tested with.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full licence texts and the file mapping. The model weights
are not part of this repository; their licence is set by DeepSeek and the GGUF publisher. TODO: link the model card
licence section.
