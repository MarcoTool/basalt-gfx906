# Building and running Basalt-gfx906

This is the procedure for the reference setup described in the [README](../../README.md): two MI50 cards,
DeepSeek-V4.1-Flash-1214 UD-IQ1_S, served from a Docker container. Paths are placeholders:

| Placeholder | Meaning |
|---|---|
| `/path/to/basalt-gfx906` | this repository |
| `/path/to/models` | the GGUF downloads and the converted `.basalt` file |
| `/path/to/cache` | conversation cache and image embedding cache |
| `/path/to/venv` | Python virtual environment used by the server and the converter |
| `/path/to/python3.13` | the Python 3.12+ installation the venv was created from (see section 4) |

Steps not yet run exactly as written are marked **untested**.

## 1. Host

Tested host: Ubuntu 22.04.5, kernel 6.8, the in-kernel `amdgpu` driver, Docker 29.2.1. ROCm is not installed on the
host; the whole toolchain lives in the container. The container needs `/dev/kfd` and `/dev/dri`, membership in the
`video` and `render` groups, and `--ipc=host`.

## 2. Build container

The reference binary was built in an image that is
[mixa3607/llama.cpp-gfx906](https://github.com/mixa3607/ML-gfx906)`:b10920-rocm-7.14-mxxm` plus CMake, Ninja and
libcurl headers. [`docker/gfx906/Dockerfile`](../../docker/gfx906/Dockerfile) reproduces that layer. It was
reconstructed from `docker history` and has not itself been used for a build (**untested**). TODO: check that the base
tag can still be pulled from Docker Hub.

```bash
docker build -t basalt-gfx906-build /path/to/basalt-gfx906/docker/gfx906
```

Toolchain inside the image:

| Component | Version |
|---|---|
| ROCm | `amdrocm-core7.14-gfx906` 7.14.0-gfx906+20260802001858 |
| HIP | 7.14.60850 |
| HIP compiler | AMD clang 23.0.0git (`/opt/rocm/llvm/bin/clang++`) |
| Host compiler | g++ 13.3.0 |
| CMake | 3.28.3 |
| OS | Ubuntu 24.04 |

A possible alternative base is `mixa3607/rocm-gfx906:7.14-complete` with `build-essential cmake ninja-build` added
(that is what ruby-gfx906's Dockerfile uses). It is the same ROCm 7.14 for gfx906, but Basalt has not been built in it
(**untested**).

Create the host directories first. If a path given to `docker run -v` does not exist, Docker creates it owned by
root, and the later host-side steps (venv, downloads) then fail on permissions:

```bash
mkdir -p /path/to/models /path/to/cache/vision /path/to/cache/conv /path/to/venv
```

A helper to run commands in the container as your own user:

```bash
basalt_run() {
  docker run --rm \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --group-add "$(getent group render | cut -d: -f3)" \
    --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 \
    -v /path/to/basalt-gfx906:/path/to/basalt-gfx906 \
    -v /path/to/models:/path/to/models \
    -v /path/to/cache:/path/to/cache \
    -w /path/to/basalt-gfx906 --entrypoint "" \
    basalt-gfx906-build "$@"
}
```

The helper is for building and the kernel tests. The serve command in section 7 adds the Python mounts from section 4.

If you cap memory for inference containers with a dedicated cgroup slice, add `--cgroup-parent=<slice>` here and in
the serve command.

## 3. Build

```bash
basalt_run bash -c '
  export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
  cmake -S . -B build -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBASALT_MODELS=deepseek41 \
    -DBUILD_TESTING=OFF -DBASALT_NVTX=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx906 \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
    -DCMAKE_PREFIX_PATH=/opt/rocm \
    -DCMAKE_OPTIMIZE_DEPENDENCIES=ON
  cmake --build build -j"$(nproc)" -- -k basalt
'
```

Notes:

- `BASALT_MODELS` must be `deepseek41`; any other value stops the configure step. `CMAKE_HIP_ARCHITECTURES` defaults
  to `gfx906` when not given.
- Host C++ is compiled with g++ and only HIP sources with clang. clang++ with libstdc++ 13 rejects
  `grammar/JsonValue` (an incomplete type inside a `vector`).
- A full build takes a while; do not run it while you benchmark.
- The binary is written to `bin/basalt` in the source tree, not into `build/` (`basalt_ship_to_bin` in
  `cmake/platform.cmake`). Keep it there: `basalt serve` changes into the parent of the binary's directory and starts
  `python -m serve.server` from there (`src/program/cli/serve.cpp`, `install_root()` in `src/platform/file.cpp`).

Upstream targets that are not built in this port: `kernels_tile`, `prefill_fp8`, `fp8_tma`, `window_gemm`,
`prefill_fp4`, `prefill_mxfp8`, `prefill_i8`, `prefill_q8`; inside `kernels`: `bf16_gemv`, `native_bf16`,
`q80_screen`, `dequant_bf16`, `gdn_*`, `moe_ffn`, `gqa_attn`, `nvfp4_planes`, `mhc_plain`, `expert_plan`,
`quantize_act`; and the `basalt-gguf`, dequant, device, bench and probe tools.

## 4. Python environment

`basalt serve` is a thin launcher: it replaces itself with `<python> -m serve.server`, so the HTTP server runs as a
Python process **inside the serve container**, using the interpreter given with `--python`. The server needs Python
3.12 or newer (`serve/server.py` exits otherwise). Ubuntu 22.04's own `python3` is 3.10 and is too old.

The reference setup uses a venv created on the host from a Python 3.13 installation that is not part of the
container image:

```
Jinja2==3.1.6 MarkupSafe==3.0.4 numpy==2.5.5 pillow==13.0.0 PyYAML==6.0.4 regex==2026.12.8 tqdm==4.70.1
```

```bash
/path/to/python3.13/bin/python3 -m venv /path/to/venv
/path/to/venv/bin/pip install Jinja2==3.1.6 MarkupSafe==3.0.4 numpy==2.5.5 pillow==13.0.0 \
  PyYAML==6.0.4 regex==2026.12.8 tqdm==4.70.1
```

A venv's `bin/python` is a symlink to its base interpreter. For it to work inside the container, **both the venv and
the base Python installation must be mounted at the same paths** (mounting a parent directory that holds both is simplest). The
converter (section 6) runs with the same venv on the host.

`pillow` is needed for image input (WebP and other formats). Two alternatives (**untested**):
installing from upstream's `requirements.txt` (slightly different pins, plus `pypdf` and `psutil`), or creating the
venv inside the container with the image's own Python 3.12, so that no host interpreter has to be mounted.

## 5. Model files

From [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF):

| File in the HF repo | Bytes | sha256 |
|---|---|---|
| `UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` | 5,782,365 | `db57d7c49eae10aeb69c8b15ebfe103716b22e8bebe247de19456f3396f8c6e8` |
| `UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf` | 49,120,285,760 | `ca57e3c3ff9bb4181b349c55e8da6ccba8ee25fa8ae5366801a3c35d227a95c5` |
| `UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00005.gguf` | 48,899,707,968 | `dc2afbeda2a6ffc1fa8a214efd8517c7f0a709885e1ae9cd8357dc29183231ce` |
| `UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00004-of-00005.gguf` | 24,358,546,240 | `389ee98fcaa99d103585c9bd869b8fbf9469b968697466a9b74333a79948481c` |
| `UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf` (Engram, IQ4_NL) | 110,595,290,592 | `64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371` |
| `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (DSpark drafter) | 7,976,914,912 | `adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887` |
| `mmproj-F16.gguf` (vision) | 971,004,064 | `d3db8c80ef06a912622e9560d4a72e68f226a4c08e0c4779d475fbb001d7b24e` |

About 242 GB in total. All seven files go into one flat directory (the `UD-IQ1_S/` prefix is dropped; a symlink to
another disk is fine). The block below downloads them with `curl` and resumable retries (**untested** as written):

```bash
mkdir -p /path/to/models && cd /path/to/models
R=https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/main
Q=UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S
for p in $Q-0000{1,2,3,4,5}-of-00005.gguf dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf mmproj-F16.gguf; do
  curl -L -C - --retry 5 --retry-delay 10 -o "$(basename "$p")" "$R/$p"
done

cat > SHA256SUMS <<'EOF'
db57d7c49eae10aeb69c8b15ebfe103716b22e8bebe247de19456f3396f8c6e8  DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf
ca57e3c3ff9bb4181b349c55e8da6ccba8ee25fa8ae5366801a3c35d227a95c5  DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf
dc2afbeda2a6ffc1fa8a214efd8517c7f0a709885e1ae9cd8357dc29183231ce  DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00005.gguf
389ee98fcaa99d103585c9bd869b8fbf9469b968697466a9b74333a79948481c  DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00004-of-00005.gguf
64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371  DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf
adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887  dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
d3db8c80ef06a912622e9560d4a72e68f226a4c08e0c4779d475fbb001d7b24e  mmproj-F16.gguf
EOF
sha256sum -c SHA256SUMS
```

Why UD-IQ1_S: Basalt's DeepSeek expert kernels take IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS for gate/up, plus IQ3_S
and MXFP4 for down. IQ1_M is not supported. In this pack, layers 0–19 are all IQ1_S; layers 20–29 and 35–38 have IQ1_S
gate/up with IQ2_XXS down; layers 30–34 and 39 are all IQ2_XXS. IQ1_S is also the fastest of these on the CPU.

## 6. Convert to `.basalt`

Run on the host with the venv's Python. Give only the first shard; the others are found next to it.

```bash
cd /path/to/basalt-gfx906
/path/to/venv/bin/python tools/convert/convert.py \
  --gguf   /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf \
  --dspark /path/to/models/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --mmproj /path/to/models/mmproj-F16.gguf \
  --out    /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.basalt
```

Expected end of the log: `done: 14 sections, 225.893 GiB`, a 242,550,688,280-byte file with these sections: `tokenizer/*` (5), `dense` 0.557 GiB, `experts`
107.314 GiB, `experts.layout`, `gguf` 6.661 GiB, `engram` 103.000 GiB, `vision/mmproj` 0.904 GiB, `dspark/gguf`
7.429 GiB, `meta` 0.004 GiB. TODO: peak RAM during conversion was not recorded.

The 1214 shards carry an `unsloth.reflink_pad` metadata key that upstream's converter at `cc48d62` rejects;
`tools/convert/model_sections.py` in this fork lets it through.

## 7. Serve

```bash
docker run -d --name basalt-gfx906 --network host \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add "$(getent group render | cut -d: -f3)" \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 --ulimit core=0 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HIP_VISIBLE_DEVICES=0,1 \
  -e BASALT_G9D=3 -e BASALT_G9Q=0 -e BASALT_WIN_SPLIT=4 \
  -e BASALT_PARK_FLOOR_MIB=2048 -e BASALT_MIXED_IMAGES=1 \
  -e BASALT_VISION_STORE=/path/to/cache/vision -e BASALT_VISION_STORE_GB=40 \
  -v /path/to/models:/path/to/models -v /path/to/cache:/path/to/cache \
  -v /path/to/basalt-gfx906:/path/to/basalt-gfx906 \
  -v /path/to/venv:/path/to/venv -v /path/to/python3.13:/path/to/python3.13 \
  -w /path/to/basalt-gfx906 --entrypoint "" basalt-gfx906-build \
  bin/basalt serve /path/to/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S.basalt \
    --python /path/to/venv/bin/python --host 127.0.0.1 --port 8080 \
    --gpu 0,1 --gpu-mode split --kv fp8 --max-context 1048576 \
    --ram-reserve-mib 20480 --vram-reserve-mib 2048 --spec 3 --max-running 1 --vision dynamic \
    --conversation-cache-disk-mib 40960 --conversation-cache-dir /path/to/cache/conv \
    --conversation-cache-disk-queue-mib 1024
```

| Setting | Why |
|---|---|
| `BASALT_G9D=3`, `BASALT_G9Q=0`, `BASALT_WIN_SPLIT=4` | Routed-expert kernel and verify-window modes chosen in tuning. They are also the defaults in the source; the `-e` flags only pin them. |
| `BASALT_PARK_FLOOR_MIB=2048` | Added by this fork. Without it, the serving RAM guard and the conversation cache use `--ram-reserve-mib` (20 GiB here, sized for loading) as their floor; on a 128 GB host that floor is never met after load, so the guard stays tripped, disk cache writes are refused and each request waits 30 s. This variable sets the serving floor on its own. |
| `BASALT_MIXED_IMAGES=1` | Mixed image-and-text prefill (the default). |
| `BASALT_VISION_STORE*` | On-disk image embedding cache, up to 40 GiB. |
| `BASALT_IMGSTORE_DIR` (optional, not set above) | Directory of a content-addressed image store; images named `<sha256>.<ext>` there are keyed by file name instead of being read and hashed. Used by the DSH reference setup in [clients/dsh](../../clients/dsh/README.md). |
| `--gpu-mode split` | Layers 0–19, the drafter, KV and the vision encoder on card 0; layers 20–39 and the head on card 1. |
| `--kv fp8` | A 1M context needs 1.0 GiB of KV, on card 0 only. |
| `--vram-reserve-mib 2048` | Headroom, since the expert cache cannot shrink on gfx906 (no VMM). |
| `--spec 3` | DSpark speculative decoding, 3 draft tokens. |
| `--max-running 1` | One request at a time. `N` lets up to N requests decode together; the slots share a KV pool and each can reach `--max-context`. Load totals (0.1 GiB precision) were the same with 4 as with 1, though batch windows sized for N take more memory at start. Total output gains little past 2 and prompts are read one at a time; see [Concurrency](../../README.md#concurrency---max-running-n) in the README. |
| `--vision dynamic` | Vision encoder inside the engine (log shows `vision=gpu0`). The encoder is not resident by default and the mmproj bytes stay in host RAM. |

A healthy load looks like: `loaded 115.8GiB 61.5s cuda0=15.7GiB cuda1=18.0GiB ram=82.1GiB`, then
`kv 0.0/1.0GiB cuda0 elastic ceiling=1048576`. Both cards end up at about 28 GB used of 32 GB.

When you change model files, empty both `/path/to/cache/vision` and `/path/to/cache/conv`: the image cache is keyed on
image content only.

## Verification

### Kernel tests (`tests_hip/`)

The test targets are excluded from the default build. Build the ones you want with `--target` in the configured tree
and run them in the container with a GPU visible:

```bash
basalt_run bash -c '
  export PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
  cmake --build build -j"$(nproc)" --target \
    ds41_index_key_test ds41_kv_decode_test ds41_prefill_attn_g906_test mmq_g906_test win_exp_test swq_test \
    g906_mv_bench exp_bench
'
```

Unlike the main binary, the test executables stay in `build/`. Run them through `basalt_run` as well, e.g.
`basalt_run build/mmq_g906_test`.

| Target | What it checks | Run |
|---|---|---|
| `ds41_index_key_test` | DeepSeek compressor and index keys against a CPU double reference | `build/ds41_index_key_test` |
| `ds41_kv_decode_test` | Packed fp8 / fp4 cache row decoders, exhaustive, bit for bit | `build/ds41_kv_decode_test` |
| `ds41_prefill_attn_g906_test` | gfx906 prompt attention against the portable path and a CPU reference | `build/ds41_prefill_attn_g906_test check` |
| `mmq_g906_test` | gfx906 MMQ against a CPU reference using ggml's dequantizers, then a microbenchmark | `build/mmq_g906_test` |
| `win_exp_test` | Verify-window routed-expert call against one-token calls | `build/win_exp_test` |
| `swq_test` | Fused SwiGLU + q8_1 quantize, byte parity | `build/swq_test` |
| `g906_mv_bench` | gfx906 matvec vs Basalt's native MMVQ on real GGUF tensors | `build/g906_mv_bench SHARD[,SHARD...] TENSOR` |
| `exp_bench` | Decode-shape timing of the routed-expert kernel | `build/exp_bench` |

The upstream parity programs are also available as targets in hipified form (`ds41_router_parity`,
`ds41_attn_mqa_parity`, `iq1s_parity`, `ds41_dspark_parity` and others; see the end of `CMakeLists.txt`).
TODO: document the expected pass output of each test.

### Serve smoke test

After the container starts, wait for the load line (about a minute; `docker logs -f basalt-gfx906`
in a second terminal shows progress), then query the server:

```bash
for i in $(seq 120); do                           # up to 10 minutes
  docker logs basalt-gfx906 2>&1 | grep -q 'loaded ' && break
  [ "$(docker inspect -f '{{.State.Running}}' basalt-gfx906)" = true ] || { docker logs basalt-gfx906; break; }
  sleep 5
done
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models          # note the model id
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "<model id from /v1/models>", "max_tokens": 64,
       "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

For reference, a 300-token coding answer decodes at about 43–45 tok/s on the test hardware with `--spec 3`.
