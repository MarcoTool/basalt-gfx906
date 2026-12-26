# Build container for Basalt-gfx906 (ROCm 7.14 for gfx906, Ubuntu 24.04).
#
# Reconstructed from `docker history` of the image the reference binary was built in: that image is
# mixa3607/llama.cpp-gfx906:b10920-rocm-7.14-mxxm plus exactly this one layer. This file itself has not been used
# for a build yet. The base image comes from https://github.com/mixa3607/ML-gfx906 (MIT); it provides ROCm
# 7.14.0-gfx906 under /opt/rocm (ROCM_PATH=/opt/rocm, AMDGPU_TARGETS=gfx906).
#
#   docker build -t basalt-gfx906-build docker/gfx906
FROM mixa3607/llama.cpp-gfx906:b10920-rocm-7.14-mxxm
USER root
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*
ENTRYPOINT ["/bin/bash"]
