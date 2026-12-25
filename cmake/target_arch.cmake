# cmake/target_arch.cmake (HIP port): x86-64 host, one HIP architecture (gfx906). BASALT_CUDA_CC is not used by the
# HIP build (include/basalt/core/cuda_cc.hpp keys on BASALT_HIP); BASALT_ARM64 stays OFF.
set(BASALT_ARM64 OFF)
set(BASALT_CUDA_ARCH_A "")
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
  message(WARNING "basalt-hip: CMAKE_HIP_ARCHITECTURES is '${CMAKE_HIP_ARCHITECTURES}', the port targets gfx906")
endif()
message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; HIP arch ${CMAKE_HIP_ARCHITECTURES}")
