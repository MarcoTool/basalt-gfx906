// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip. The
// build sets BASALT_CUDA_CC (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check
// reads these names, so no file spells the number.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

namespace basalt::core {

#if defined(BASALT_HIP)
// HIP port: the build targets gfx906 (MI50), which HIP reports as compute capability 9.0. The authoritative check is the
// gcnArchName test in core/device.cu (device_info); this one is the 9.0 pre-filter the card-selection code uses.
inline constexpr int kCudaCC = 90;
inline constexpr int kCudaCCMajor = 9;
inline constexpr int kCudaCCMinor = 0;
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }
inline std::string cuda_cc_name() { return "gfx906"; }
inline std::string cuda_cc_dotted() { return "gfx906 (HIP 9.0)"; }
#else
inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 120 or 121
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// "sm_120" / "sm_121", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0" / "12.1", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

#endif

}  // namespace basalt::core
