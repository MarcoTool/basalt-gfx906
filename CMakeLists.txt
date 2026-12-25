# basalt, HIP / ROCm port for gfx906 (MI50), DeepSeek-V4.1 only (milestone M0: compile + link).
# Derived from the upstream CMakeLists.txt (cc48d62): only the targets the `basalt` exe needs with
# BASALT_MODELS=deepseek41 are kept. See ../PORT_NOTES.md for every non-mechanical change.
cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures")
endif()
project(basalt VERSION 0.7.2 LANGUAGES C CXX HIP)
include(cmake/target_arch.cmake)
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/basalt_version.h
     CONTENT "#define BASALT_VERSION \"@PROJECT_VERSION@\"\n" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(BUILD_TESTING "Build the tests and parity programs (not ported)" OFF)
option(WERROR "Treat compiler warnings as errors" OFF)
option(BASALT_NVTX "NVTX ranges (not available on ROCm; forced off)" OFF)
if(BUILD_TESTING)
  message(FATAL_ERROR "basalt-hip: BUILD_TESTING is not ported")
endif()

find_package(hip REQUIRED)
find_package(hipblas REQUIRED)
find_package(Threads REQUIRED)
message(STATUS "basalt: HIP arch ${CMAKE_HIP_ARCHITECTURES}")
set(_gpu_runtime_target hip::host)
set(_gpu_blas_target roc::hipblas)
set(_gpu_include_directories "")
# every HIP translation unit: the warp-32 shim lives in include/; Basalt's kernels compiled with nvcc defaults
add_compile_options($<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-result> $<$<COMPILE_LANGUAGE:HIP>:-Wno-deprecated-declarations>)
add_compile_definitions(BASALT_HIP=1 BASALT_GFX906=1)
# host-only C++ (g++) includes hipified headers too: give every target the HIP headers and the platform macro
add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__HIP_PLATFORM_AMD__=1>)
include_directories(SYSTEM ${hip_INCLUDE_DIRS} /opt/rocm/include)
# the CUDA intrinsics hipify leaves behind (dp4a, vadd4, PDL device calls, ...) and the warp-32 shim, in every HIP TU
add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/hip_compat.h>")

include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/engine_flags.cmake)
if(NOT BASALT_MODELS STREQUAL "deepseek41")
  message(FATAL_ERROR "basalt-hip: only -DBASALT_MODELS=deepseek41 is ported")
endif()

function(basalt_embed_manifest target)
endfunction()

set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
set(_isa_avx1_flags "-mavx")

# every .cu is HIP
function(basalt_hip_sources)
  foreach(_s IN LISTS ARGN)
    if(_s MATCHES "\\.cu$")
      set_source_files_properties(${_s} PROPERTIES LANGUAGE HIP)
    endif()
  endforeach()
endfunction()

# ---- artifact ----
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model ----
add_library(model STATIC src/model/registry.cpp src/model/rope_flags.cpp src/model/route_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE BASALT_KNOWN_MODELS="${_basalt_known}" BASALT_BUILT_MODELS="${_basalt_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC artifact warnings)

# ---- deepseek41 ----
set(_ds41_srcs src/models/deepseek41/adapter.cpp src/models/deepseek41/tokenizer/pretok_joyai.cpp src/models/deepseek41/pack.cpp
  src/models/deepseek41/model.cpp src/models/deepseek41/session.cpp src/models/deepseek41/layer_ops.cpp
  src/models/deepseek41/ops_kernels.cpp src/models/deepseek41/prompt_host.cpp src/models/deepseek41/ops.cu
  src/models/deepseek41/prefill.cpp src/models/deepseek41/prefill_ffn.cpp src/models/deepseek41/prefill_ffn.cu src/models/deepseek41/attn_batch.cpp src/models/deepseek41/attn_dense.cu
  src/models/deepseek41/dspark.cpp src/models/deepseek41/dspark_kernels.cu)
basalt_hip_sources(${_ds41_srcs})
add_library(model_deepseek41 STATIC ${_ds41_srcs})
target_include_directories(model_deepseek41 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_deepseek41 PUBLIC model tokenizer serve_shared deepseek41_kernels deepseek41_attn deepseek41_vision expert_tier tiers mmq peer_share kernels core ${_gpu_blas_target} ${_gpu_runtime_target})

add_library(models STATIC src/models/builtin.cpp src/models/registry_table.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models PUBLIC engine_session model_deepseek41)
target_compile_definitions(models PUBLIC BASALT_MODEL_DEEPSEEK41=1)

set(_ds41k_srcs src/models/deepseek41/kernels/engram.cu src/models/deepseek41/kernels/attn_index.cu src/models/deepseek41/kernels/engram_hash.cpp)
basalt_hip_sources(${_ds41k_srcs})
add_library(deepseek41_kernels STATIC ${_ds41k_srcs})
target_include_directories(deepseek41_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(deepseek41_kernels PUBLIC kernels ${_gpu_runtime_target})

set(_ds41a_srcs src/models/deepseek41/kernels/attn_mqa.cu src/models/deepseek41/kernels/q_path.cu
  src/models/deepseek41/kernels/attn_out.cu src/models/deepseek41/kernels/attn_out_grouped.cu src/models/deepseek41/kernels/prefill_attn.cu
  src/models/deepseek41/kernels/prefill_attn_g906.cu)
basalt_hip_sources(${_ds41a_srcs})
add_library(deepseek41_attn STATIC ${_ds41a_srcs})
target_include_directories(deepseek41_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(deepseek41_attn PUBLIC kernels ${_gpu_runtime_target})

# the vision encoder: gfx906 port of encoder.cu (fp16 weights and products, batched-head attention)
basalt_hip_sources(src/models/deepseek41/vision/encoder.cu)
add_library(deepseek41_vision STATIC src/models/deepseek41/vision/plan.cpp src/models/deepseek41/vision/encoder.cu)
target_include_directories(deepseek41_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(deepseek41_vision PUBLIC vision_core ${_gpu_blas_target} ${_gpu_runtime_target})
add_executable(ds41_vision_parity src/models/deepseek41/vision/parity.cpp)
target_link_libraries(ds41_vision_parity PRIVATE deepseek41_vision)

# ---- plan ----
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)

# ---- core ----
set(_core_srcs src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/ram_table.cpp src/core/vmm.cpp src/core/elastic_array.cpp src/core/pooled_kv.cpp src/core/file_reads.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
  src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/host_range_lock.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp)
basalt_hip_sources(${_core_srcs})
add_library(core STATIC ${_core_srcs})
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

# ---- kernels (DS-reachable subset; the rest of src/kernels/cuda is dropped, see PORT_NOTES.md) ----
set(_kernels_srcs src/kernels/cuda/sampler.cu src/kernels/cuda/logprobs.cu src/kernels/cuda/elementwise.cu
  src/kernels/cuda/native_mmvq.cu src/kernels/cuda/g906_mv.cu src/kernels/cuda/native_mmvq_wide_q80.cu src/kernels/cuda/native_mmvq_wide_kquant.cu
  src/kernels/cuda/q6k_vhead.cu src/kernels/cuda/iq_kernels.cu src/kernels/cuda/dense_ops.cu src/kernels/cuda/mhc.cu
  src/kernels/cuda/router.cu src/kernels/cuda/route_tail_skip.cu src/kernels/cuda/row_norm.cu src/kernels/cuda/exl3_kernels.cu
  src/kernels/cuda/wait_abort.cu
  src/ngram/ple_reader.cpp)
basalt_hip_sources(${_kernels_srcs})
add_library(kernels STATIC ${_kernels_srcs})
target_link_libraries(kernels PUBLIC core artifact)
foreach(_s src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_mmvq_wide_q80.cu src/kernels/cuda/native_mmvq_wide_kquant.cu src/kernels/cuda/q6k_vhead.cu)
  set_property(SOURCE ${_s} APPEND PROPERTY COMPILE_OPTIONS "-ffast-math;-fno-finite-math-only")
endforeach()

# ---- tiers / expert tier ----
add_library(tiers STATIC src/core/expert_source.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/conversation_store.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
add_library(expert_tier STATIC src/core/expert_tier.cpp)
target_include_directories(expert_tier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(expert_tier PUBLIC model tiers peer_share mmq core kernels kernels_cpu platform ${_gpu_runtime_target})

# ---- vision_core (host-only half of tools/vision; vision_cuda / basalt-vision are not built) ----
set(VISION_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
add_library(vision_core STATIC
  ${VISION_ROOT}/src/vision/preprocess.cpp ${VISION_ROOT}/src/vision/ffmpeg_api.cpp ${VISION_ROOT}/src/vision/video.cpp
  ${VISION_ROOT}/src/vision/mrope_positions.cpp ${VISION_ROOT}/src/vision/mmproj.cpp ${VISION_ROOT}/src/vision/encoder_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu.cpp ${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp)
target_include_directories(vision_core PUBLIC ${VISION_ROOT}/include PRIVATE ${VISION_ROOT}/src/vision)
set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp
                            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mfma")
target_link_libraries(vision_core PUBLIC model_file platform Threads::Threads)

# ---- serve / basalt ----
add_library(serve_shared STATIC src/program/serve/commands.cpp src/program/serve/batch_round.cpp src/program/probe_rates.cpp
  src/program/serve/protocol.cpp src/program/serve/runtime.cpp src/program/serve/request.cpp src/program/serve/request_finish.cpp
  src/program/serve/request_image.cpp src/program/serve/request_parse.cpp src/program/serve/request_prefill.cpp
  src/program/serve/request_restore.cpp src/program/serve/prompt_handles.cpp src/program/serve/session_engine.cpp
  src/program/cli/tokens.cpp src/program/cli/help.cpp)
target_include_directories(serve_shared PUBLIC include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(serve_shared PUBLIC tiers model engine_session grammar tokenizer spec trace_recorder vision_core ${_gpu_runtime_target})

add_executable(basalt src/program/generate.cpp src/program/generate/adapter.cpp src/program/generate/configure.cpp
  src/program/cli/arguments.cpp src/program/cli/serve.cpp src/program/cli/startup.cpp src/program/cli/gpu.cpp)
basalt_ship_to_bin(basalt)
target_include_directories(basalt PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(basalt PRIVATE models serve_shared engine_session ${_gpu_runtime_target})

set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/basalt_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp})
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/probe_report.cpp src/program/probe_derive.cpp src/program/auto_plan.cpp src/program/community_row.cpp src/program/model_registry.cpp src/program/host_rates.cpp
  src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
target_link_libraries(engine_session PUBLIC platform model_file kernels_cpu Threads::Threads)
add_library(trace_recorder STATIC src/core/trace_recorder.cpp)
target_include_directories(trace_recorder PUBLIC include)
target_link_libraries(trace_recorder PRIVATE warnings platform Threads::Threads)
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/schema.cpp src/program/grammar/json_schema.cpp
  src/program/grammar/schema_convert.cpp src/program/grammar/guard.cpp src/program/script_guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp src/program/tokenizer/unicode_flags.cpp
  src/program/tokenizer/pretok_qwen35.cpp src/program/tokenizer/pretok_glm4.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)
add_dependencies(serve_shared git_stamp)
target_include_directories(serve_shared PRIVATE ${CMAKE_BINARY_DIR}/stamp ${CMAKE_BINARY_DIR}/generated)

add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)

# ---- kernels_cpu / ggml (unchanged CPU code) ----
add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
  src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC include)
set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
target_sources(kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
  src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
  src/kernels/cpu/nvfp4_avx2_dpbusd.cpp src/kernels/cpu/mxfp4_avx512.cpp src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
  src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp src/kernels/cpu/iq1_avx2.cpp src/kernels/cpu/iq1_avx2_vnni.cpp
  src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
  src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/exl3_avx2.cpp src/kernels/cpu/exl3_avx512.cpp
  src/kernels/cpu/stq_pair_cpu.cpp src/kernels/cpu/stq_pair_avx2.cpp src/kernels/cpu/stq_pair_avx2_vnni.cpp src/kernels/cpu/stq_pair_avx512.cpp
  $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/iq1_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx1_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/exl3_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/stq_pair_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)

# ---- mmq (prompt-path experts) / peer_share ----
set(_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
set(_mmq_fast_srcs src/prefill/moe_mmq.cu src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu src/prefill/mmq/mmq_g906.cu)
foreach(_t IN LISTS _mmq_types)
  list(APPEND _mmq_fast_srcs src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
basalt_hip_sources(${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
add_library(mmq STATIC ${_mmq_fast_srcs} src/prefill/mmq/quantize_swiglu.cu)
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_property(SOURCE ${_mmq_fast_srcs} APPEND PROPERTY COMPILE_OPTIONS "-ffast-math;-fno-finite-math-only")
target_link_libraries(mmq PUBLIC ggml_quants core ${_gpu_runtime_target})
add_library(peer_share STATIC src/prefill/peer_share.cpp)
target_include_directories(peer_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(peer_share PUBLIC mmq kernels ${_gpu_runtime_target})

# ---- HIP port unit tests (tests_hip/; built on request: `cmake --build ... --target <name>`) ----
set_source_files_properties(tests_hip/index_key_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(ds41_index_key_test EXCLUDE_FROM_ALL tests_hip/index_key_test.cpp)
target_link_libraries(ds41_index_key_test PRIVATE deepseek41_kernels kernels core ${_gpu_runtime_target})
set_source_files_properties(tests_hip/kv_decode_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(ds41_kv_decode_test EXCLUDE_FROM_ALL tests_hip/kv_decode_test.cpp)
target_include_directories(ds41_kv_decode_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(ds41_kv_decode_test PRIVATE ${_gpu_runtime_target})
# upstream parity programs (CPU references), hipified copies; EXCLUDE_FROM_ALL
function(basalt_hip_parity name src)
  set_source_files_properties(${src} PROPERTIES LANGUAGE HIP)
  add_executable(${name} EXCLUDE_FROM_ALL ${src})
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(${name} PRIVATE ${ARGN} ${_gpu_runtime_target})
endfunction()
foreach(_t router_parity norm_parity hc_parity engram_parity attn_index_parity)
  basalt_hip_parity(ds41_${_t} src/models/deepseek41/kernels/${_t}.cpp deepseek41_kernels kernels artifact)
endforeach()
foreach(_t attn_mqa_parity attn_out_parity q_path_parity)
  basalt_hip_parity(ds41_${_t} src/models/deepseek41/kernels/${_t}.cpp deepseek41_attn kernels artifact)
endforeach()
basalt_hip_parity(ds41_cache_rows_parity src/models/deepseek41/kernels/cache_rows_parity.cu)
basalt_hip_parity(ds41_ops_parity src/models/deepseek41/ops_parity.cpp model_deepseek41)
foreach(_t iq_parity iq1s_parity iq_multi_parity mmvq_multi_parity row_norm_parity elementwise_parity logprobs_parity sampler_parity native_expert_parity)
  basalt_hip_parity(${_t} tests/kernels/${_t}.cpp kernels kernels_cpu artifact)
endforeach()
target_compile_definitions(iq1s_parity PRIVATE BASALT_IQ1S_GPU=1)
basalt_hip_parity(ds41_dspark_parity src/models/deepseek41/dspark_parity.cpp model_deepseek41 kernels kernels_cpu artifact)
# track G: verify-window shape of the grouped routed-expert call (window kernel vs one-token calls, bench)
set_source_files_properties(tests_hip/win_exp_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(win_exp_test EXCLUDE_FROM_ALL tests_hip/win_exp_test.cpp)
target_include_directories(win_exp_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(win_exp_test PRIVATE kernels core ${_gpu_runtime_target})
set_source_files_properties(tests_hip/prefill_attn_g906_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(ds41_prefill_attn_g906_test EXCLUDE_FROM_ALL tests_hip/prefill_attn_g906_test.cpp)
target_link_libraries(ds41_prefill_attn_g906_test PRIVATE deepseek41_attn kernels core ${_gpu_runtime_target})
set_source_files_properties(tests_hip/mmq_g906_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(mmq_g906_test EXCLUDE_FROM_ALL tests_hip/mmq_g906_test.cpp)
# gfx906 decode matvec (g906_mv.cu): GB/s and numerics on real GGUF tensors, old vs new kernels
set_source_files_properties(tests_hip/mv_bench.cpp PROPERTIES LANGUAGE HIP)
add_executable(g906_mv_bench EXCLUDE_FROM_ALL tests_hip/mv_bench.cpp)
target_include_directories(g906_mv_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(g906_mv_bench PRIVATE deepseek41_attn kernels artifact core ${_gpu_runtime_target})
target_link_libraries(mmq_g906_test PRIVATE mmq ggml_quants core ${_gpu_runtime_target})
# round 2: decode-shape timing of the grouped routed-expert kernel
set_source_files_properties(tests_hip/exp_bench.cpp PROPERTIES LANGUAGE HIP)
add_executable(exp_bench EXCLUDE_FROM_ALL tests_hip/exp_bench.cpp)
target_include_directories(exp_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(exp_bench PRIVATE kernels core ${_gpu_runtime_target})
# round 8: the shared expert's fused SwiGLU + quantize against the two kernels (byte parity)
set_source_files_properties(tests_hip/swq_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(swq_test EXCLUDE_FROM_ALL tests_hip/swq_test.cpp)
target_include_directories(swq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(swq_test PRIVATE kernels core ${_gpu_runtime_target})
