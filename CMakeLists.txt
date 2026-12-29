cmake_minimum_required(VERSION 3.21)
project(ztensor LANGUAGES CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ZTENSOR_BUILD_TESTS "Build unit tests (needs GTest)" ON)
# Off by default: the binary then runs only on CPUs like the build machine.
# Matters on x86, where the baseline is SSE2; arm64's baseline already has NEON.
option(ZTENSOR_CHECK_FINITE "Throw on NaN/Inf after every block (debug)" OFF)
option(ZTENSOR_NATIVE "Compile for the build machine's CPU (-march=native)" OFF)
# Multi-row float Linear layers through Accelerate's SGEMM. Off elsewhere: the
# inline kernels are the portable path.
if(APPLE)
  option(ZTENSOR_ACCELERATE "Use Apple Accelerate SGEMM for multi-row Linear" ON)
else()
  set(ZTENSOR_ACCELERATE OFF)
endif()

set(ZTENSOR_WARNINGS
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>
  $<$<CXX_COMPILER_ID:MSVC>:/W4>
)

add_library(ztensor
  src/tensor.cpp
  src/add.cpp
  src/mul.cpp
  src/dot.cpp
  src/layers.cpp
  src/attention.cpp
  src/mlp.cpp
  src/transformer.cpp
  src/query_model.cpp
  src/loss.cpp
  src/blas.cpp
  src/thread_pool.cpp
  src/cpu/graph.cpp
)
target_include_directories(ztensor PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_compile_options(ztensor PRIVATE ${ZTENSOR_WARNINGS})
find_package(Threads REQUIRED)
target_link_libraries(ztensor PUBLIC Threads::Threads)
if(ZTENSOR_CHECK_FINITE)
  target_compile_definitions(ztensor PUBLIC ZTENSOR_CHECK_FINITE)
endif()
if(ZTENSOR_ACCELERATE)
  # PUBLIC: Linear is a template, so the switch must reach the user's code.
  target_compile_definitions(ztensor PUBLIC ZF_USE_ACCELERATE)
  target_link_libraries(ztensor PUBLIC "-framework Accelerate")
endif()
if(ZTENSOR_NATIVE)
  # PUBLIC: the kernels are templates, compiled in the user's translation units.
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native ZTENSOR_HAS_MARCH_NATIVE)
  if(ZTENSOR_HAS_MARCH_NATIVE)
    target_compile_options(ztensor PUBLIC -march=native)
  elseif(MSVC)
    target_compile_options(ztensor PUBLIC /arch:AVX2)
  endif()
endif()

# zf::cuda (src/cuda/): the same training graphs on CUDA. Optional; a build
# with the CUDA toolkit (found by CMake's CUDAToolkit module) and
# -DZTENSOR_CUDA=ON gets it. No vcpkg port is needed: CUDA ships its own
# runtime and the graph uses only cudart.
option(ZTENSOR_CUDA "Build zf::cuda, training graphs on CUDA" OFF)
if(ZTENSOR_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(ztensor_cuda src/cuda/graph.cu)
  set_target_properties(ztensor_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_compile_definitions(ztensor_cuda PUBLIC ZTENSOR_CUDA)
  target_link_libraries(ztensor_cuda PUBLIC ztensor CUDA::cudart)
endif()

# zf::apple (src/apple/): training graphs on the GPU, on MPSGraph. Apple only;
# CPU-only builds are unchanged.
if(APPLE)
  option(ZTENSOR_APPLE_GPU "Build zf::apple, training graphs on the GPU (MPSGraph)" ON)
else()
  set(ZTENSOR_APPLE_GPU OFF)
endif()
if(ZTENSOR_APPLE_GPU)
  enable_language(OBJCXX)
  # #include "apple/graph.h", through ztensor's src/
  add_library(ztensor_apple src/apple/graph.mm)
  target_compile_options(ztensor_apple PRIVATE -fobjc-arc ${ZTENSOR_WARNINGS})
  target_compile_definitions(ztensor_apple PUBLIC ZTENSOR_APPLE_GPU)
  target_link_libraries(ztensor_apple PUBLIC ztensor
    "-framework Foundation" "-framework Metal"
    "-framework MetalPerformanceShaders" "-framework MetalPerformanceShadersGraph")
endif()

# The README example.
add_executable(find_symbol examples/find_symbol.cpp)
target_link_libraries(find_symbol PRIVATE ztensor)
target_compile_options(find_symbol PRIVATE ${ZTENSOR_WARNINGS})

if(ZTENSOR_BUILD_TESTS)
  enable_testing()
  find_package(GTest CONFIG REQUIRED)

  add_executable(ztensor_tests
    tests/tensor_test.cpp
    tests/layers_test.cpp
    tests/mlp_test.cpp
    tests/transformer_test.cpp
    tests/cross_attention_test.cpp
    tests/softmax_exp_test.cpp
    tests/query_model_test.cpp
    tests/loss_test.cpp
    tests/batch_test.cpp
    tests/bf16_test.cpp
    tests/thread_pool_test.cpp
    tests/replicas_test.cpp
    tests/lowrescross_test.cpp
    tests/focuscross_test.cpp
    tests/split_state_test.cpp
    tests/unistack_test.cpp
    tests/cpu_graph_test.cpp
    tests/rl_trainer_test.cpp
  )
  target_include_directories(ztensor_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(ztensor_tests PRIVATE ztensor GTest::gtest_main)
  if(ZTENSOR_APPLE_GPU)
    target_sources(ztensor_tests PRIVATE tests/apple_graph_test.cpp)
    target_link_libraries(ztensor_tests PRIVATE ztensor_apple)
  endif()
  if(ZTENSOR_CUDA)
    target_sources(ztensor_tests PRIVATE tests/cuda_graph_test.cpp)
    target_link_libraries(ztensor_tests PRIVATE ztensor_cuda)
  endif()

  include(GoogleTest)
  # Enumerate at ctest time: a slow first launch of a large, template-heavy
  # binary can exceed the build-time discovery timeout.
  gtest_discover_tests(ztensor_tests
    DISCOVERY_MODE PRE_TEST
    DISCOVERY_TIMEOUT 60
  )
endif()

# Microbenchmarks for the hot paths; reports timings, not pass/fail.
add_executable(ztensor_bench benchmarks/tensor_bench.cpp)
target_link_libraries(ztensor_bench PRIVATE ztensor)

# LowResCross at a policy's size: timings and CPU / GPU load per way of
# stepping. macOS only (libproc and ioreg), and it times the Apple graphs.
if(APPLE AND ZTENSOR_APPLE_GPU)
  add_executable(lowrescross_bench benchmarks/lowrescross_bench.cpp)
  target_link_libraries(lowrescross_bench PRIVATE ztensor)
  if(ZTENSOR_APPLE_GPU)
    target_link_libraries(lowrescross_bench PRIVATE ztensor_apple)
  endif()
  if(ZTENSOR_CUDA)
    target_link_libraries(lowrescross_bench PRIVATE ztensor_cuda)
  endif()
endif()
