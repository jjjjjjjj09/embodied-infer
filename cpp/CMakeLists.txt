cmake_minimum_required(VERSION 3.18)
project(embodied_infer_cpp_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")

if(NOT DEFINED PROJECT_ROOT)
  get_filename_component(PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
endif()

set(TRT_SDK_INCLUDE_DIR "${PROJECT_ROOT}/third_party/tensorrt_sdk/include")
set(TRT_LIB_DIR "${PROJECT_ROOT}/.venv-trt/lib/python3.11/site-packages/tensorrt_libs")
set(CUDA_INCLUDE_DIR "/usr/local/cuda/include")
set(CUDA_LIB_DIR "/usr/local/cuda/lib64")

find_file(TRT_LIBRARY NAMES libnvinfer.so.10 PATHS "${TRT_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_file(CUDART_LIBRARY NAMES libcudart.so PATHS "${CUDA_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

if(NOT EXISTS "${TRT_SDK_INCLUDE_DIR}/NvInfer.h")
  message(FATAL_ERROR "TensorRT C++ headers missing: ${TRT_SDK_INCLUDE_DIR}")
endif()

add_library(trt_runtime STATIC
  src/cuda_buffer.cpp
  src/trt_engine.cpp
)
target_include_directories(trt_runtime PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${TRT_SDK_INCLUDE_DIR}"
  "${CUDA_INCLUDE_DIR}"
)
target_link_libraries(trt_runtime PUBLIC "${TRT_LIBRARY}" "${CUDART_LIBRARY}")
target_compile_options(trt_runtime PRIVATE -Wno-deprecated-declarations)

add_executable(trt_infer src/main.cpp)
target_link_libraries(trt_infer PRIVATE trt_runtime)

enable_testing()
add_executable(trt_runtime_tests tests/test_runtime.cpp)
target_link_libraries(trt_runtime_tests PRIVATE trt_runtime)

add_test(NAME cpp_missing_engine
  COMMAND trt_infer --engine /nonexistent/engine.engine --input /nonexistent/input.bin --iterations 1)
set_tests_properties(cpp_missing_engine PROPERTIES WILL_FAIL TRUE)

add_test(NAME cpp_invalid_mode
  COMMAND trt_infer --engine /nonexistent/engine.engine --input /nonexistent/input.bin --mode invalid --iterations 1)
set_tests_properties(cpp_invalid_mode PROPERTIES WILL_FAIL TRUE)

if(DEFINED TEST_ENGINE AND DEFINED TEST_INPUT)
  add_test(NAME cpp_real_engine_smoke
    COMMAND trt_infer --engine "${TEST_ENGINE}" --input "${TEST_INPUT}" --mode both --warmup 0 --iterations 1)
endif()
