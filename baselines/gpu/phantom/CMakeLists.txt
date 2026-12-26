# gpu_phantom: the paper workloads on NEXUS-CUDA's PhantomFHE, compiled with the
# flags of NEXUS/cuda/CMakeLists.txt (Release, -O3, separable compilation,
# per-thread default stream, PHANTOM_USE_CUDA_PTX).
cmake_minimum_required(VERSION 3.20)
project(hepim_gpu_phantom LANGUAGES CXX CUDA)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
set(CMAKE_CUDA_ARCHITECTURES 80)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17 --default-stream per-thread")
add_compile_definitions(PHANTOM_USE_CUDA_PTX)
set(PHANTOM ${NEXUS_DIR}/cuda/thirdparty/phantom-fhe)
file(GLOB_RECURSE PHANTOM_SRC CONFIGURE_DEPENDS "${PHANTOM}/src/*.cu")
add_executable(gpu_phantom ${CMAKE_CURRENT_SOURCE_DIR}/../gpu_phantom.cu ${PHANTOM_SRC})
target_include_directories(gpu_phantom PRIVATE ${PHANTOM}/include)
