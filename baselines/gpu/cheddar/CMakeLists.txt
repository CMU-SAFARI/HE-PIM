# gpu_cheddar: the paper workloads on Cheddar, built with Cheddar's own CMake.
cmake_minimum_required(VERSION 3.24)
project(hepim_gpu_cheddar LANGUAGES CUDA CXX)
set(BUILD_UNITTEST OFF CACHE BOOL "" FORCE)
set(ENABLE_EXTENSION OFF CACHE BOOL "" FORCE)
add_subdirectory(${CHEDDAR_DIR} cheddar)
add_executable(gpu_cheddar ${CMAKE_CURRENT_SOURCE_DIR}/../gpu_cheddar.cu)
target_link_libraries(gpu_cheddar PRIVATE cheddar)
set_target_properties(gpu_cheddar PROPERTIES CUDA_ARCHITECTURES 80)
