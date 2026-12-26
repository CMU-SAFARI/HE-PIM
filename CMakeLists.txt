cmake_minimum_required(VERSION 3.13)
project(HE_PIM VERSION 1.0.0 LANGUAGES CXX C)

set(NR_TASKLETS 16 CACHE STRING "Number of tasklets per DPU")
set(UPMEM_PRINT 0 CACHE STRING "Enable DPU print statements (debugging only, slows the kernels down)")
set(UPMEM_ENERGY 0 CACHE STRING "Enable DPU energy measurements")

add_subdirectory(SEAL)
add_subdirectory(benchmarks)
