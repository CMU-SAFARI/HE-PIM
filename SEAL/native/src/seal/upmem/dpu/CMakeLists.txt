cmake_minimum_required(VERSION 3.5.0)
project(upmem_kernels VERSION 0.1.0)

include(${UPMEM_HOME}/share/upmem/cmake/dpu.cmake)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_C_FLAGS_DEBUG "-Wall -Wextra -g -Og")
set(CMAKE_C_FLAGS_RELEASE "-Wall -Wextra -g0 -O3")

message(STATUS "Using DPU SDK from: ${UPMEM_HOME}")


if(NOT NR_TASKLETS EQUAL 16)
    message(FATAL_ERROR "The DPU kernels divide their work among 16 tasklets. Set NR_TASKLETS=16.")
endif()

message(STATUS "Number of tasklets per DPU (Inside DPU compile): ${NR_TASKLETS}")

function(setup_project_target target_name sources)
    add_executable(${target_name} ${sources})

    seal_set_include_directories(${target_name})

    target_compile_options(${target_name} PUBLIC -DNR_TASKLETS=${NR_TASKLETS} -DUPMEM_ENERGY=${UPMEM_ENERGY} -DUPMEM_PRINT=${UPMEM_PRINT})

    target_link_options(${target_name} PUBLIC -DNR_TASKLETS=${NR_TASKLETS} -DUPMEM_ENERGY=${UPMEM_ENERGY} -DUPMEM_PRINT=${UPMEM_PRINT})

    install(
        FILES $<TARGET_FILE:${target_name}>
        DESTINATION ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/backend/upmem
    )
endfunction()

# upmem_<name> is built from <name>.c
set(BACKEND_KERNELS auto_slice bconv_partial empty ew_tile ksmul_tile ntt_batch pmult_cyc pmult_shoup)
# kernels of the layout study (benchmarks/run_layout_study.cpp)
set(LAYOUT_STUDY_KERNELS auto_rows bconv_partial_s ksmul_tile_s ntt_batch_s)
# Variants for timing and counting. _fast, _fn, and _fnd replace the modular multiplication, so their results are wrong.
# _cnt counts modular operations.
set(VARIANT_KERNELS
    auto_slice_fnd bconv_partial_cnt bconv_partial_fast bconv_partial_fn
    bconv_partial_fnd bconv_partial_s_fast ew_tile_cnt ew_tile_fast
    ew_tile_fn ew_tile_fnd ksmul_tile_cnt ksmul_tile_fast
    ksmul_tile_fn ksmul_tile_fnd ksmul_tile_s_fast ntt_batch_cnt
    ntt_batch_fast ntt_batch_fn ntt_batch_fnd ntt_batch_s_fast)
foreach(name ${BACKEND_KERNELS} ${LAYOUT_STUDY_KERNELS} ${VARIANT_KERNELS})
    setup_project_target(upmem_${name} ${CMAKE_CURRENT_SOURCE_DIR}/${name}.c)
    # a jump table faults the DPU at launch in these position-independent binaries
    target_compile_options(upmem_${name} PRIVATE -fno-jump-tables)
endforeach()
