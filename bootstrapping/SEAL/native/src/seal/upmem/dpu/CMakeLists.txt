cmake_minimum_required(VERSION 3.5.0)
project(upmem_kernels VERSION 0.1.0)

include(${UPMEM_HOME}/share/upmem/cmake/dpu.cmake)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_C_FLAGS_DEBUG "-Wall -Wextra -g -Og")
set(CMAKE_C_FLAGS_RELEASE "-Wall -Wextra -g0 -O3")

message(STATUS "Using DPU SDK from: ${UPMEM_HOME}")

set(UPMEM_NEGATE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/negate.c)
set(UPMEM_ADDITION_SRC ${CMAKE_CURRENT_SOURCE_DIR}/addition.c)
set(UPMEM_SUBTRACTION_SRC ${CMAKE_CURRENT_SOURCE_DIR}/subtraction.c)
set(UPMEM_MULTIPLICATION_SRC ${CMAKE_CURRENT_SOURCE_DIR}/multiplication.c)
set(UPMEM_PMULT_SRC ${CMAKE_CURRENT_SOURCE_DIR}/pmult.c)
set(UPMEM_CMULT_SRC ${CMAKE_CURRENT_SOURCE_DIR}/cmult.c)
set(UPMEM_REDUCE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/reduce_sum.c)
set(UPMEM_BCONV_SRC ${CMAKE_CURRENT_SOURCE_DIR}/bconv.c)
set(UPMEM_BCONVP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/bconv_partial.c)
set(UPMEM_AUTO_SRC ${CMAKE_CURRENT_SOURCE_DIR}/automorph.c)
set(UPMEM_KSMUL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/ksmul.c)
set(UPMEM_PMCYC_SRC ${CMAKE_CURRENT_SOURCE_DIR}/pmult_cyc.c)
set(UPMEM_PMSHOUP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/pmult_shoup.c)
set(UPMEM_NTT_SRC ${CMAKE_CURRENT_SOURCE_DIR}/ntt.c)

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

setup_project_target(upmem_negate ${UPMEM_NEGATE_SRC})
setup_project_target(upmem_addition ${UPMEM_ADDITION_SRC})
setup_project_target(upmem_subtraction ${UPMEM_SUBTRACTION_SRC})
setup_project_target(upmem_multiplication ${UPMEM_MULTIPLICATION_SRC})
setup_project_target(upmem_ntt ${UPMEM_NTT_SRC})

setup_project_target(upmem_pmult ${UPMEM_PMULT_SRC})
setup_project_target(upmem_cmult ${UPMEM_CMULT_SRC})
setup_project_target(upmem_reduce_sum ${UPMEM_REDUCE_SRC})
setup_project_target(upmem_bconv ${UPMEM_BCONV_SRC})
setup_project_target(upmem_automorph ${UPMEM_AUTO_SRC})
setup_project_target(upmem_auto_slice ${CMAKE_CURRENT_SOURCE_DIR}/auto_slice.c)
setup_project_target(upmem_ksmul ${UPMEM_KSMUL_SRC})
setup_project_target(upmem_pmult_cyc ${UPMEM_PMCYC_SRC})
setup_project_target(upmem_pmult_shoup ${UPMEM_PMSHOUP_SRC})
setup_project_target(upmem_bconv_partial ${UPMEM_BCONVP_SRC})

# layout study kernels
setup_project_target(upmem_ew_tile ${CMAKE_CURRENT_SOURCE_DIR}/ew_tile.c)
# a switch jump table faults the DPU in these PIE binaries (see ew_tile.c)
target_compile_options(upmem_ew_tile PRIVATE -fno-jump-tables)
setup_project_target(upmem_ntt_batch ${CMAKE_CURRENT_SOURCE_DIR}/ntt_batch.c)
setup_project_target(upmem_bconv_tile ${CMAKE_CURRENT_SOURCE_DIR}/bconv_tile.c)

# split-limb layout backend (lc_layout.cpp)
setup_project_target(upmem_ksmul_tile ${CMAKE_CURRENT_SOURCE_DIR}/ksmul_tile.c)

# Hardware-multiplier stand-ins (modular multiply replaced by one XOR; timing only)
setup_project_target(upmem_ew_tile_fast ${CMAKE_CURRENT_SOURCE_DIR}/ew_tile_fast.c)
target_compile_options(upmem_ew_tile_fast PRIVATE -fno-jump-tables)
setup_project_target(upmem_ntt_batch_fast ${CMAKE_CURRENT_SOURCE_DIR}/ntt_batch_fast.c)
setup_project_target(upmem_ksmul_fast ${CMAKE_CURRENT_SOURCE_DIR}/ksmul_fast.c)
setup_project_target(upmem_bconv_tile_fast ${CMAKE_CURRENT_SOURCE_DIR}/bconv_tile_fast.c)
setup_project_target(upmem_bconv_partial_fast ${CMAKE_CURRENT_SOURCE_DIR}/bconv_partial_fast.c)
setup_project_target(upmem_ksmul_tile_fast ${CMAKE_CURRENT_SOURCE_DIR}/ksmul_tile_fast.c)

# layout-budget study kernels (benchmarks/run_layoutbud.cpp); the backend does not use them
setup_project_target(upmem_ntt_batch_s ${CMAKE_CURRENT_SOURCE_DIR}/ntt_batch_s.c)
setup_project_target(upmem_ksmul_tile_s ${CMAKE_CURRENT_SOURCE_DIR}/ksmul_tile_s.c)
setup_project_target(upmem_auto_rows ${CMAKE_CURRENT_SOURCE_DIR}/auto_rows.c)
setup_project_target(upmem_bconv_partial_s ${CMAKE_CURRENT_SOURCE_DIR}/bconv_partial_s.c)
