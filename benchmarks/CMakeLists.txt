cmake_minimum_required(VERSION 3.13)

find_package(OpenMP REQUIRED)

# seal_<name> is built from run_<name>.cpp
set(OPERATION_TESTS
    negate addition subtraction mult pmult cmult reduce ntt automorph bconv bconv_md
    relin rotate conv evalmod nn bootstrap
    pmshoup lazyrelin hoist deferred lc)
set(PAPER_DRIVERS paper timing nttscale lola layout)
foreach(name ${OPERATION_TESTS} ${PAPER_DRIVERS})
    add_executable(seal_${name} ${CMAKE_CURRENT_SOURCE_DIR}/run_${name}.cpp)
    target_link_libraries(seal_${name} PUBLIC SEAL::seal)
endforeach()

# the layout studies also use OpenMP on the host
foreach(name layoutA layoutbud)
    add_executable(seal_${name} ${CMAKE_CURRENT_SOURCE_DIR}/run_${name}.cpp)
    target_link_libraries(seal_${name} PUBLIC SEAL::seal OpenMP::OpenMP_CXX)
endforeach()
