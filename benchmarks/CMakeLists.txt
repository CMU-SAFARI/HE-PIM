cmake_minimum_required(VERSION 3.13)

find_package(OpenMP REQUIRED)

# seal_<name> is built from run_<name>.cpp
set(TESTS lc conv evalmod nn pmshoup lazyrelin hoist deferred)
set(PAPER_DRIVERS paper timing nttscale lola layout_study layout_convert)
foreach(name ${TESTS} ${PAPER_DRIVERS})
    add_executable(seal_${name} ${CMAKE_CURRENT_SOURCE_DIR}/run_${name}.cpp)
    target_link_libraries(seal_${name} PUBLIC SEAL::seal)
endforeach()

# the layout studies also use OpenMP on the host
foreach(name layout_study layout_convert)
    target_link_libraries(seal_${name} PUBLIC OpenMP::OpenMP_CXX)
endforeach()
