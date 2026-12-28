# CKKS bootstrapping of NEXUS (bootstrapping/) and the programs of the paper that use it. This directory is under GPL-3.0.
find_package(OpenMP REQUIRED)
set(NTL_DIR "" CACHE PATH "Installation directory of NTL")
find_path(NTL_INCLUDE NTL/RR.h HINTS ${NTL_DIR}/include REQUIRED)
find_library(NTL_LIBRARY ntl HINTS ${NTL_DIR}/lib REQUIRED)

file(GLOB BOOT_SOURCES CONFIGURE_DEPENDS bootstrapping/*.cpp bootstrapping/common/*.cpp)
add_library(nexus_boot STATIC ${BOOT_SOURCES})
target_include_directories(nexus_boot PUBLIC bootstrapping bootstrapping/common ${NTL_INCLUDE})
target_link_libraries(nexus_boot PUBLIC SEAL::seal ${NTL_LIBRARY} OpenMP::OpenMP_CXX)

# LeNet-ReLU: on the DPUs, or on one CPU core in a build without the UPMEM backend
add_executable(lenet_he16 lenet_he16.cpp)
target_link_libraries(lenet_he16 nexus_boot)

if(USE_UPMEM)
    add_executable(boot_pim16 boot_pim16.cpp)
    target_link_libraries(boot_pim16 nexus_boot)
    foreach(name test_dispatch test_lc)
        add_executable(${name} ${name}.cpp)
        target_link_libraries(${name} SEAL::seal)
    endforeach()
endif()
