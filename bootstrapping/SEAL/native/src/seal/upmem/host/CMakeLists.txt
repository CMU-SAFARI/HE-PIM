message(STATUS "Using HOST from: ${UPMEM_HOME}")

message(STATUS ${DPU_HOST_INCLUDE_DIRECTORIES})

set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES}
    ${CMAKE_CURRENT_SOURCE_DIR}/addition.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/automorphism.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/relinearize.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/pmshoup.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/evalmod.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bootstrap.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bconv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bconv_md.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/multiplication.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/negate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bench.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/lc_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/upmem_ntt.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/reduce_sum.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/subtraction.cpp
    # ${CMAKE_CURRENT_SOURCE_DIR}/helpers.cpp
)

install(
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/upmem_backend.h
        ${CMAKE_CURRENT_SOURCE_DIR}/negate.h
        ${CMAKE_CURRENT_SOURCE_DIR}/upmem_ntt.h
        ${CMAKE_CURRENT_SOURCE_DIR}/addition.h
        # ${CMAKE_CURRENT_SOURCE_DIR}/automorphism.h
        # ${CMAKE_CURRENT_SOURCE_DIR}/bconv.h
        ${CMAKE_CURRENT_SOURCE_DIR}/multiplication.h
        # ${CMAKE_CURRENT_SOURCE_DIR}/reduce_sum.h
        ${CMAKE_CURRENT_SOURCE_DIR}/subtraction.h
        # ${CMAKE_CURRENT_SOURCE_DIR}/helpers.h
    DESTINATION
        ${SEAL_INCLUDES_INSTALL_DIR}/seal/upmem/host
)

set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES} PARENT_SCOPE)
