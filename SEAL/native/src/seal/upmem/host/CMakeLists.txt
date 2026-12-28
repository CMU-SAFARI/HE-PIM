message(STATUS "Using HOST from: ${UPMEM_HOME}")

set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES}
    ${CMAKE_CURRENT_SOURCE_DIR}/automorphism.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bconv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bench.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/elementwise.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/evalmod.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/lc_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/pmshoup.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/reduce_sum.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/relinearize.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/upmem_ntt.cpp
)

install(
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/automorph.h
        ${CMAKE_CURRENT_SOURCE_DIR}/bconv.h
        ${CMAKE_CURRENT_SOURCE_DIR}/bench.h
        ${CMAKE_CURRENT_SOURCE_DIR}/conv.h
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise.h
        ${CMAKE_CURRENT_SOURCE_DIR}/evalmod.h
        ${CMAKE_CURRENT_SOURCE_DIR}/lc_layout.h
        ${CMAKE_CURRENT_SOURCE_DIR}/pmshoup.h
        ${CMAKE_CURRENT_SOURCE_DIR}/reduce_sum.h
        ${CMAKE_CURRENT_SOURCE_DIR}/relinearize.h
        ${CMAKE_CURRENT_SOURCE_DIR}/upmem_backend.h
        ${CMAKE_CURRENT_SOURCE_DIR}/upmem_ntt.h
    DESTINATION
        ${SEAL_INCLUDES_INSTALL_DIR}/seal/upmem/host
)

set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES} PARENT_SCOPE)
