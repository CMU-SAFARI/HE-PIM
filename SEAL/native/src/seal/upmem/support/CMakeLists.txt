set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES}
    ${CMAKE_CURRENT_SOURCE_DIR}/utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/upmem_context.cpp
)

install(
    FILES
        ${CMAKE_CURRENT_LIST_DIR}/negate_context.h
        ${CMAKE_CURRENT_LIST_DIR}/addition_context.h
        ${CMAKE_CURRENT_LIST_DIR}/multiplication_context.h
        ${CMAKE_CURRENT_LIST_DIR}/subtraction_context.h
        ${CMAKE_CURRENT_LIST_DIR}/ntt_context.h
        ${CMAKE_CURRENT_LIST_DIR}/utils.h
        ${CMAKE_CURRENT_LIST_DIR}/upmem_context.h
        ${CMAKE_CURRENT_LIST_DIR}/cnumth.h
        ${CMAKE_CURRENT_LIST_DIR}/cuintarith.h
        ${CMAKE_CURRENT_LIST_DIR}/cuintarithsmallmod.h
    DESTINATION
        ${SEAL_INCLUDES_INSTALL_DIR}/seal/upmem/support
)

set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES} PARENT_SCOPE)
