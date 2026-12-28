set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES}
    ${CMAKE_CURRENT_SOURCE_DIR}/utils.cpp
)

install(
    FILES
        ${CMAKE_CURRENT_LIST_DIR}/auto_rows_context.h
        ${CMAKE_CURRENT_LIST_DIR}/auto_slice_context.h
        ${CMAKE_CURRENT_LIST_DIR}/bconv_partial_context.h
        ${CMAKE_CURRENT_LIST_DIR}/bconv_partial_s_context.h
        ${CMAKE_CURRENT_LIST_DIR}/cnumth.h
        ${CMAKE_CURRENT_LIST_DIR}/cuintarith.h
        ${CMAKE_CURRENT_LIST_DIR}/cuintarithsmallmod.h
        ${CMAKE_CURRENT_LIST_DIR}/ew_tile_context.h
        ${CMAKE_CURRENT_LIST_DIR}/kcycles.h
        ${CMAKE_CURRENT_LIST_DIR}/ksmul_tile_context.h
        ${CMAKE_CURRENT_LIST_DIR}/ksmul_tile_s_context.h
        ${CMAKE_CURRENT_LIST_DIR}/ntt_batch_context.h
        ${CMAKE_CURRENT_LIST_DIR}/ntt_batch_s_context.h
        ${CMAKE_CURRENT_LIST_DIR}/pmult_context.h
        ${CMAKE_CURRENT_LIST_DIR}/utils.h
    DESTINATION
        ${SEAL_INCLUDES_INSTALL_DIR}/seal/upmem/support
)

set(SEAL_SOURCE_FILES ${SEAL_SOURCE_FILES} PARENT_SCOPE)
