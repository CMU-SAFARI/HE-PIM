#include "seal/upmem/support/upmem_context.h"
#include "seal/util/uintarithsmallmod.h"
#include "seal/util/common.h"
#include "seal/util/defines.h"
#include "seal/util/iterator.h"
#include "seal/util/pointer.h"
#include <algorithm>
#include "seal/upmem/support/utils.h"

using namespace seal::util;

namespace seal { namespace upmem { namespace upmem_backend {

UpmemPrecomp::UpmemPrecomp(
    std::shared_ptr<const SEALContext::ContextData> &context_data, const uint64_t n_rows, const uint64_t n_columns)
{
    setNTTTwiddleFactors(context_data, n_rows, n_columns);
}

void UpmemPrecomp::setNTTTwiddleFactors(
    std::shared_ptr<const SEALContext::ContextData> &context_data, const uint64_t n_rows, const uint64_t n_columns)
{
    auto &parms = context_data->parms();
    auto &coeff_modulus = parms.coeff_modulus();
    size_t N = parms.poly_modulus_degree();
    size_t coeff_modulus_size = coeff_modulus.size();

    size_t total_eles = coeff_modulus_size * N;

    outerNTTTwiddleFactors_ =
        std::shared_ptr<uint64_t>(new uint64_t[coeff_modulus_size * N], std::default_delete<uint64_t[]>());
    outerInvNTTTwiddleFactors_ =
        std::shared_ptr<uint64_t>(new uint64_t[coeff_modulus_size * N], std::default_delete<uint64_t[]>());

    innerRowNTTTwiddleFactors_ =
        std::shared_ptr<uint64_t>(new uint64_t[coeff_modulus_size * n_rows], std::default_delete<uint64_t[]>());
    innerColNTTTwiddleFactors_ =
        std::shared_ptr<uint64_t>(new uint64_t[coeff_modulus_size * n_columns], std::default_delete<uint64_t[]>());

    innerRowInvNTTTwiddleFactors_ =
        std::shared_ptr<uint64_t>(new uint64_t[coeff_modulus_size * n_rows], std::default_delete<uint64_t[]>());
    innerColInvNTTTwiddleFactors_ =
        std::shared_ptr<uint64_t>(new uint64_t[coeff_modulus_size * n_columns], std::default_delete<uint64_t[]>());

    auto base_q = iter(parms.coeff_modulus());
    auto base_q_ntt_tables = iter(context_data->small_ntt_tables());

    // UPMEM-specific 2D NTT precomputations

    uint64_t iter_count = 0;
    SEAL_ITERATE(iter(context_data->small_ntt_tables(), sizeof(0)), coeff_modulus_size, [&](const auto I) {
        uint64_t *base_outer_ntt_twfs = outerNTTTwiddleFactors_.get() + iter_count * N; // 1
        uint64_t *base_outer_inv_ntt_twfs = outerInvNTTTwiddleFactors_.get() + iter_count * N; // 2

        uint64_t *base_inner_row_ntt_twfs = innerRowNTTTwiddleFactors_.get() + iter_count * n_rows; // 3
        uint64_t *base_inner_col_ntt_twfs = innerColNTTTwiddleFactors_.get() + iter_count * n_columns; // 4

        uint64_t *base_inner_row_inv_ntt_twfs = innerRowInvNTTTwiddleFactors_.get() + iter_count * n_rows; // 5
        uint64_t *base_inner_col_inv_ntt_twfs = innerColInvNTTTwiddleFactors_.get() + iter_count * n_columns; // 6

        auto modulus = get<0>(I).modulus();
        uint64_t psi = get<0>(I).get_root();
        uint64_t psi_inv;
        try_invert_uint_mod(psi, modulus, psi_inv);

        uint64_t ninv_rows, ninv_columns;
        try_invert_uint_mod(n_rows, modulus, ninv_rows);
        try_invert_uint_mod(n_columns, modulus, ninv_columns);

        for (uint64_t i = 0; i < n_rows; i++)
        {
            for (uint64_t j = 0; j < n_columns; j++)
            {
                *(base_outer_ntt_twfs + i * n_columns + j) = exponentiate_uint_mod(psi, i * j, modulus);
                *(base_outer_inv_ntt_twfs + i * n_columns + j) = exponentiate_uint_mod(psi_inv, i * j, modulus);
                ;
            }
        }

        uint64_t psi_row = exponentiate_uint_mod(psi, n_columns, modulus);
        uint64_t psi_inv_row = exponentiate_uint_mod(psi_inv, n_columns, modulus);

        uint64_t psi_col = exponentiate_uint_mod(psi, n_rows, modulus);
        uint64_t psi_inv_col = exponentiate_uint_mod(psi_inv, n_rows, modulus);

        *(base_inner_row_ntt_twfs) = 1; // Power 0
        *(base_inner_col_ntt_twfs) = 1;
        *(base_inner_row_inv_ntt_twfs) = 1;
        *(base_inner_col_inv_ntt_twfs) = 1;

        *(base_inner_row_ntt_twfs + 1) = psi_row; // Power 1
        *(base_inner_col_ntt_twfs + 1) = psi_col;
        *(base_inner_row_inv_ntt_twfs + 1) = psi_inv_row;
        *(base_inner_col_inv_ntt_twfs + 1) = psi_inv_col;

        for (uint64_t i = 2; i < n_rows; i++)
        {
            *(base_inner_row_ntt_twfs + i) = multiply_uint_mod(*(base_inner_row_ntt_twfs + (i - 1)), psi_row, modulus);
            *(base_inner_row_inv_ntt_twfs + i) =
                multiply_uint_mod(*(base_inner_row_inv_ntt_twfs + (i - 1)), psi_inv_row, modulus);
        }

        for (uint64_t i = 2; i < n_columns; i++)
        {
            *(base_inner_col_ntt_twfs + i) = multiply_uint_mod(*(base_inner_col_ntt_twfs + (i - 1)), psi_col, modulus);
            *(base_inner_col_inv_ntt_twfs + i) =
                multiply_uint_mod(*(base_inner_col_inv_ntt_twfs + (i - 1)), psi_inv_col, modulus);
        }

        bit_reverse_vector(base_inner_row_ntt_twfs, n_rows);
        bit_reverse_vector(base_inner_col_ntt_twfs, n_columns);

        bit_reverse_vector(base_inner_row_inv_ntt_twfs, n_rows);
        bit_reverse_vector(base_inner_col_inv_ntt_twfs, n_columns);

        *(base_inner_row_inv_ntt_twfs) = ninv_rows;
        *(base_inner_col_inv_ntt_twfs) = ninv_columns;

        iter_count++;
    });

    forward_twfs_ = { outerNTTTwiddleFactors_, innerRowNTTTwiddleFactors_, innerColNTTTwiddleFactors_ };
    inverse_twfs_ = { outerInvNTTTwiddleFactors_, innerRowInvNTTTwiddleFactors_, innerColInvNTTTwiddleFactors_ };
}

}}} // namespace seal::upmem::upmem_backend
