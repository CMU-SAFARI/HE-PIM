#include "seal/upmem/host/upmem_ntt.h"
#include "seal/upmem/support/upmem_context.h"
#include "seal/upmem/support/utils.h"
#include "seal/upmem/host/lc_layout.h"
#include <set>

namespace seal { namespace upmem { namespace upmem_backend {

void perform_ntt(
    Ciphertext &encrypted, const SEALContext &context, const ntt_direction ntt_type, const size_t limbs_per_dpu)
{
    lc::hold_bad_ranks();
    if (lc::active(encrypted.poly_modulus_degree()))
    {
        // Split-limb layout: every limb over k DPUs, host all-to-all between the two passes.
        auto &cd = *context.get_context_data(encrypted.parms_id());
        auto tabs = cd.small_ntt_tables();
        const size_t N = encrypted.poly_modulus_degree(), L = encrypted.coeff_modulus_size();
        std::vector<uint64_t *> polys;
        std::vector<const util::NTTTables *> t;
        for (size_t l = 0; l < L; l++)
            for (size_t p = 0; p < encrypted.size(); p++)
            {
                polys.push_back(encrypted.data(p) + l * N);
                t.push_back(&tabs[l]);
            }
        lc::ntt(polys, t, ntt_type == ntt_direction::inverse, lc::groups_hint(context));
        return;
    }

    std::string ntt_binary = std::string(UPMEM_BINARY_DIR) + "/upmem_ntt";

    // Verify parameters
    if (!context.parameters_set())
    {
        throw std::invalid_argument("encryption parameters are not set correctly");
    }

    auto parm_id = encrypted.parms_id();
    auto &parms = context.get_context_data(parm_id)->parms();
    auto &modulis = parms.coeff_modulus();
    size_t N = encrypted.poly_modulus_degree();
    size_t L = encrypted.coeff_modulus_size();
    size_t polys_count = encrypted.size(); // No.of Polynomials

    uint64_t *qis = new uint64_t[modulis.size()];
    uint64_t *const_ratios = new uint64_t[modulis.size() * 3];
    extract_qi_and_const_ratios(modulis.data(), modulis.size(), qis, const_ratios);

    auto upmem_precomp = context.get_upmem_precomputations(parm_id);
    auto n_rows_2d_ntt = context.get_n_rows_2d_ntt();
    auto n_columns_2d_ntt = context.get_n_columns_2d_ntt();

    std::vector<std::shared_ptr<uint64_t>> twfs;
    if (ntt_type == ntt_direction::forward)
    {
        twfs = upmem_precomp->get_forward_twfs();
    }
    else if (ntt_type == ntt_direction::inverse)
    {
        twfs = upmem_precomp->get_inverse_twfs();
    }
    else
    {
        throw std::invalid_argument("ntt_type should be forward or inverse");
    }
    if (twfs.size() != 3)
    {
        throw std::invalid_argument("twfs size should be 3");
    }
    auto outer_ntt_twfs = twfs[0];
    auto inner_row_ntt_twfs = twfs[1];
    auto inner_col_ntt_twfs = twfs[2];

    if (limbs_per_dpu == 0 || limbs_per_dpu > 2 * L)
    {
        std::string msg = "limbs_per_dpu cannot be zero or greater than L=" + std::to_string(L) +
                          ". Current value: " + std::to_string(limbs_per_dpu);
        throw std::invalid_argument(msg);
    }

    // DPU allocation and load binary
    struct dpu_set_t dpu_set, dpu;
    uint32_t dpus_to_alloc = polys_count * L / limbs_per_dpu; // one limb to one DPU
    uint32_t limbs_in_last_dpu = polys_count * L % limbs_per_dpu;
    if (limbs_in_last_dpu > 0)
    {
        dpus_to_alloc += 1;
    }
    uint32_t tasklets_to_use = NR_TASKLETS;
    uint32_t nr_of_dpus;

#if UPMEM_ENERGY
    struct dpu_probe_t probe;
    DPU_ASSERT(dpu_probe_init("energy_probe", &probe));
#endif

    // Allocate DPUs and load binary
    DPU_ASSERT(dpu_alloc(dpus_to_alloc, NULL, &dpu_set));
    DPU_ASSERT(dpu_load(dpu_set, ntt_binary.c_str(), NULL));
    DPU_ASSERT(dpu_get_nr_dpus(dpu_set, &nr_of_dpus));

    const uint64_t input_size_in_bytes = limbs_per_dpu * N * sizeof(uint64_t);
    const uint64_t input_size_in_bytes_last_dpu = limbs_in_last_dpu * N * sizeof(uint64_t);
    const uint64_t twf_size_in_bytes_PER_row = n_rows_2d_ntt * sizeof(uint64_t);
    const uint64_t twf_size_in_bytes_PER_col = n_columns_2d_ntt * sizeof(uint64_t);

    ntt_context ntt_ctx[dpus_to_alloc];
    size_t context_branch = limbs_in_last_dpu ? nr_of_dpus - 1 : nr_of_dpus;
    for (uint64_t i = 0, j = 0; i < context_branch; i++, j = i % L)
    {
        ntt_ctx[i].limb_count = limbs_per_dpu;
        ntt_ctx[i].N = N;
        ntt_ctx[i].size_in_bytes = input_size_in_bytes;
        ntt_ctx[i].R = n_rows_2d_ntt;
        ntt_ctx[i].C = n_columns_2d_ntt;
        ntt_ctx[i].ntt_type = ntt_type;
        ntt_ctx[i].col_size = n_columns_2d_ntt << 3;
        ntt_ctx[i].row_size = n_rows_2d_ntt << 3;
        ntt_ctx[i].col_dist = n_columns_2d_ntt / NR_TASKLETS;
        ntt_ctx[i].row_dist = n_rows_2d_ntt / NR_TASKLETS;
        ntt_ctx[i].limb_size_in_bytes = N * sizeof(uint64_t);
        ntt_ctx[i].twf_size_in_bytes_PER_row = twf_size_in_bytes_PER_row;
        ntt_ctx[i].twf_size_in_bytes_PER_col = twf_size_in_bytes_PER_col;
        ntt_ctx[i].twf_size_in_bytes_FOR_rows = limbs_per_dpu * twf_size_in_bytes_PER_row;
        ntt_ctx[i].twf_size_in_bytes_FOR_cols = limbs_per_dpu * twf_size_in_bytes_PER_col;
        ntt_ctx[i].outer_twf_offset = input_size_in_bytes;
        ntt_ctx[i].inner_row_twf_offset = 2 * input_size_in_bytes;
        ntt_ctx[i].inner_col_twf_offset = 2 * input_size_in_bytes + limbs_per_dpu * twf_size_in_bytes_PER_row;
        ntt_ctx[i].modulus_offset =
            2 * input_size_in_bytes + limbs_per_dpu * (twf_size_in_bytes_PER_row + twf_size_in_bytes_PER_col);
        ntt_ctx[i].const_ratio_offset =
            2 * input_size_in_bytes +
            limbs_per_dpu * (twf_size_in_bytes_PER_row + twf_size_in_bytes_PER_col + sizeof(uint64_t));
        ntt_ctx[i].wram_alloc_size = std::max(ntt_ctx[i].row_size, ntt_ctx[i].col_size);
    }

    if (limbs_in_last_dpu)
    {
        ntt_ctx[nr_of_dpus - 1].limb_count = limbs_in_last_dpu;
        ntt_ctx[nr_of_dpus - 1].N = N;
        ntt_ctx[nr_of_dpus - 1].size_in_bytes = input_size_in_bytes_last_dpu;
        ntt_ctx[nr_of_dpus - 1].R = n_rows_2d_ntt;
        ntt_ctx[nr_of_dpus - 1].C = n_columns_2d_ntt;
        ntt_ctx[nr_of_dpus - 1].ntt_type = ntt_type;
        ntt_ctx[nr_of_dpus - 1].col_size = n_columns_2d_ntt << 3;
        ntt_ctx[nr_of_dpus - 1].row_size = n_rows_2d_ntt << 3;
        ntt_ctx[nr_of_dpus - 1].col_dist = n_columns_2d_ntt / NR_TASKLETS;
        ntt_ctx[nr_of_dpus - 1].row_dist = n_rows_2d_ntt / NR_TASKLETS;
        ntt_ctx[nr_of_dpus - 1].limb_size_in_bytes = N * sizeof(uint64_t);
        ntt_ctx[nr_of_dpus - 1].twf_size_in_bytes_PER_row = twf_size_in_bytes_PER_row;
        ntt_ctx[nr_of_dpus - 1].twf_size_in_bytes_PER_col = twf_size_in_bytes_PER_col;
        ntt_ctx[nr_of_dpus - 1].twf_size_in_bytes_FOR_rows = limbs_in_last_dpu * twf_size_in_bytes_PER_row;
        ntt_ctx[nr_of_dpus - 1].twf_size_in_bytes_FOR_cols = limbs_in_last_dpu * twf_size_in_bytes_PER_col;
        ntt_ctx[nr_of_dpus - 1].outer_twf_offset = input_size_in_bytes_last_dpu;
        ntt_ctx[nr_of_dpus - 1].inner_row_twf_offset = 2 * input_size_in_bytes_last_dpu;
        ntt_ctx[nr_of_dpus - 1].inner_col_twf_offset =
            2 * input_size_in_bytes_last_dpu + limbs_in_last_dpu * twf_size_in_bytes_PER_row;
        ntt_ctx[nr_of_dpus - 1].modulus_offset =
            2 * input_size_in_bytes_last_dpu +
            limbs_in_last_dpu * (twf_size_in_bytes_PER_row + twf_size_in_bytes_PER_col);
        ntt_ctx[nr_of_dpus - 1].const_ratio_offset =
            2 * input_size_in_bytes_last_dpu +
            limbs_in_last_dpu * (twf_size_in_bytes_PER_row + twf_size_in_bytes_PER_col + sizeof(uint64_t));
        ntt_ctx[nr_of_dpus - 1].wram_alloc_size =
            std::max(ntt_ctx[nr_of_dpus - 1].row_size, ntt_ctx[nr_of_dpus - 1].col_size);
    }

    ntt_transfer_sizes ntt_transfers[dpus_to_alloc];
    for (uint64_t i = 0, j = 0; i < context_branch; i++, j = i % L)
    {
        ntt_transfers[i].encrypted_size = input_size_in_bytes;
        ntt_transfers[i].outer_twf_size = limbs_per_dpu * N * sizeof(uint64_t);
        ntt_transfers[i].inner_row_twf_size = limbs_per_dpu * twf_size_in_bytes_PER_row;
        ntt_transfers[i].inner_col_twf_size = limbs_per_dpu * twf_size_in_bytes_PER_col;
        ntt_transfers[i].qis_size = limbs_per_dpu * sizeof(uint64_t);
        ntt_transfers[i].const_ratios_size = limbs_per_dpu * 3 * sizeof(uint64_t);
    }
    if (limbs_in_last_dpu)
    {
        ntt_transfers[nr_of_dpus - 1].encrypted_size = input_size_in_bytes_last_dpu;
        ntt_transfers[nr_of_dpus - 1].outer_twf_size = limbs_in_last_dpu * N * sizeof(uint64_t);
        ntt_transfers[nr_of_dpus - 1].inner_row_twf_size = limbs_in_last_dpu * twf_size_in_bytes_PER_row;
        ntt_transfers[nr_of_dpus - 1].inner_col_twf_size = limbs_in_last_dpu * twf_size_in_bytes_PER_col;
        ntt_transfers[nr_of_dpus - 1].qis_size = limbs_in_last_dpu * sizeof(uint64_t);
        ntt_transfers[nr_of_dpus - 1].const_ratios_size = limbs_in_last_dpu * 3 * sizeof(uint64_t);
    }

    uint64_t dpu_iterator = 0;
    DPU_FOREACH(dpu_set, dpu, dpu_iterator) { DPU_ASSERT(dpu_prepare_xfer(dpu, &ntt_ctx[dpu_iterator])); }
    DPU_ASSERT(dpu_push_xfer(dpu_set, DPU_XFER_TO_DPU, "NTT_CONTEXT", 0, sizeof(ntt_ctx[0]), DPU_XFER_DEFAULT));

    if (limbs_in_last_dpu)
    {
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            auto base_qi_idx = ((dpu_iterator * limbs_per_dpu) % L);

            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted.data() + base_qi_idx * N,
                ntt_transfers[dpu_iterator].encrypted_size));
            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[dpu_iterator].outer_twf_offset,
                outer_ntt_twfs.get() + base_qi_idx * N, ntt_transfers[dpu_iterator].outer_twf_size));
            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[dpu_iterator].inner_row_twf_offset,
                inner_row_ntt_twfs.get() + base_qi_idx * n_rows_2d_ntt,
                ntt_transfers[dpu_iterator].inner_row_twf_size));
            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[dpu_iterator].inner_col_twf_offset,
                inner_col_ntt_twfs.get() + base_qi_idx * n_columns_2d_ntt,
                ntt_transfers[dpu_iterator].inner_col_twf_size));
            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[dpu_iterator].modulus_offset, qis + base_qi_idx,
                ntt_transfers[dpu_iterator].qis_size));
            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[dpu_iterator].const_ratio_offset,
                const_ratios + base_qi_idx * 3, ntt_transfers[dpu_iterator].const_ratios_size));
        }
    }
    else
    {
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted.data() + dpu_iterator * limbs_per_dpu * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, ntt_transfers[0].encrypted_size,
            DPU_XFER_DEFAULT));
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, outer_ntt_twfs.get() + ((dpu_iterator * limbs_per_dpu) % L) * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[0].outer_twf_offset,
            ntt_transfers[0].outer_twf_size, DPU_XFER_DEFAULT));
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(
                dpu_prepare_xfer(dpu, inner_row_ntt_twfs.get() + ((dpu_iterator * limbs_per_dpu) % L) * n_rows_2d_ntt));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[0].inner_row_twf_offset,
            ntt_transfers[0].inner_row_twf_size, DPU_XFER_DEFAULT));
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(
                dpu, inner_col_ntt_twfs.get() + ((dpu_iterator * limbs_per_dpu) % L) * n_columns_2d_ntt));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[0].inner_col_twf_offset,
            ntt_transfers[0].inner_col_twf_size, DPU_XFER_DEFAULT));

        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, qis + ((dpu_iterator * limbs_per_dpu) % L)));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[0].modulus_offset, ntt_transfers[0].qis_size,
            DPU_XFER_DEFAULT));
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, const_ratios + ((dpu_iterator * limbs_per_dpu) % L) * 3));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, ntt_ctx[0].const_ratio_offset,
            ntt_transfers[0].const_ratios_size, DPU_XFER_DEFAULT));
    }

#if UPMEM_ENERGY
    DPU_ASSERT(dpu_probe_start(&probe));
#endif

    DPU_ASSERT(dpu_launch(dpu_set, DPU_SYNCHRONOUS));

#if UPMEM_PRINT
    read_log(dpu_set, { 4, 5, 6, 7 });
#endif

#if UPMEM_ENERGY
    DPU_ASSERT(dpu_probe_stop(&probe));
#endif

    DPU_FOREACH(dpu_set, dpu, dpu_iterator)
    {
        DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted.data() + dpu_iterator * limbs_per_dpu * N));
    }
    DPU_ASSERT(dpu_push_xfer(
        dpu_set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, input_size_in_bytes, DPU_XFER_DEFAULT));

    DPU_ASSERT(dpu_free(dpu_set));

    free(qis);
    free(const_ratios);
}
}}} // namespace seal::upmem::upmem_backend
