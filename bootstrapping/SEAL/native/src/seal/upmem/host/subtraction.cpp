#include "seal/upmem/host/subtraction.h"
#include "seal/upmem/host/lc_layout.h"
#include <stdexcept>
#include "seal/plaintext.h"
#include "seal/context.h"
#include <vector>

namespace seal { namespace upmem { namespace upmem_backend {

void hsub(
    Ciphertext &encrypted1, const Ciphertext &encrypted2, std::size_t size, const SEALContext &context,
    Ciphertext &result, const size_t limbs_per_dpu)
{
    lc::hold_bad_ranks();
    if (lc::active(encrypted1.poly_modulus_degree()))
    {
        lc::ct_ew(EW_SUB, encrypted1, &encrypted2, size, context);
        return;
    }

    std::string subtraction_binary = std::string(UPMEM_BINARY_DIR) + "/upmem_subtraction";

    // Verify parameters
    if (!context.parameters_set())
    {
        throw std::invalid_argument("encryption parameters are not set correctly");
    }
    auto &parms = context.first_context_data()->parms();
    auto &qis = parms.coeff_modulus();
    size_t N = encrypted1.poly_modulus_degree();
    size_t L = encrypted1.coeff_modulus_size();
    size_t polys_count = size; // Performing subtraction on minimum number of polynomials

    Ciphertext temp = encrypted2;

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
    // Allow user to cap the number of DPUs via environment variable UPMEM_MAX_DPUS
    {
        const char *env = std::getenv("UPMEM_MAX_DPUS");
        if (env != nullptr)
        {
            uint32_t cap = static_cast<uint32_t>(std::atoi(env));
            if (cap > 0 && dpus_to_alloc > cap)
            {
                dpus_to_alloc = cap;
            }
        }
    }
    uint32_t tasklets_to_use = NR_TASKLETS;
    uint32_t nr_of_dpus;

#if UPMEM_ENERGY
    struct dpu_probe_t probe;
    DPU_ASSERT(dpu_probe_init("energy_probe", &probe));
#endif

    // Allocate DPUs and load binary
    DPU_ASSERT(dpu_alloc(dpus_to_alloc, NULL, &dpu_set));
    DPU_ASSERT(dpu_load(dpu_set, subtraction_binary.c_str(), NULL));
    DPU_ASSERT(dpu_get_nr_dpus(dpu_set, &nr_of_dpus));

    const uint64_t input_size_in_bytes = limbs_per_dpu * N * sizeof(uint64_t);
    const uint64_t input_size_in_bytes_last_dpu = limbs_in_last_dpu * N * sizeof(uint64_t);

    subtraction_context sub_ctx[dpus_to_alloc];
    size_t context_branch = limbs_in_last_dpu ? nr_of_dpus - 1 : nr_of_dpus;
    for (uint64_t i = 0, j = 0; i < context_branch; i++, j = i % L)
    {
        sub_ctx[i].limb_count = limbs_per_dpu;
        sub_ctx[i].N = N;
        sub_ctx[i].size_in_bytes = input_size_in_bytes;
    }
    if (limbs_in_last_dpu)
    {
        sub_ctx[nr_of_dpus - 1].limb_count = limbs_in_last_dpu;
        sub_ctx[nr_of_dpus - 1].N = N;
        sub_ctx[nr_of_dpus - 1].size_in_bytes = input_size_in_bytes_last_dpu;
    }

    uint64_t *qis_replicated = new uint64_t[qis.size() * SUBTRACTION_BLOCK_SIZE];
    replicateAndInterleaveArray(qis.data(), qis.size(), SUBTRACTION_BLOCK_SIZE, qis_replicated);

    uint64_t dpu_iterator = 0;
    DPU_FOREACH(dpu_set, dpu, dpu_iterator) { DPU_ASSERT(dpu_prepare_xfer(dpu, &sub_ctx[dpu_iterator])); }
    DPU_ASSERT(dpu_push_xfer(dpu_set, DPU_XFER_TO_DPU, "SUBTRACTION_CONTEXT", 0, sizeof(sub_ctx[0]), DPU_XFER_DEFAULT));

    if (limbs_in_last_dpu)
    {
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            if (dpu_iterator == nr_of_dpus - 1)
            {
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted1.data() + dpu_iterator * limbs_per_dpu * N,
                    input_size_in_bytes_last_dpu));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, input_size_in_bytes_last_dpu,
                    temp.data() + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes_last_dpu));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * input_size_in_bytes_last_dpu,
                    qis_replicated + dpu_iterator * limbs_per_dpu * N / SUBTRACTION_BLOCK_SIZE * sizeof(uint64_t),
                    limbs_in_last_dpu * N / SUBTRACTION_BLOCK_SIZE * sizeof(uint64_t)));
            }
            else
            {
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, encrypted1.data() + dpu_iterator * limbs_per_dpu * N,
                    input_size_in_bytes));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, input_size_in_bytes,
                    temp.data() + dpu_iterator * limbs_per_dpu * N, input_size_in_bytes));
                DPU_ASSERT(dpu_copy_to(
                    dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * input_size_in_bytes,
                    qis_replicated + dpu_iterator * limbs_per_dpu * N / SUBTRACTION_BLOCK_SIZE * sizeof(uint64_t),
                    limbs_per_dpu * N / SUBTRACTION_BLOCK_SIZE * sizeof(uint64_t)));
            }
        }
    }
    else
    {
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted1.data() + dpu_iterator * limbs_per_dpu * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, input_size_in_bytes, DPU_XFER_DEFAULT));
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(dpu_prepare_xfer(dpu, temp.data() + dpu_iterator * limbs_per_dpu * N));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, input_size_in_bytes, input_size_in_bytes,
            DPU_XFER_DEFAULT));
        DPU_FOREACH(dpu_set, dpu, dpu_iterator)
        {
            DPU_ASSERT(
                dpu_prepare_xfer(dpu, qis_replicated + dpu_iterator * limbs_per_dpu * N / SUBTRACTION_BLOCK_SIZE));
        }
        DPU_ASSERT(dpu_push_xfer(
            dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 2 * input_size_in_bytes,
            limbs_per_dpu * N / SUBTRACTION_BLOCK_SIZE * sizeof(uint64_t), DPU_XFER_DEFAULT));
    }

#if UPMEM_ENERGY
    DPU_ASSERT(dpu_probe_start(&probe));
#endif

    DPU_ASSERT(dpu_launch(dpu_set, DPU_SYNCHRONOUS));

#if UPMEM_PRINT
    read_log(dpu_set);
#endif

#if UPMEM_ENERGY
    DPU_ASSERT(dpu_probe_stop(&probe));
#endif

    DPU_FOREACH(dpu_set, dpu, dpu_iterator)
    {
        DPU_ASSERT(dpu_prepare_xfer(dpu, encrypted1.data() + dpu_iterator * limbs_per_dpu * N));
    }

    DPU_ASSERT(dpu_push_xfer(
        dpu_set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, input_size_in_bytes, DPU_XFER_DEFAULT));

    free(qis_replicated);

    DPU_ASSERT(dpu_free(dpu_set));
}

// c0 -= plaintext (NTT form, same level) on the DPUs; c1 is unchanged.
void psub(
    Ciphertext &encrypted, const Plaintext &plaintext, std::size_t size, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu)
{
    lc::hold_bad_ranks();
    const size_t N = encrypted.poly_modulus_degree(), L = encrypted.coeff_modulus_size();
    if (!lc::active(N))
        throw std::runtime_error("psub: only the split layout is implemented");
    auto &q = context.get_context_data(encrypted.parms_id())->parms().coeff_modulus();
    std::vector<lc::Row> rows(L);
    for (size_t l = 0; l < L; l++)
    {
        rows[l].q = &q[l];
        rows[l].a0 = encrypted.data(0) + l * N;
        rows[l].b0 = plaintext.data() + l * N;
    }
    lc::ew(EW_SUB, rows, N, lc::groups_hint(context));
}

void csub(
    Ciphertext &encrypted, const uint64_t scalar, std::size_t size, const SEALContext &context, Ciphertext &result,
    const size_t limbs_per_dpu)
{
    throw std::logic_error("csub is not implemented");
}
}}} // namespace seal::upmem::upmem_backend
