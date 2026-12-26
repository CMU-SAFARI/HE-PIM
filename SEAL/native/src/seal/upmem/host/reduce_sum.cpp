#include "seal/upmem/host/reduce_sum.h"
#include "seal/upmem/host/lc_layout.h"

namespace seal { namespace upmem { namespace upmem_backend {
// Aggregate (sum) a set of size-2 ciphertexts element-wise, one RNS
// limb group per DPU. Result is written into `result`.
void reduce_sum(
    const std::vector<Ciphertext> &cts, const SEALContext &context, Ciphertext &result, const size_t limbs_per_dpu)
{
    std::string binary = std::string(UPMEM_BINARY_DIR) + "/upmem_reduce_sum";
    if (!context.parameters_set())
        throw std::invalid_argument("encryption parameters are not set correctly");
    if (cts.empty())
        throw std::invalid_argument("reduce_sum: empty ciphertext list");

    lc::hold_bad_ranks();
    if (lc::active(cts[0].poly_modulus_degree()))
    {
        // Split-limb layout: the running sum stays on the DPUs, each term is pushed once.
        auto &q = context.get_context_data(cts[0].parms_id())->parms().coeff_modulus();
        const size_t N = cts[0].poly_modulus_degree(), L = cts[0].coeff_modulus_size();
        result = cts[0];
        std::vector<lc::Row> out(L);
        std::vector<std::vector<lc::Row>> terms(cts.size(), std::vector<lc::Row>(L));
        for (size_t l = 0; l < L; l++)
        {
            out[l].q = &q[l];
            out[l].a0 = result.data(0) + l * N;
            out[l].a1 = result.data(1) + l * N;
            for (size_t t = 0; t < cts.size(); t++)
            {
                terms[t][l].q = &q[l];
                terms[t][l].b0 = cts[t].data(0) + l * N;
                terms[t][l].b1 = cts[t].data(1) + l * N;
            }
        }
        lc::accumulate(out, terms, N, lc::groups_hint(context));
        return;
    }

    const size_t T = cts.size();
    auto &parms = context.get_context_data(cts[0].parms_id())->parms();
    auto &modulis = parms.coeff_modulus();
    const size_t N = cts[0].poly_modulus_degree();
    const size_t L = cts[0].coeff_modulus_size();
    if (limbs_per_dpu == 0 || limbs_per_dpu > L || (L % limbs_per_dpu) != 0)
        throw std::invalid_argument("reduce_sum: L must be divisible by limbs_per_dpu");

    uint64_t *qis = new uint64_t[L];
    uint64_t *const_ratios = new uint64_t[L * 3];
    extract_qi_and_const_ratios(modulis.data(), L, qis, const_ratios);

    struct dpu_set_t dpu_set, dpu;
    uint32_t dpus_to_alloc = L / limbs_per_dpu, nr_of_dpus;
    DPU_ASSERT(dpu_alloc(dpus_to_alloc, NULL, &dpu_set));
    DPU_ASSERT(dpu_load(dpu_set, binary.c_str(), NULL));
    DPU_ASSERT(dpu_get_nr_dpus(dpu_set, &nr_of_dpus));

    const uint64_t IS = limbs_per_dpu * N * sizeof(uint64_t);
    const uint64_t LB = limbs_per_dpu * sizeof(uint64_t);

    reduce_context ctx[dpus_to_alloc];
    for (uint32_t i = 0; i < dpus_to_alloc; i++)
    {
        ctx[i].limb_count = limbs_per_dpu;
        ctx[i].N = N;
        ctx[i].size_in_bytes = IS;
        ctx[i].count = T;
    }
    uint32_t it = 0;
    DPU_FOREACH(dpu_set, dpu, it) DPU_ASSERT(dpu_prepare_xfer(dpu, &ctx[it]));
    DPU_ASSERT(dpu_push_xfer(dpu_set, DPU_XFER_TO_DPU, "REDUCE_CONTEXT", 0, sizeof(ctx[0]), DPU_XFER_DEFAULT));

    DPU_FOREACH(dpu_set, dpu, it)
    {
        uint64_t base_limb = (uint64_t)it * limbs_per_dpu * N;
        for (size_t k = 0; k < T; k++)
        {
            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, k * IS, const_cast<uint64_t *>(cts[k].data()) + base_limb, IS));
            DPU_ASSERT(dpu_copy_to(
                dpu, DPU_MRAM_HEAP_POINTER_NAME, (T + k) * IS,
                const_cast<uint64_t *>(cts[k].data()) + L * N + base_limb, IS));
        }
        DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * T * IS, qis + it * limbs_per_dpu, LB));
        DPU_ASSERT(dpu_copy_to(
            dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * T * IS + LB, const_ratios + it * limbs_per_dpu * 3,
            limbs_per_dpu * 3 * sizeof(uint64_t)));
    }

    DPU_ASSERT(dpu_launch(dpu_set, DPU_SYNCHRONOUS));

    result = cts[0]; // copy metadata (size 2, params, scale)
    DPU_FOREACH(dpu_set, dpu, it)
    {
        uint64_t base_limb = (uint64_t)it * limbs_per_dpu * N;
        DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, result.data() + base_limb, IS));
        DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, T * IS, result.data() + L * N + base_limb, IS));
    }

    DPU_ASSERT(dpu_free(dpu_set));
    delete[] qis;
    delete[] const_ratios;
}
}}} // namespace seal::upmem::upmem_backend
