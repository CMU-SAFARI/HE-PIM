#include "seal/upmem/host/pmshoup.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/support/utils.h"
extern "C"
{
#include <dpu.h>
}
#include <string>
#include <vector>

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            uint64_t g_barrett_cyc = 0, g_shoup_cyc = 0;

            static uint64_t read_max_cycles(dpu_set_t set)
            {
                struct dpu_set_t dpu;
                uint64_t mx = 0, c;
                DPU_FOREACH(set, dpu)
                {
                    DPU_ASSERT(dpu_copy_from(dpu, "DPU_CYCLES", 0, &c, sizeof(c)));
                    if (c > mx)
                        mx = c;
                }
                return mx;
            }

            void pmult_barrett_cyc(Ciphertext &e, const Plaintext &pt, const SEALContext &context)
            {
                std::string bin = std::string(UPMEM_BINARY_DIR) + "/upmem_pmult_cyc";
                auto &parms = context.get_context_data(e.parms_id())->parms();
                auto &mod = parms.coeff_modulus();
                size_t N = e.poly_modulus_degree(), L = e.coeff_modulus_size();
                uint64_t *qis = new uint64_t[L], *cr = new uint64_t[L * 3];
                extract_qi_and_const_ratios(mod.data(), L, qis, cr);
                struct dpu_set_t set, dpu;
                lc::hold_bad_ranks();
                DPU_ASSERT(dpu_alloc(L, NULL, &set));
                DPU_ASSERT(dpu_load(set, bin.c_str(), NULL));
                pmult_context ctx;
                ctx.limb_count = 1;
                ctx.N = N;
                ctx.size_in_bytes = N * sizeof(uint64_t);
                DPU_ASSERT(dpu_broadcast_to(set, "PMULT_CONTEXT", 0, &ctx, sizeof(ctx), DPU_XFER_DEFAULT));
                const uint64_t IS = (uint64_t)N * sizeof(uint64_t);
                uint32_t d = 0;
                DPU_FOREACH(set, dpu, d)
                {
                    uint64_t o = d * N;
                    DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, e.data(0) + o, IS));
                    DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, e.data(0) + L * N + o, IS));
                    DPU_ASSERT(dpu_copy_to(
                        dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * IS, const_cast<uint64_t *>(pt.data()) + o, IS));
                    DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 3 * IS, qis + d, sizeof(uint64_t)));
                    DPU_ASSERT(dpu_copy_to(
                        dpu, DPU_MRAM_HEAP_POINTER_NAME, 3 * IS + sizeof(uint64_t), cr + d * 3, 3 * sizeof(uint64_t)));
                }
                DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
                g_barrett_cyc = read_max_cycles(set);
                DPU_FOREACH(set, dpu, d)
                {
                    uint64_t o = d * N;
                    DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, e.data(0) + o, IS));
                    DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, e.data(0) + L * N + o, IS));
                }
                DPU_ASSERT(dpu_free(set));
                delete[] qis;
                delete[] cr;
            }

            void pmult_shoup(Ciphertext &e, const Plaintext &pt, const SEALContext &context)
            {
                std::string bin = std::string(UPMEM_BINARY_DIR) + "/upmem_pmult_shoup";
                auto &parms = context.get_context_data(e.parms_id())->parms();
                auto &mod = parms.coeff_modulus();
                size_t N = e.poly_modulus_degree(), L = e.coeff_modulus_size();
                // Shoup factors per limb: floor(pt[i]*2^64/q)
                std::vector<uint64_t> shoup((size_t)L * N);
                for (size_t l = 0; l < L; l++)
                {
                    uint64_t q = mod[l].value();
                    for (size_t i = 0; i < N; i++)
                    {
                        unsigned __int128 t = ((unsigned __int128)pt.data()[l * N + i]) << 64;
                        shoup[l * N + i] = (uint64_t)(t / q);
                    }
                }
                uint64_t *qis = new uint64_t[L];
                for (size_t l = 0; l < L; l++)
                    qis[l] = mod[l].value();
                struct dpu_set_t set, dpu;
                lc::hold_bad_ranks();
                DPU_ASSERT(dpu_alloc(L, NULL, &set));
                DPU_ASSERT(dpu_load(set, bin.c_str(), NULL));
                pmult_context ctx;
                ctx.limb_count = 1;
                ctx.N = N;
                ctx.size_in_bytes = N * sizeof(uint64_t);
                DPU_ASSERT(dpu_broadcast_to(set, "PMULT_CONTEXT", 0, &ctx, sizeof(ctx), DPU_XFER_DEFAULT));
                const uint64_t IS = (uint64_t)N * sizeof(uint64_t);
                uint32_t d = 0;
                DPU_FOREACH(set, dpu, d)
                {
                    uint64_t o = d * N;
                    DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, e.data(0) + o, IS));
                    DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, e.data(0) + L * N + o, IS));
                    DPU_ASSERT(dpu_copy_to(
                        dpu, DPU_MRAM_HEAP_POINTER_NAME, 2 * IS, const_cast<uint64_t *>(pt.data()) + o, IS));
                    DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 3 * IS, shoup.data() + o, IS));
                    DPU_ASSERT(dpu_copy_to(dpu, DPU_MRAM_HEAP_POINTER_NAME, 4 * IS, qis + d, sizeof(uint64_t)));
                }
                DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
                g_shoup_cyc = read_max_cycles(set);
                DPU_FOREACH(set, dpu, d)
                {
                    uint64_t o = d * N;
                    DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, 0, e.data(0) + o, IS));
                    DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, IS, e.data(0) + L * N + o, IS));
                }
                DPU_ASSERT(dpu_free(set));
                delete[] qis;
            }
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
