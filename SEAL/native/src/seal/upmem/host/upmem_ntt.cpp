#include "seal/upmem/host/upmem_ntt.h"
#include "seal/upmem/host/lc_layout.h"
#include <vector>

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {

            void perform_ntt(Ciphertext &encrypted, const SEALContext &context, const ntt_direction ntt_type)
            {
                lc::prepare(encrypted.poly_modulus_degree());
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
            }
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
