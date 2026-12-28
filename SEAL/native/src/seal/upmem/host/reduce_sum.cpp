#include "seal/upmem/host/reduce_sum.h"
#include "seal/upmem/host/lc_layout.h"
#include <stdexcept>

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {

            void reduce_sum(const std::vector<Ciphertext> &cts, const SEALContext &context, Ciphertext &result)
            {
                if (cts.empty())
                    throw std::invalid_argument("reduce_sum: empty ciphertext list");
                lc::prepare(cts[0].poly_modulus_degree());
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
            }
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
