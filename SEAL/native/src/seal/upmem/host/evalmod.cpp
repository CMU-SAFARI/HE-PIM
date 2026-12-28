#include "seal/upmem/host/evalmod.h"
#include "seal/upmem/host/elementwise.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/host/relinearize.h"
#include "seal/evaluator.h"
#include "seal/util/ntt.h"
#include "seal/ckks.h"
#include <algorithm>
#include <stdexcept>
#include <vector>
using namespace seal::util;

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {

            // CKKS rescale to next level (mirrors SEAL's divide_and_round_q_last_ntt_inplace).
            void rescale_upmem(Ciphertext &ct, const SEALContext &context)
            {
                auto &cd = *context.get_context_data(ct.parms_id());
                auto &parms = cd.parms();
                const size_t N = parms.poly_modulus_degree();
                const size_t L = parms.coeff_modulus().size();
                auto &modulus = parms.coeff_modulus();
                auto inv_q_last = cd.rns_tool()->inv_q_last_mod_q();
                const Modulus &last = modulus[L - 1];
                const size_t size = ct.size();

                lc::prepare(N);
                const NTTTables *tabs = cd.small_ntt_tables();
                std::vector<uint64_t *> lastp(size);
                std::vector<std::vector<uint64_t *>> limbs(size);
                std::vector<const NTTTables *> tb(L - 1);
                std::vector<uint64_t> inv(L - 1);
                for (size_t i = 0; i + 1 < L; i++)
                {
                    tb[i] = &tabs[i];
                    inv[i] = inv_q_last[i].operand;
                }
                for (size_t c = 0; c < size; c++)
                {
                    lastp[c] = ct.data(c) + (L - 1) * N;
                    for (size_t i = 0; i + 1 < L; i++)
                        limbs[c].push_back(ct.data(c) + i * N);
                }
                lc::divide_last(lastp, &tabs[L - 1], limbs, tb, inv, nullptr, N, lc::groups_hint(context));

                // Move to next level: copy the L-1 valid limbs into a next-level ciphertext.
                auto next_pid = cd.next_context_data()->parms_id();
                Ciphertext dest;
                dest.resize(context, next_pid, size);
                for (size_t c = 0; c < size; c++)
                    for (size_t i = 0; i < L - 1; i++)
                        std::copy(ct.data(c) + i * N, ct.data(c) + i * N + N, dest.data(c) + i * N);
                dest.scale() = ct.scale() / static_cast<double>(last.value());
                dest.is_ntt_form() = ct.is_ntt_form();
                ct = std::move(dest);
            }

            void evalpoly_upmem(
                Ciphertext x, const std::vector<double> &roots, const RelinKeys &rk, const SEALContext &context,
                Ciphertext &result)
            {
                if (roots.empty())
                    throw std::invalid_argument("evalpoly: no roots");
                lc::prepare(x.poly_modulus_degree());
                // Leaf factors x - root_k
                CKKSEncoder encoder(context);
                std::vector<Ciphertext> level;
                for (double a : roots)
                {
                    Plaintext pa;
                    encoder.encode(a, x.parms_id(), x.scale(), pa);
                    Ciphertext f = x;
                    // f = x - a  (component-0 minus plaintext)
                    auto &cd = *context.get_context_data(x.parms_id());
                    size_t N = cd.parms().poly_modulus_degree();
                    auto &mod = cd.parms().coeff_modulus();
                    std::vector<lc::Row> rows(mod.size());
                    for (size_t i = 0; i < mod.size(); i++)
                    {
                        rows[i].a0 = f.data(0) + i * N;
                        rows[i].b0 = pa.data() + i * N;
                        rows[i].q = &mod[i];
                    }
                    lc::ew(EW_SUB, rows, N, lc::groups_hint(context));
                    level.push_back(std::move(f));
                }
                // Balanced multiply tree: multiply pairs, relinearize, rescale, repeat.
                while (level.size() > 1)
                {
                    std::vector<Ciphertext> next;
                    for (size_t k = 0; k + 1 < level.size(); k += 2)
                    {
                        Ciphertext a = level[k];
                        a.resize(context, a.parms_id(), 3); // room for d0,d1,d2
                        cmul(a, level[k + 1], context); // in place -> a
                        a.scale() = level[k].scale() * level[k + 1].scale(); // CMul doubles scale
                        relinearize_upmem(a, rk, context); // -> size 2
                        rescale_upmem(a, context); // drop a level
                        next.push_back(std::move(a));
                    }
                    if (level.size() & 1)
                    {
                        /* no partner: switch the modulus, which keeps the scale, so that the levels stay aligned */
                        Evaluator(context).mod_switch_to_next_inplace(level.back());
                        next.push_back(std::move(level.back()));
                    }
                    level = std::move(next);
                }
                result = std::move(level[0]);
            }

        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
