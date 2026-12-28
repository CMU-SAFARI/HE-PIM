#include "seal/upmem/host/evalmod.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/util/ntt.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/uintarithsmallmod.h"
#include "seal/util/iterator.h"
#include "seal/ckks.h"
#include <vector>
#include <algorithm>
using namespace seal::util;

namespace seal { namespace upmem { namespace upmem_backend {

// PIM kernels defined elsewhere in the backend
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);

// CKKS rescale to next level (mirrors SEAL's divide_and_round_q_last_ntt_inplace).
void rescale_upmem(Ciphertext &ct, const SEALContext &context)
{
    auto &cd = *context.get_context_data(ct.parms_id());
    auto &parms = cd.parms();
    const size_t N = parms.poly_modulus_degree();
    const size_t L = parms.coeff_modulus().size();
    auto &modulus = parms.coeff_modulus();
    auto ntt = iter(cd.small_ntt_tables());
    auto inv_q_last = cd.rns_tool()->inv_q_last_mod_q();
    const Modulus &last = modulus[L - 1];
    uint64_t half = last.value() >> 1;
    const size_t size = ct.size();

    lc::hold_bad_ranks();
    if (lc::active(N) && !lc::host_assist())
    {
        /* on the DPUs */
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
    }
    else
        for (size_t c = 0; c < size; c++)
        {
            uint64_t *comp = ct.data(c);
            uint64_t *last_in = comp + (L - 1) * N;
            inverse_ntt_negacyclic_harvey(CoeffIter(last_in), ntt[L - 1]);
            add_poly_scalar_coeffmod(CoeffIter(last_in), N, half, last, CoeffIter(last_in));
        // limbs are independent: spread them over the host cores
#pragma omp parallel for
            for (size_t i = 0; i < L - 1; i++)
            {
                std::vector<uint64_t> temp(N);
                const Modulus &qi = modulus[i];
                if (qi.value() < last.value())
                    modulo_poly_coeffs(ConstCoeffIter(last_in), N, qi, CoeffIter(temp.data()));
                else
                    std::copy(last_in, last_in + N, temp.data());
                uint64_t neg_half = qi.value() - barrett_reduce_64(half, qi);
                for (size_t n = 0; n < N; n++)
                    temp[n] += neg_half;
                ntt_negacyclic_harvey_lazy(CoeffIter(temp.data()), ntt[i]);
                uint64_t qi_lazy = qi.value() << 2;
                uint64_t *ci = comp + i * N;
                for (size_t n = 0; n < N; n++)
                    ci[n] += qi_lazy - temp[n];
                multiply_poly_scalar_coeffmod(ConstCoeffIter(ci), N, inv_q_last[i], qi, CoeffIter(ci));
            }
        }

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
    Ciphertext x, const std::vector<double> &roots, double scale, const RelinKeys &rk, const SEALContext &context,
    Ciphertext &result)
{
    // Build the leaf factors (x - root_k) via SEAL sub_plain (cheap element-wise).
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
        if (lc::active(N) && !lc::host_assist())
        {
            std::vector<lc::Row> rows(mod.size());
            for (size_t i = 0; i < mod.size(); i++)
            {
                rows[i].a0 = f.data(0) + i * N;
                rows[i].b0 = pa.data() + i * N;
                rows[i].q = &mod[i];
            }
            lc::ew(EW_SUB, rows, N, lc::groups_hint(context));
        }
        else
            for (size_t i = 0; i < mod.size(); i++)
                sub_poly_coeffmod(
                    ConstCoeffIter(f.data(0) + i * N), ConstCoeffIter(pa.data() + i * N), N, mod[i],
                    CoeffIter(f.data(0) + i * N));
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
            Ciphertext unused;
            upmem_ckks_multiply_3poly(a, level[k + 1], context, unused, 1); // in place -> a
            a.scale() = level[k].scale() * level[k + 1].scale(); // CMul doubles scale
            relinearize_upmem(a, rk, context); // -> size 2
            rescale_upmem(a, context); // drop a level
            next.push_back(std::move(a));
        }
        if (level.size() & 1)
        {
            rescale_upmem(level.back(), context); // keep levels aligned
            next.push_back(std::move(level.back()));
        }
        level = std::move(next);
    }
    result = std::move(level[0]);
}

}}} // namespace seal::upmem::upmem_backend
