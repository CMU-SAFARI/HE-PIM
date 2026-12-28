#include "seal/upmem/host/conv.h"
#include "seal/upmem/host/lc_layout.h"
#include <vector>

namespace seal { namespace upmem { namespace upmem_backend {
// kernels defined elsewhere in the backend
void rotate_upmem(Ciphertext &, int, const GaloisKeys &, const SEALContext &);
void rotate_hoisted_upmem(
    const Ciphertext &, const std::vector<int> &, const GaloisKeys &, const SEALContext &, std::vector<Ciphertext> &);
void pmult(Ciphertext &, const Plaintext, std::size_t, const SEALContext &, Ciphertext &, const size_t);
void reduce_sum(const std::vector<Ciphertext> &, const SEALContext &, Ciphertext &, const size_t);

void conv_upmem(
    const Ciphertext &ct, const std::vector<int> &steps, const std::vector<Plaintext> &diags, const GaloisKeys &gk,
    const SEALContext &context, Ciphertext &result)
{
    lc::hold_bad_ranks();
    if (lc::active(ct.poly_modulus_degree()))
    {
        // Split layout: rotate, then one DPU-resident multiply-accumulate over
        // all diagonals instead of a PMul round trip per diagonal.
        // every step rotates the same ciphertext, so its ModUp is shared (hoisting)
        std::vector<int> nz;
        for (int st : steps)
            if (st != 0)
                nz.push_back(st);
        std::vector<Ciphertext> hv;
        if (!nz.empty() && lc::use_hoist())
            rotate_hoisted_upmem(ct, nz, gk, context, hv);
        else
            for (int st : nz)
            {
                hv.push_back(ct);
                rotate_upmem(hv.back(), st, gk, context);
            }
        std::vector<Ciphertext> rot;
        size_t h = 0;
        for (int st : steps)
            rot.push_back(st == 0 ? ct : hv[h++]);
        std::vector<const Ciphertext *> rp;
        std::vector<std::vector<const uint64_t *>> dg(1);
        for (size_t k = 0; k < steps.size(); k++)
        {
            rp.push_back(&rot[k]);
            dg[0].push_back(diags[k].data());
        }
        std::vector<Ciphertext> out(1, ct);
        lc::bsgs_inner(rp, dg, out, context);
        result = std::move(out[0]);
        return;
    }
    std::vector<Ciphertext> terms;
    terms.reserve(steps.size());
    for (size_t k = 0; k < steps.size(); k++)
    {
        Ciphertext rot = ct; // HRot(ct, steps[k])
        if (steps[k] != 0)
            rotate_upmem(rot, steps[k], gk, context);
        Ciphertext unused;
        pmult(rot, diags[k], 0, context, unused, 1); // PMul by diagonal
        terms.push_back(std::move(rot));
    }
    reduce_sum(terms, context, result, 1); // aggregate
}
}}} // namespace seal::upmem::upmem_backend
