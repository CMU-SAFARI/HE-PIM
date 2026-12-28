#include "seal/upmem/host/relinearize.h"
#include "seal/upmem/host/bench.h"
#include "seal/upmem/host/automorph.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/util/ntt.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/uintarithsmallmod.h"
#include "seal/util/uintcore.h"
#include "seal/util/iterator.h"
#include "seal/galoiskeys.h"
#include <string>
#include <vector>
#include <algorithm>
#include <cstring>
#include <stdexcept>

using namespace seal::util;

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {

            // ModUp, the multiply-accumulate with the key, and ModDown run on the DPUs, and every key stays in
            // MRAM after its first use. The results are bit-identical to SEAL.

            static const NTTTables *key_tables(const SEALContext &context)
            {
                return context.key_context_data()->small_ntt_tables();
            }

            // ModDown on the DPUs: divide the rns accumulators by the special prime and add
            // the result into encrypted[0], encrypted[1].
            static void moddown_add_dpu(
                Ciphertext &encrypted, std::vector<uint64_t> &acc0, std::vector<uint64_t> &acc1,
                const SEALContext &context)
            {
                auto &kcd = *context.key_context_data();
                const size_t N = encrypted.poly_modulus_degree(), decomp = encrypted.coeff_modulus_size();
                const size_t ks = kcd.parms().coeff_modulus().size();
                const NTTTables *tabs = key_tables(context);
                auto modswitch = kcd.rns_tool()->inv_q_last_mod_q();
                std::vector<uint64_t *> last = { acc0.data() + decomp * N, acc1.data() + decomp * N };
                std::vector<std::vector<uint64_t *>> limbs(2), add(2);
                std::vector<const NTTTables *> tb(decomp);
                std::vector<uint64_t> inv(decomp);
                for (size_t i = 0; i < decomp; i++)
                {
                    tb[i] = &tabs[i];
                    inv[i] = modswitch[i].operand;
                    for (int c = 0; c < 2; c++)
                    {
                        limbs[c].push_back((c ? acc1 : acc0).data() + i * N);
                        add[c].push_back(encrypted.data(c) + i * N);
                    }
                }
                lc::divide_last(last, &tabs[ks - 1], limbs, tb, inv, &add, N, lc::groups_hint(context));
            }

            // ModUp on the DPUs: INTT of every digit, reduction of digit J modulo every
            // other key modulus I, and NTT under I (SEAL's key switching, one special prime).
            static void modup_dpu(
                const uint64_t *target, size_t decomp, size_t N, const SEALContext &context, std::vector<uint64_t> *M,
                lc::KsOperand *op)
            {
                auto &key_modulus = context.key_context_data()->parms().coeff_modulus();
                const size_t key_modulus_size = key_modulus.size(), rns = decomp + 1, hint = lc::groups_hint(context);
                const NTTTables *tabs = key_tables(context);
                auto ki = [&](size_t I) {
                    return I == decomp ? key_modulus_size - 1 : I;
                };
                /* INTT of every digit, read straight from target into the scratch buffer t */
                uint64_t *t = lc::scratch(lc::SCR_MODUP_T, decomp * N);
                std::vector<uint64_t *> pt(decomp);
                std::vector<const uint64_t *> ps(decomp);
                std::vector<const NTTTables *> tt(decomp);
                for (size_t J = 0; J < decomp; J++)
                {
                    pt[J] = t + J * N;
                    ps[J] = target + J * N;
                    tt[J] = &tabs[J];
                }
                lc::ntt(pt, tt, true, hint, &ps);
                /* the off-diagonal digits (I != J) */
                std::vector<size_t> xs;
                for (size_t x = 0; x < rns * decomp; x++)
                    if (x / decomp != x % decomp)
                        xs.push_back(x);
                const double a0 = bench_now();
                uint64_t *R = lc::scratch(lc::SCR_MODUP_R, xs.size() * N); /* slot m: digit J of output modulus I */
                lc::stats().rearr_buf_ms += bench_now() - a0;
                /* reduce digit J mod q_I where q_J > q_I: the kernel reads digit J from t and writes slot m,
                   two digits of one output modulus per row; the other slots are never filled on the host,
                   because the NTT below reads their digit from t directly (no host replicas) */
                std::vector<char> reduced(xs.size(), 0);
                std::vector<lc::Row> rows;
                for (size_t I = 0; I < rns; I++)
                {
                    const Modulus &qI = key_modulus[ki(I)];
                    lc::Row w;
                    for (size_t m = 0; m < xs.size(); m++)
                    {
                        if (xs[m] / decomp != I || key_modulus[xs[m] % decomp].value() <= qI.value())
                            continue;
                        reduced[m] = 1;
                        uint64_t *digit = t + (xs[m] % decomp) * N;
                        if (!w.a0)
                        {
                            w.a0 = digit;
                            w.d0 = R + m * N;
                            w.q = &qI;
                            w.s = 1;
                        }
                        else
                        {
                            w.a1 = digit;
                            w.d1 = R + m * N;
                            rows.push_back(w);
                            w = lc::Row();
                        }
                    }
                    if (w.a0)
                        rows.push_back(w);
                }
                lc::ew(EW_SMUL, rows, N, hint);
                std::vector<uint64_t *> pr(xs.size());
                std::vector<const uint64_t *> src(xs.size());
                std::vector<const NTTTables *> tr(xs.size());
                for (size_t m = 0; m < xs.size(); m++)
                {
                    pr[m] = R + m * N;
                    src[m] = reduced[m] ? R + m * N : t + (xs[m] % decomp) * N;
                    tr[m] = &tabs[ki(xs[m] / decomp)];
                }
                {
                    /* the digit copies reach the DPUs of their output modulus here (those
                       reduced first already went through the reduction kernel) */
                    lc::InCatScope ic(lc::CAT_CROSS);
                    lc::ntt(pr, tr, false, hint, &src);
                }
                std::vector<long> pos(rns * decomp, -1);
                for (size_t m = 0; m < xs.size(); m++)
                    pos[xs[m]] = (long)m;
                const double p0 = bench_now();
#pragma omp parallel for
                for (size_t x = 0; x < rns * decomp; x++)
                {
                    const uint64_t *sp = pos[x] < 0 ? target + (x % decomp) * N : R + (size_t)pos[x] * N;
                    if (M)
                        std::memcpy(M->data() + x * N, sp, N * 8);
                    if (op)
                        op->scatter(x / decomp, x % decomp, sp);
                }
                lc::stats().rearr_stage_ms += bench_now() - p0; /* key-switching operand packing */
            }

            // Ciphertext additions of the rotation sums
            static void add_rows(std::vector<lc::Row> &rows, size_t N, const SEALContext &context)
            {
                if (!rows.empty())
                    lc::ew(EW_ADD, rows, N, lc::groups_hint(context));
            }

            static void ks_moduli(
                size_t decomp, const SEALContext &context, std::vector<size_t> &kidx, std::vector<Modulus> &qs)
            {
                auto &key_modulus = context.key_context_data()->parms().coeff_modulus();
                const size_t rns = decomp + 1;
                kidx.resize(rns);
                qs.resize(rns);
                for (size_t I = 0; I < rns; I++)
                {
                    kidx[I] = (I == decomp) ? key_modulus.size() - 1 : I;
                    qs[I] = key_modulus[kidx[I]];
                }
            }

            // Switches `target` (decomp limbs, NTT form) with key_vector and adds the two results into
            // encrypted[0] and encrypted[1].
            static void switch_key_upmem(
                Ciphertext &encrypted, const uint64_t *target, const std::vector<PublicKey> &key_vector,
                const SEALContext &context)
            {
                lc::prepare(encrypted.poly_modulus_degree());
                const size_t N = encrypted.poly_modulus_degree(), decomp = encrypted.coeff_modulus_size(),
                             rns = decomp + 1;
                lc::KsOperand op(rns, decomp, N, lc::groups_hint(context));
                modup_dpu(target, decomp, N, context, nullptr, &op);
                std::vector<size_t> kidx;
                std::vector<Modulus> qs;
                ks_moduli(decomp, context, kidx, qs);
                static std::vector<uint64_t> acc0, acc1; /* reused across calls; ksmul writes every limb */
                acc0.resize(rns * N);
                acc1.resize(rns * N);
                lc::ksmul(op, key_vector, kidx, qs, acc0.data(), acc1.data(), lc::groups_hint(context));
                moddown_add_dpu(encrypted, acc0, acc1, context);
            }

            void relinearize_upmem(Ciphertext &encrypted, const RelinKeys &relin_keys, const SEALContext &context)
            {
                switch_key_upmem(encrypted, encrypted.data(2), relin_keys.data()[0], context);
                encrypted.resize(context, encrypted.parms_id(), 2);
            }

            // Galois permutation table of SEAL's NTT-domain automorphism for `step`
            static std::vector<uint32_t> galois_table(int step, size_t N, const SEALContext &context)
            {
                int logN = 0;
                while ((size_t(1) << logN) < N)
                    logN++;
                uint32_t elt = context.key_context_data()->galois_tool()->get_elt_from_step(step);
                std::vector<uint32_t> T(N);
                for (size_t i = N; i < (N << 1); i++)
                {
                    uint32_t r = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
                    uint64_t ir = (((uint64_t)elt * (uint64_t)r) >> 1) & (uint64_t)(N - 1);
                    T[i - N] = reverse_bits<uint32_t>((uint32_t)ir, logN);
                }
                return T;
            }

            // The Galois key of `step`
            static const std::vector<PublicKey> &galois_key(
                int step, const GaloisKeys &keys, const SEALContext &context)
            {
                const uint32_t elt = context.key_context_data()->galois_tool()->get_elt_from_step(step);
                if (!keys.has_key(elt))
                    throw std::invalid_argument("no Galois key for rotation step " + std::to_string(step));
                return keys.key(elt);
            }

            // HRot: automorphism on both components + key-switch of the rotated c1.
            void rotate_upmem(
                Ciphertext &encrypted, int step, const GaloisKeys &galois_keys, const SEALContext &context)
            {
                if (step == 0)
                    return;
                const size_t N = encrypted.poly_modulus_degree(), L = encrypted.coeff_modulus_size();
                const std::vector<PublicKey> &key = galois_key(step, galois_keys, context);
                const std::vector<uint32_t> T = galois_table(step, N, context);

                // auto(c0) -> c0p, auto(c1) -> c1p (per-limb permutation in NTT form)
                std::vector<uint64_t> c0p((size_t)L * N), c1p((size_t)L * N);
                double p0 = bench_now();
                automorph(encrypted.data(0), c0p.data(), T.data(), N, L);
                automorph(encrypted.data(1), c1p.data(), T.data(), N, L);
                lc::stats().perm_ms += bench_now() - p0;
                lc::stats().perm_bytes += 2 * (uint64_t)L * N * 8;

                // encrypted[0] = auto(c0); encrypted[1] = 0
                std::copy(c0p.begin(), c0p.end(), encrypted.data(0));
                std::fill(encrypted.data(1), encrypted.data(1) + (size_t)L * N, uint64_t(0));

                // key-switch auto(c1) with the galois key, adding into encrypted[0],[1]
                switch_key_upmem(encrypted, c1p.data(), key, context);
            }

            void rotate_sum_upmem(
                const std::vector<Ciphertext> &x, const std::vector<int> &steps, const GaloisKeys &gk,
                const SEALContext &context, Ciphertext &out)
            {
                if (x.empty() || x.size() != steps.size())
                    throw std::invalid_argument("rotate_sum: needs one step per ciphertext");
                lc::prepare(x[0].poly_modulus_degree());
                const size_t N = x[0].poly_modulus_degree(), decomp = x[0].coeff_modulus_size(), rns = decomp + 1;
                auto &q = context.get_context_data(x[0].parms_id())->parms().coeff_modulus();
                if (!lc::use_defer())
                { /* one rotation and one ModDown each */
                    out = x[0];
                    std::fill(out.data(0), out.data(0) + 2 * decomp * N, uint64_t(0));
                    for (size_t j = 0; j < x.size(); j++)
                    {
                        Ciphertext r = x[j];
                        if (steps[j] != 0)
                            rotate_upmem(r, steps[j], gk, context);
                        for (size_t l = 0; l < decomp; l++)
                            for (int c = 0; c < 2; c++)
                                add_poly_coeffmod(
                                    ConstCoeffIter(out.data(c) + l * N), ConstCoeffIter(r.data(c) + l * N), N, q[l],
                                    CoeffIter(out.data(c) + l * N));
                    }
                    return;
                }
                out = x[0];
                std::fill(out.data(0), out.data(0) + 2 * decomp * N, uint64_t(0));
                std::vector<size_t> kidx;
                std::vector<Modulus> qs;
                ks_moduli(decomp, context, kidx, qs);
                std::vector<uint64_t> acc0(rns * N, 0), acc1(rns * N, 0), a0(rns * N), a1(rns * N), c0p(decomp * N),
                    c1p(decomp * N);
                bool any = false;
                for (size_t j = 0; j < x.size(); j++)
                {
                    if (steps[j] == 0)
                    {
                        std::vector<lc::Row> rows(decomp);
                        for (size_t l = 0; l < decomp; l++)
                        {
                            rows[l].a0 = out.data(0) + l * N;
                            rows[l].a1 = out.data(1) + l * N;
                            rows[l].q = &q[l];
                            rows[l].b0 = x[j].data(0) + l * N;
                            rows[l].b1 = x[j].data(1) + l * N;
                        }
                        add_rows(rows, N, context);
                        continue;
                    }
                    const std::vector<uint32_t> T = galois_table(steps[j], N, context);
                    /* permuted c0 is added into the sum; permuted c1 is key-switched */
                    double p0 = bench_now();
#pragma omp parallel for
                    for (size_t l = 0; l < decomp; l++)
                    {
                        const uint64_t *s0 = x[j].data(0) + l * N, *s1 = x[j].data(1) + l * N;
                        uint64_t *d0 = c0p.data() + l * N, *d1 = c1p.data() + l * N;
                        for (size_t n = 0; n < N; n++)
                        {
                            d0[n] = s0[T[n]];
                            d1[n] = s1[T[n]];
                        }
                    }
                    lc::stats().perm_ms += bench_now() - p0;
                    lc::stats().rearr_intra_ms += bench_now() - p0;
                    lc::stats().perm_bytes += 2 * (uint64_t)decomp * N * 8;
                    {
                        std::vector<lc::Row> rows(decomp);
                        for (size_t l = 0; l < decomp; l++)
                        {
                            rows[l].a0 = out.data(0) + l * N;
                            rows[l].q = &q[l];
                            rows[l].b0 = c0p.data() + l * N;
                        }
                        add_rows(rows, N, context);
                    }
                    lc::KsOperand op(rns, decomp, N, lc::groups_hint(context));
                    modup_dpu(c1p.data(), decomp, N, context, nullptr, &op);
                    lc::ksmul(
                        op, galois_key(steps[j], gk, context), kidx, qs, a0.data(), a1.data(),
                        lc::groups_hint(context));
                    if (!any)
                    {
                        acc0.swap(a0);
                        acc1.swap(a1);
                    } /* first term: no addition needed */
                    else
                    {
                        std::vector<lc::Row> rows(rns);
                        for (size_t I = 0; I < rns; I++)
                        {
                            rows[I].a0 = acc0.data() + I * N;
                            rows[I].a1 = acc1.data() + I * N;
                            rows[I].q = &qs[I];
                            rows[I].b0 = a0.data() + I * N;
                            rows[I].b1 = a1.data() + I * N;
                        }
                        add_rows(rows, N, context);
                    }
                    any = true;
                }
                if (any)
                    moddown_add_dpu(out, acc0, acc1, context); /* one ModDown for the whole sum */
                out.is_ntt_form() = true;
            }

            // Hoisted rotations: all steps share one ModUp of c1. Each rotation then permutes the raised digits in NTT
            // form, multiplies them by its Galois key, and runs one ModDown.
            void rotate_hoisted_upmem(
                const Ciphertext &ct, const std::vector<int> &steps, const GaloisKeys &gk, const SEALContext &context,
                std::vector<Ciphertext> &results)
            {
                lc::prepare(ct.poly_modulus_degree());
                const size_t N = ct.poly_modulus_degree(), decomp = ct.coeff_modulus_size(), rns = decomp + 1;
                std::vector<uint64_t> M((size_t)rns * decomp * N);
                modup_dpu(ct.data(1), decomp, N, context, &M, nullptr); // shared ModUp, once
                std::vector<size_t> kidx;
                std::vector<Modulus> qs;
                ks_moduli(decomp, context, kidx, qs);
                for (int step : steps)
                {
                    if (step == 0)
                    {
                        results.push_back(ct);
                        continue;
                    }
                    const std::vector<uint32_t> T = galois_table(step, N, context);
                    Ciphertext res = ct;
                    double p0 = bench_now();
#pragma omp parallel for
                    for (size_t l = 0; l < decomp; l++)
                        for (size_t n = 0; n < N; n++)
                            res.data(0)[l * N + n] = ct.data(0)[l * N + T[n]];
                    std::fill(res.data(1), res.data(1) + decomp * N, uint64_t(0));
                    lc::KsOperand op(rns, decomp, N, lc::groups_hint(context));
#pragma omp parallel for
                    for (size_t x = 0; x < rns * decomp; x++)
                    {
                        std::vector<uint64_t> tmp(N);
                        const uint64_t *src = M.data() + x * N;
                        for (size_t n = 0; n < N; n++)
                            tmp[n] = src[T[n]];
                        op.scatter(x / decomp, x % decomp, tmp.data());
                    }
                    lc::stats().perm_ms += bench_now() - p0;
                    lc::stats().rearr_intra_ms += bench_now() - p0;
                    lc::stats().perm_bytes += (uint64_t)(decomp + rns * decomp) * N * 8;
                    static std::vector<uint64_t> acc0, acc1; /* reused across steps; ksmul writes every limb */
                    acc0.resize(rns * N);
                    acc1.resize(rns * N);
                    lc::ksmul(
                        op, galois_key(step, gk, context), kidx, qs, acc0.data(), acc1.data(),
                        lc::groups_hint(context));
                    moddown_add_dpu(res, acc0, acc1, context);
                    res.is_ntt_form() = true;
                    results.push_back(std::move(res));
                }
            }

        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
