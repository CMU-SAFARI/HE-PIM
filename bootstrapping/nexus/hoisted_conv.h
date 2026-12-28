/* BSGS Conv and linear layers with hoisting on one CPU core, on top of Microsoft SEAL 4.1.2.

   SEAL has no hoisted rotation. This header builds one from SEAL's NTT, Galois, and modular
   arithmetic, with the key-switching algorithm of Evaluator::switch_key_inplace (one digit per
   limb, one special prime P). It is the algorithm of the PIM backend and of the hoisted Conv of the
   GPU baseline:
     baby steps   one ModUp shared by all rotations, then a key multiplication and a ModDown each
     inner sums   one fused multiply-accumulate per giant step, with one reduction per sum
     giant steps  a ModUp and a key multiplication each, summed in basis PQ, and one ModDown
   The loops are ordered for the caches of a CPU. Each ModUp produces the digits of one key modulus
   at a time, and all keys use them before the next modulus. */
#pragma once
#include "seal/seal.h"
#include "seal/util/galois.h"
#include "seal/util/ntt.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/rns.h"
#include "seal/util/uintarithsmallmod.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace hoisted
{
    using namespace seal;
    using namespace seal::util;
    using u64 = std::uint64_t;
    using u128 = unsigned __int128;

    /* milliseconds of each part of the last call */
    struct Steps
    {
        double modup = 0, baby = 0, inner = 0, giant = 0, moddown = 0;
    };

    inline double ms()
    {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    /* Replace the key of every step by its permutation under the inverse rotation (restore = true undoes
       this). A rotation then multiplies the digits of ModUp as they are and permutes only its two output
       polynomials. While the keys are permuted, Evaluator::rotate_vector gives wrong results. */
    inline void permute_keys(
        const SEALContext &ctx, GaloisKeys &gk, const std::vector<int> &steps, bool restore = false)
    {
        auto &kd = *ctx.key_context_data();
        const std::size_t N = kd.parms().poly_modulus_degree(), K = kd.parms().coeff_modulus().size();
        std::vector<u64> t(N);
        std::set<std::uint32_t> elts;
        for (int s : steps)
            if (s)
                elts.insert(kd.galois_tool()->get_elt_from_step(s));
        for (std::uint32_t elt : elts)
        {
            std::uint32_t by = elt; /* the inverse of elt mod 2N, by Newton iteration */
            for (int i = 0; i < 5; i++)
                by *= 2 - elt * by;
            by = restore ? elt : by & (std::uint32_t)(2 * N - 1);
            for (PublicKey &digit : gk.data()[GaloisKeys::get_index(elt)])
                for (std::size_t p = 0; p < 2; p++)
                    for (std::size_t I = 0; I < K; I++)
                    {
                        u64 *k = digit.data().data(p) + I * N;
                        kd.galois_tool()->apply_galois_ntt(ConstCoeffIter(k), by, CoeffIter(t.data()));
                        std::copy(t.begin(), t.end(), k);
                    }
        }
    }

    /* diag[j][i] multiplies the rotation by giant[j] + baby[i]. A null pointer is a zero diagonal. */
    using Diagonals = std::vector<std::vector<const Plaintext *>>;

    class Conv
    {
    public:
        Conv(const SEALContext &ctx, const Ciphertext &ct, const GaloisKeys &gk)
            : ct_(ct), gk_(gk), kd_(*ctx.key_context_data()), gt_(*kd_.galois_tool()), qk_(kd_.parms().coeff_modulus()),
              ntt_(kd_.small_ntt_tables()), N_(ct.poly_modulus_degree()), L_(ct.coeff_modulus_size()), ctx_(ctx)
        {
            if (ct.size() != 2 || !ct.is_ntt_form())
                throw std::invalid_argument("hoisted::Conv: need two polynomials in NTT form");
            if (L_ >= 64)
                throw std::invalid_argument("hoisted::Conv: 128-bit accumulators hold at most 63 digits");
        }

        /* out = sum over d < T of diag[d] * rot(ct, d), with baby steps i < t1 and giant steps j t1 */
        void operator()(const std::vector<const Plaintext *> &diag, int t1, Ciphertext &out)
        {
            const int T = (int)diag.size();
            std::vector<int> baby(t1), giant;
            std::iota(baby.begin(), baby.end(), 0);
            Diagonals d;
            for (int g = 0; g < T; g += t1)
            {
                giant.push_back(g);
                d.emplace_back(diag.begin() + g, diag.begin() + std::min(g + t1, T));
            }
            std::vector<Ciphertext> outs;
            (*this)(baby, giant, { d }, outs);
            out = std::move(outs[0]);
        }

        /* outs[m] = sum over j and i of rot(maps[m][j][i] * rot(ct, baby[i]), giant[j]). All maps share the
           baby steps. The keys of all nonzero steps must be permuted by permute_keys. Every diagonal is in
           NTT form at the level of ct, and all have the same scale. */
        void operator()(
            const std::vector<int> &baby, const std::vector<int> &giant, const std::vector<Diagonals> &maps,
            std::vector<Ciphertext> &outs)
        {
            const std::size_t nb = baby.size();
            if (nb > 256)
                throw std::invalid_argument("hoisted::Conv: 128-bit accumulators hold at most 256 products");
            const std::size_t R = L_ + 1, poly = L_ * N_, ext = R * N_;
            auto pool = MemoryManager::GetPool(); /* keeps its memory between runs, as in SEAL's operations */
            auto digits = allocate_uint(poly, pool), coeff = allocate_uint(poly, pool), tmp = allocate_uint(N_, pool);
            auto rotated = allocate_uint(nb * 2 * ext, pool), inner = allocate_uint(2 * poly, pool);
            auto ks = allocate_uint(2 * N_, pool), acc = allocate_uint(2 * ext, pool);
            std::vector<const u64 *> a, b0, b1;
            steps = Steps();

            /* baby steps: polynomial p of rot(ct, baby[i]) starts at (2 i + p) R N */
            auto at = [&](std::size_t i, std::size_t p) {
                return rotated.get() + (2 * i + p) * ext;
            };
            double t = ms();
            if (std::any_of(baby.begin(), baby.end(), [](int s) { return s != 0; }))
            {
                to_coeff(ct_.data(1), coeff.get());
                for (std::size_t r = 0; r < R; r++)
                {
                    modup(ct_.data(1), coeff.get(), r, digits.get(), a);
                    lap(steps.modup, t);
                    for (std::size_t i = 0; i < nb; i++)
                    {
                        if (!baby[i])
                            continue;
                        key(baby[i], r, b0, b1);
                        mul_acc(a, b0, b1, modulus(r), at(i, 0) + r * N_, at(i, 1) + r * N_);
                    }
                    lap(steps.baby, t);
                }
            }
            for (std::size_t i = 0; i < nb; i++)
            {
                if (!baby[i])
                    continue;
                const std::uint32_t elt = gt_.get_elt_from_step(baby[i]);
                for (std::size_t p = 0; p < 2; p++)
                {
                    moddown(at(i, p), tmp.get());
                    for (std::size_t l = 0; l < L_; l++)
                    {
                        u64 *x = at(i, p) + l * N_;
                        if (p == 0)
                            add_poly_coeffmod(
                                ConstCoeffIter(x), ConstCoeffIter(ct_.data(0) + l * N_), N_, qk_[l], CoeffIter(x));
                        gt_.apply_galois_ntt(ConstCoeffIter(x), elt, CoeffIter(tmp.get()));
                        std::copy(tmp.get(), tmp.get() + N_, x);
                    }
                }
            }
            lap(steps.baby, t);

            outs.clear();
            for (const Diagonals &diag : maps)
            {
                Ciphertext y(ctx_, ct_.parms_id());
                y.resize(2);
                y.is_ntt_form() = true;
                std::fill(y.data(), y.data() + 2 * poly, 0);
                std::fill(acc.get(), acc.get() + 2 * ext, 0);
                bool summed = false; /* does acc hold a giant step? */
                for (std::size_t j = 0; j < giant.size(); j++)
                {
                    /* inner sum of giant step j */
                    bool any = false;
                    for (std::size_t l = 0; l < L_; l++)
                    {
                        a.clear();
                        b0.clear();
                        b1.clear();
                        for (std::size_t i = 0; i < diag[j].size(); i++)
                        {
                            const Plaintext *d = diag[j][i];
                            if (!d)
                                continue;
                            y.scale() = ct_.scale() * d->scale();
                            any = true;
                            a.push_back(d->data() + l * N_);
                            b0.push_back((baby[i] ? at(i, 0) : ct_.data(0)) + l * N_);
                            b1.push_back((baby[i] ? at(i, 1) : ct_.data(1)) + l * N_);
                        }
                        mul_acc(a, b0, b1, qk_[l], inner.get() + l * N_, inner.get() + poly + l * N_);
                    }
                    lap(steps.inner, t);
                    if (!any)
                        continue;
                    if (!giant[j])
                    {
                        for (std::size_t p = 0; p < 2; p++)
                            add_to(y.data(p), inner.get() + p * poly);
                        lap(steps.inner, t);
                        continue;
                    }
                    /* giant step j: key switching without its ModDown, summed in basis PQ */
                    const std::uint32_t elt = gt_.get_elt_from_step(giant[j]);
                    const u64 *c1 = inner.get() + poly;
                    summed = true;
                    to_coeff(c1, coeff.get());
                    for (std::size_t r = 0; r < R; r++)
                    {
                        modup(c1, coeff.get(), r, digits.get(), a);
                        key(giant[j], r, b0, b1);
                        mul_acc(a, b0, b1, modulus(r), ks.get(), ks.get() + N_);
                        for (std::size_t p = 0; p < 2; p++)
                            add_rotated(ks.get() + p * N_, elt, modulus(r), acc.get() + p * ext + r * N_, tmp.get());
                    }
                    for (std::size_t l = 0; l < L_; l++)
                        add_rotated(inner.get() + l * N_, elt, qk_[l], y.data(0) + l * N_, tmp.get());
                    lap(steps.giant, t);
                }
                if (summed)
                    for (std::size_t p = 0; p < 2; p++)
                    {
                        moddown(acc.get() + p * ext, tmp.get());
                        add_to(y.data(p), acc.get() + p * ext);
                    }
                lap(steps.moddown, t);
                outs.push_back(std::move(y));
            }
        }

        Steps steps;

    private:
        static void lap(double &sum, double &t)
        {
            const double n = ms();
            sum += n - t;
            t = n;
        }

        /* limb r of basis PQ: the L data primes, then the special prime, which is the last key modulus */
        std::size_t key_index(std::size_t r) const
        {
            return r < L_ ? r : qk_.size() - 1;
        }

        const Modulus &modulus(std::size_t r) const
        {
            return qk_[key_index(r)];
        }

        void key(int step, std::size_t r, std::vector<const u64 *> &k0, std::vector<const u64 *> &k1) const
        {
            auto &kv = gk_.data()[GaloisKeys::get_index(gt_.get_elt_from_step(step))];
            if (kv.empty())
                throw std::invalid_argument("hoisted::Conv: missing Galois key");
            k0.clear();
            k1.clear();
            for (std::size_t J = 0; J < L_; J++)
            {
                k0.push_back(kv[J].data().data(0) + key_index(r) * N_);
                k1.push_back(kv[J].data().data(1) + key_index(r) * N_);
            }
        }

        void to_coeff(const u64 *x, u64 *y) const
        {
            std::copy(x, x + L_ * N_, y);
            for (std::size_t l = 0; l < L_; l++)
                inverse_ntt_negacyclic_harvey(CoeffIter(y + l * N_), ntt_[l]);
        }

        /* the L digits of x at limb r of basis PQ, in [0, 4q). coeff is x in coefficient form. */
        void modup(const u64 *x, const u64 *coeff, std::size_t r, u64 *buf, std::vector<const u64 *> &digits) const
        {
            const Modulus &q = modulus(r);
            digits.clear();
            for (std::size_t J = 0; J < L_; J++)
            {
                if (J == r)
                {
                    digits.push_back(x + J * N_);
                    continue;
                }
                const u64 *s = coeff + J * N_;
                u64 *d = buf + J * N_;
                if (qk_[J].value() <= q.value())
                    std::copy(s, s + N_, d);
                else
                    modulo_poly_coeffs(ConstCoeffIter(s), N_, q, CoeffIter(d));
                ntt_negacyclic_harvey_lazy(CoeffIter(d), ntt_[key_index(r)]);
                digits.push_back(d);
            }
        }

        /* o0 = sum of a[i] * b0[i] and o1 = sum of a[i] * b1[i], coefficient by coefficient mod q. The
           128-bit sums cannot overflow: 63 products of a digit below 2^62 and a key below 2^60, or 256
           products of two residues below 2^60. */
        void mul_acc(
            const std::vector<const u64 *> &a, const std::vector<const u64 *> &b0, const std::vector<const u64 *> &b1,
            const Modulus &q, u64 *o0, u64 *o1) const
        {
            constexpr std::size_t B = 512; /* the accumulators and one block of the operands fit in L1 */
            u128 s0[B], s1[B];
            for (std::size_t n0 = 0; n0 < N_; n0 += B)
            {
                const std::size_t len = std::min(B, N_ - n0);
                std::fill(s0, s0 + B, 0);
                std::fill(s1, s1 + B, 0);
                for (std::size_t i = 0; i < a.size(); i++)
                {
                    const u64 *x = a[i] + n0, *y0 = b0[i] + n0, *y1 = b1[i] + n0;
                    for (std::size_t n = 0; n < len; n++)
                    {
                        s0[n] += (u128)x[n] * y0[n];
                        s1[n] += (u128)x[n] * y1[n];
                    }
                }
                for (std::size_t n = 0; n < len; n++)
                {
                    const unsigned long long w0[2]{ (u64)s0[n], (u64)(s0[n] >> 64) },
                        w1[2]{ (u64)s1[n], (u64)(s1[n] >> 64) };
                    o0[n0 + n] = barrett_reduce_128(w0, q);
                    o1[n0 + n] = barrett_reduce_128(w1, q);
                }
            }
        }

        /* y += x for one polynomial of L limbs */
        void add_to(u64 *y, const u64 *x) const
        {
            for (std::size_t l = 0; l < L_; l++)
                add_poly_coeffmod(
                    ConstCoeffIter(y + l * N_), ConstCoeffIter(x + l * N_), N_, qk_[l], CoeffIter(y + l * N_));
        }

        /* y += rot(x) mod q */
        void add_rotated(const u64 *x, std::uint32_t elt, const Modulus &q, u64 *y, u64 *tmp) const
        {
            gt_.apply_galois_ntt(ConstCoeffIter(x), elt, CoeffIter(tmp));
            add_poly_coeffmod(ConstCoeffIter(y), ConstCoeffIter(tmp), N_, q, CoeffIter(y));
        }

        /* x = round(x / P) for one polynomial in basis PQ, as in Evaluator::switch_key_inplace */
        void moddown(u64 *x, u64 *tmp) const
        {
            const std::size_t K = qk_.size() - 1;
            const Modulus &P = qk_[K];
            const u64 half = P.value() >> 1;
            auto inv = kd_.rns_tool()->inv_q_last_mod_q();
            u64 *last = x + L_ * N_;
            inverse_ntt_negacyclic_harvey_lazy(CoeffIter(last), ntt_[K]);
            for (std::size_t n = 0; n < N_; n++)
                last[n] = barrett_reduce_64(last[n] + half, P);
            for (std::size_t l = 0; l < L_; l++)
            {
                const Modulus &q = qk_[l];
                if (P.value() > q.value())
                    modulo_poly_coeffs(ConstCoeffIter(last), N_, q, CoeffIter(tmp));
                else
                    std::copy(last, last + N_, tmp);
                const u64 fix = q.value() - barrett_reduce_64(half, q), q4 = q.value() << 2;
                for (std::size_t n = 0; n < N_; n++)
                    tmp[n] += fix;
                ntt_negacyclic_harvey_lazy(CoeffIter(tmp), ntt_[l]);
                u64 *y = x + l * N_;
                for (std::size_t n = 0; n < N_; n++)
                    y[n] += q4 - tmp[n];
                multiply_poly_scalar_coeffmod(ConstCoeffIter(y), N_, inv[l], q, CoeffIter(y));
            }
        }

        const Ciphertext &ct_;
        const GaloisKeys &gk_;
        const SEALContext::ContextData &kd_;
        const GaloisTool &gt_;
        const std::vector<Modulus> &qk_;
        const NTTTables *ntt_;
        const std::size_t N_, L_;
        const SEALContext &ctx_;
    };
} // namespace hoisted
