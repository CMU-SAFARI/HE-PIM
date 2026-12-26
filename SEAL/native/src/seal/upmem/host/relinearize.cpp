#include "seal/upmem/host/relinearize.h"
#include "seal/upmem/host/bench.h"
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/support/ksmul_context.h"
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

using namespace seal::util;

namespace seal { namespace upmem { namespace upmem_backend {

void rotate_upmem(Ciphertext &encrypted, int step, const GaloisKeys &galois_keys, const SEALContext &context);

// automorphism kernel (defined in automorphism.cpp)
void automorph(const uint64_t *in, uint64_t *out, const uint32_t *T, size_t N, size_t L);

// Batched key-switch multiply-accumulate: one DPU per output modulus (rns
// DPUs) in a single launch. op/K0/K1 are contiguous [rns][L*N] arrays;
// acc0/acc1 are filled [rns][N]. This scales the dominant key-switch multiply
// across the DPUs instead of rns sequential 1-DPU launches.
static void ksmul_dpu_batch(
    const uint64_t *op, const uint64_t *K0, const uint64_t *K1, const std::vector<Modulus> &qs, size_t L, size_t N,
    uint64_t *acc0, uint64_t *acc1)
{
    std::string binary = std::string(UPMEM_BINARY_DIR) + "/upmem_ksmul";
    const size_t D = qs.size();
    struct dpu_set_t set, dpu;
    DPU_ASSERT(dpu_alloc(D, NULL, &set));
    DPU_ASSERT(dpu_load(set, binary.c_str(), NULL));

    double _t0 = bench_now();
    std::vector<ksmul_context> ctx(D);
    for (size_t I = 0; I < D; I++)
    {
        ctx[I].N = (uint32_t)N;
        ctx[I].L = (uint32_t)L;
        ctx[I].modulus = qs[I].value();
        auto cr = qs[I].const_ratio();
        ctx[I].const_ratio[0] = cr[0];
        ctx[I].const_ratio[1] = cr[1];
        ctx[I].const_ratio[2] = cr[2];
    }
    const uint64_t B = (uint64_t)L * N * sizeof(uint64_t);
    uint32_t idx = 0;
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, &ctx[idx]));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, "KSMUL_CONTEXT", 0, sizeof(ctx[0]), DPU_XFER_DEFAULT));
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, const_cast<uint64_t *>(op) + (uint64_t)idx * L * N));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, B, DPU_XFER_DEFAULT));
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, const_cast<uint64_t *>(K0) + (uint64_t)idx * L * N));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, B, B, DPU_XFER_DEFAULT));
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, const_cast<uint64_t *>(K1) + (uint64_t)idx * L * N));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 2 * B, B, DPU_XFER_DEFAULT));
    double _t1 = bench_now();
    g_xfer_ms += _t1 - _t0;
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
    double _t2 = bench_now();
    g_dpu_ms += _t2 - _t1;
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, acc0 + (uint64_t)idx * N));
    DPU_ASSERT(dpu_push_xfer(
        set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, 3 * B, N * sizeof(uint64_t), DPU_XFER_DEFAULT));
    DPU_FOREACH(set, dpu, idx) DPU_ASSERT(dpu_prepare_xfer(dpu, acc1 + (uint64_t)idx * N));
    DPU_ASSERT(dpu_push_xfer(
        set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME, 3 * B + N * sizeof(uint64_t), N * sizeof(uint64_t),
        DPU_XFER_DEFAULT));
    g_xfer_ms += bench_now() - _t2;
    DPU_ASSERT(dpu_free(set));
}

// Split-limb layout (default). Same arithmetic as the paths below. By default
// ModUp, the key multiply-accumulate and ModDown all run on the DPUs, with every
// key resident in MRAM after its first use. HEPIM_HOST_ASSIST=1 runs ModUp and
// ModDown on the host with all cores instead (the host
// NTT is faster than the DPUs' at these sizes). Results are bit-identical to SEAL.

// ModDown of the rns accumulators into encrypted[0], encrypted[1] (adding).
static void moddown_add_host(
    Ciphertext &encrypted, std::vector<uint64_t> &acc0, std::vector<uint64_t> &acc1, const SEALContext &context)
{
    auto &key_context_data = *context.key_context_data();
    auto &key_modulus = key_context_data.parms().coeff_modulus();
    const size_t key_modulus_size = key_modulus.size();
    const size_t N = encrypted.poly_modulus_degree(), decomp = encrypted.coeff_modulus_size();
    auto key_ntt = iter(key_context_data.small_ntt_tables());
    auto modswitch = key_context_data.rns_tool()->inv_q_last_mod_q();
    const Modulus &qk_mod = key_modulus[key_modulus_size - 1];
    const uint64_t qk = qk_mod.value(), qk_half = qk >> 1;
    for (size_t c = 0; c < 2; c++)
    {
        uint64_t *prod_c = (c ? acc1 : acc0).data();
        uint64_t *t_last = prod_c + decomp * N;
        inverse_ntt_negacyclic_harvey_lazy(CoeffIter(t_last), key_ntt[key_modulus_size - 1]);
        for (size_t n = 0; n < N; n++)
            t_last[n] = barrett_reduce_64(t_last[n] + qk_half, qk_mod);
#pragma omp parallel for
        for (size_t i = 0; i < decomp; i++)
        {
            const Modulus &qi = key_modulus[i];
            std::vector<uint64_t> t_ntt(N);
            if (qk > qi.value())
                modulo_poly_coeffs(ConstCoeffIter(t_last), N, qi, CoeffIter(t_ntt.data()));
            else
                std::copy(t_last, t_last + N, t_ntt.data());
            uint64_t fix = qi.value() - barrett_reduce_64(qk_half, qi);
            for (size_t n = 0; n < N; n++)
                t_ntt[n] += fix;
            ntt_negacyclic_harvey_lazy(CoeffIter(t_ntt.data()), key_ntt[i]);
            uint64_t qi_lazy = qi.value() << 2;
            uint64_t *prod_ci = prod_c + i * N;
            for (size_t n = 0; n < N; n++)
                prod_ci[n] += qi_lazy - t_ntt[n];
            multiply_poly_scalar_coeffmod(ConstCoeffIter(prod_ci), N, modswitch[i], qi, CoeffIter(prod_ci));
            uint64_t *ct = encrypted.data(c) + i * N;
            add_poly_coeffmod(ConstCoeffIter(prod_ci), ConstCoeffIter(ct), N, qi, CoeffIter(ct));
        }
    }
}

// ModUp of target (decomp limbs, NTT form): digit J raised to output modulus I,
// in NTT form, for all (I, J). Writes full polynomials into M ([I][J][N]) or,
// when op is given, straight into the split-layout operand.
static void modup_host(
    const uint64_t *target, size_t decomp, size_t N, const SEALContext &context, std::vector<uint64_t> *M,
    lc::KsOperand *op)
{
    auto &key_context_data = *context.key_context_data();
    auto &key_modulus = key_context_data.parms().coeff_modulus();
    const size_t key_modulus_size = key_modulus.size(), rns = decomp + 1;
    auto key_ntt = iter(key_context_data.small_ntt_tables());
    std::vector<uint64_t> t_target(target, target + decomp * N);
#pragma omp parallel for
    for (size_t J = 0; J < decomp; J++)
        inverse_ntt_negacyclic_harvey(CoeffIter(t_target.data() + J * N), key_ntt[J]);
#pragma omp parallel for
    for (size_t x = 0; x < rns * decomp; x++)
    {
        const size_t I = x / decomp, J = x % decomp;
        const size_t key_index = (I == decomp) ? (key_modulus_size - 1) : I;
        const Modulus &qk = key_modulus[key_index];
        std::vector<uint64_t> tmp;
        uint64_t *dst;
        if (M)
            dst = M->data() + x * N;
        else
        {
            tmp.resize(N);
            dst = tmp.data();
        }
        if (I == J)
            std::copy(target + J * N, target + J * N + N, dst);
        else
        {
            if (key_modulus[J].value() <= qk.value())
                std::copy(t_target.data() + J * N, t_target.data() + J * N + N, dst);
            else
                modulo_poly_coeffs(ConstCoeffIter(t_target.data() + J * N), N, qk, CoeffIter(dst));
            ntt_negacyclic_harvey(CoeffIter(dst), key_ntt[key_index]);
        }
        if (op)
            op->scatter(I, J, dst);
    }
}

static const NTTTables *key_tables(const SEALContext &context)
{
    return context.key_context_data()->small_ntt_tables();
}

// ModDown on the DPUs: divide the rns accumulators by the special prime and add
// the result into encrypted[0], encrypted[1].
static void moddown_add_dpu(
    Ciphertext &encrypted, std::vector<uint64_t> &acc0, std::vector<uint64_t> &acc1, const SEALContext &context)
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

static void modup_lc(
    const uint64_t *target, size_t decomp, size_t N, const SEALContext &context, std::vector<uint64_t> *M,
    lc::KsOperand *op)
{
    if (lc::host_assist())
        modup_host(target, decomp, N, context, M, op);
    else
        modup_dpu(target, decomp, N, context, M, op);
}

static void moddown_add_lc(
    Ciphertext &encrypted, std::vector<uint64_t> &acc0, std::vector<uint64_t> &acc1, const SEALContext &context)
{
    if (lc::host_assist())
        moddown_add_host(encrypted, acc0, acc1, context);
    else
        moddown_add_dpu(encrypted, acc0, acc1, context);
}

// Ciphertext additions of the rotation sums: on the DPUs, or on the host
// with HEPIM_HOST_ASSIST=1.
static void add_rows(std::vector<lc::Row> &rows, size_t N, const SEALContext &context)
{
    if (rows.empty())
        return;
    if (!lc::host_assist())
    {
        lc::ew(EW_ADD, rows, N, lc::groups_hint(context));
        return;
    }
#pragma omp parallel for
    for (size_t r = 0; r < rows.size(); r++)
    {
        add_poly_coeffmod(ConstCoeffIter(rows[r].a0), ConstCoeffIter(rows[r].b0), N, *rows[r].q, CoeffIter(rows[r].a0));
        if (rows[r].a1)
            add_poly_coeffmod(
                ConstCoeffIter(rows[r].a1), ConstCoeffIter(rows[r].b1), N, *rows[r].q, CoeffIter(rows[r].a1));
    }
}

static void ks_moduli(size_t decomp, const SEALContext &context, std::vector<size_t> &kidx, std::vector<Modulus> &qs)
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

static void switch_key_lc(
    Ciphertext &encrypted, const uint64_t *target, const std::vector<PublicKey> &key_vector, const SEALContext &context)
{
    const size_t N = encrypted.poly_modulus_degree(), decomp = encrypted.coeff_modulus_size(), rns = decomp + 1;
    lc::KsOperand op(rns, decomp, N, lc::groups_hint(context));
    modup_lc(target, decomp, N, context, nullptr, &op);
    std::vector<size_t> kidx;
    std::vector<Modulus> qs;
    ks_moduli(decomp, context, kidx, qs);
    static std::vector<uint64_t> acc0, acc1; /* reused across calls; ksmul writes every limb */
    acc0.resize(rns * N);
    acc1.resize(rns * N);
    lc::ksmul(op, key_vector, kidx, qs, acc0.data(), acc1.data(), lc::groups_hint(context));
    moddown_add_lc(encrypted, acc0, acc1, context);
}

// Core hybrid key-switch: switch `target` (decomp limbs, NTT form) using
// key_vector, adding the two key-switched components into encrypted[0],[1].
static void switch_key_upmem(
    Ciphertext &encrypted, const uint64_t *target, const std::vector<PublicKey> &key_vector, const SEALContext &context)
{
    lc::hold_bad_ranks();
    if (lc::active(encrypted.poly_modulus_degree()))
    {
        switch_key_lc(encrypted, target, key_vector, context);
        return;
    }
    auto &context_data = *context.get_context_data(encrypted.parms_id());
    auto &parms = context_data.parms();
    auto &key_context_data = *context.key_context_data();
    auto &key_parms = key_context_data.parms();

    const size_t N = parms.poly_modulus_degree();
    const size_t decomp = parms.coeff_modulus().size();
    auto &key_modulus = key_parms.coeff_modulus();
    const size_t key_modulus_size = key_modulus.size();
    const size_t rns = decomp + 1;
    auto key_ntt = iter(key_context_data.small_ntt_tables());
    auto modswitch = key_context_data.rns_tool()->inv_q_last_mod_q();
    const size_t kcc = key_vector[0].data().size();

    std::vector<uint64_t> t_target(target, target + decomp * N);
    inverse_ntt_negacyclic_harvey(RNSIter(t_target.data(), N), decomp, key_ntt);

    std::vector<uint64_t> t_poly_prod((size_t)kcc * rns * N, 0);

    // Build operands + keys for all rns output moduli (ModUp + key-level NTT),
    // then run the multiply-accumulate for all of them in one batched launch.
    std::vector<uint64_t> op_all((size_t)rns * decomp * N), K0_all((size_t)rns * decomp * N),
        K1_all((size_t)rns * decomp * N);
    std::vector<Modulus> qs(rns);
    for (size_t I = 0; I < rns; I++)
    {
        size_t key_index = (I == decomp) ? (key_modulus_size - 1) : I;
        const Modulus &qk = key_modulus[key_index];
        qs[I] = qk;
        uint64_t *opI = op_all.data() + I * decomp * N;
        uint64_t *K0I = K0_all.data() + I * decomp * N;
        uint64_t *K1I = K1_all.data() + I * decomp * N;
        for (size_t J = 0; J < decomp; J++)
        {
            uint64_t *dst = opI + J * N;
            if (I == J)
                std::copy(target + J * N, target + J * N + N, dst);
            else
            {
                if (key_modulus[J].value() <= qk.value())
                    std::copy(t_target.data() + J * N, t_target.data() + J * N + N, dst);
                else
                    modulo_poly_coeffs(ConstCoeffIter(t_target.data() + J * N), N, qk, CoeffIter(dst));
                ntt_negacyclic_harvey(CoeffIter(dst), key_ntt[key_index]);
            }
            const uint64_t *k0 = key_vector[J].data().data(0) + key_index * N;
            const uint64_t *k1 = key_vector[J].data().data(1) + key_index * N;
            std::copy(k0, k0 + N, K0I + J * N);
            std::copy(k1, k1 + N, K1I + J * N);
        }
    }
    std::vector<uint64_t> acc0_all((size_t)rns * N), acc1_all((size_t)rns * N);
    ksmul_dpu_batch(op_all.data(), K0_all.data(), K1_all.data(), qs, decomp, N, acc0_all.data(), acc1_all.data());
    for (size_t I = 0; I < rns; I++)
    {
        std::copy(acc0_all.data() + I * N, acc0_all.data() + I * N + N, t_poly_prod.data() + (0 * rns + I) * N);
        std::copy(acc1_all.data() + I * N, acc1_all.data() + I * N + N, t_poly_prod.data() + (1 * rns + I) * N);
    }

    const Modulus &qk_mod = key_modulus[key_modulus_size - 1];
    uint64_t qk = qk_mod.value(), qk_half = qk >> 1;
    for (size_t c = 0; c < kcc; c++)
    {
        uint64_t *prod_c = t_poly_prod.data() + c * rns * N;
        uint64_t *t_last = prod_c + decomp * N;
        inverse_ntt_negacyclic_harvey_lazy(CoeffIter(t_last), key_ntt[key_modulus_size - 1]);
        for (size_t n = 0; n < N; n++)
            t_last[n] = barrett_reduce_64(t_last[n] + qk_half, qk_mod);
        for (size_t i = 0; i < decomp; i++)
        {
            const Modulus &qi = key_modulus[i];
            std::vector<uint64_t> t_ntt(N);
            if (qk > qi.value())
                modulo_poly_coeffs(ConstCoeffIter(t_last), N, qi, CoeffIter(t_ntt.data()));
            else
                std::copy(t_last, t_last + N, t_ntt.data());
            uint64_t fix = qi.value() - barrett_reduce_64(qk_half, qi);
            for (size_t n = 0; n < N; n++)
                t_ntt[n] += fix;
            ntt_negacyclic_harvey_lazy(CoeffIter(t_ntt.data()), key_ntt[i]);
            uint64_t qi_lazy = qi.value() << 2;
            uint64_t *prod_ci = prod_c + i * N;
            for (size_t n = 0; n < N; n++)
                prod_ci[n] += qi_lazy - t_ntt[n];
            multiply_poly_scalar_coeffmod(ConstCoeffIter(prod_ci), N, modswitch[i], qi, CoeffIter(prod_ci));
            uint64_t *ct = encrypted.data(c) + i * N;
            add_poly_coeffmod(ConstCoeffIter(prod_ci), ConstCoeffIter(ct), N, qi, CoeffIter(ct));
        }
    }
}

void relinearize_upmem(Ciphertext &encrypted, const RelinKeys &relin_keys, const SEALContext &context)
{
    switch_key_upmem(encrypted, encrypted.data(2), relin_keys.data()[0], context);
    encrypted.resize(context, encrypted.parms_id(), 2);
}

// HRot: automorphism on both components + key-switch of the rotated c1.
void rotate_upmem(Ciphertext &encrypted, int step, const GaloisKeys &galois_keys, const SEALContext &context)
{
    auto &context_data = *context.get_context_data(encrypted.parms_id());
    auto &parms = context_data.parms();
    const size_t N = parms.poly_modulus_degree();
    const size_t L = parms.coeff_modulus().size();
    int logN = 0;
    while ((size_t(1) << logN) < N)
        logN++;

    auto galois_tool = context.key_context_data()->galois_tool();
    uint32_t galois_elt = galois_tool->get_elt_from_step(step);
    size_t index = GaloisKeys::get_index(galois_elt);

    // permutation table T (SEAL NTT Galois formula)
    std::vector<uint32_t> T(N);
    uint32_t ccm1 = (uint32_t)N - 1;
    for (size_t i = N; i < (N << 1); i++)
    {
        uint32_t reversed = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
        uint64_t index_raw = ((uint64_t)galois_elt * (uint64_t)reversed) >> 1;
        index_raw &= (uint64_t)ccm1;
        T[i - N] = reverse_bits<uint32_t>((uint32_t)index_raw, logN);
    }

    // auto(c0) -> c0p, auto(c1) -> c1p (per-limb NTT-domain permutation on DPU)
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
    switch_key_upmem(encrypted, c1p.data(), galois_keys.data()[index], context);
}

// Hoisted rotations: share the expensive ModUp of c1 (INTT + per-digit
// basis-raise + key-level NTT) across all `steps`, then per rotation apply the
// Galois automorphism to the precomputed NTT-domain digits (pure slot
// permutation), multiply by the galois key (batched on DPUs), and ModDown.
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

void rotate_sum_upmem(
    const std::vector<Ciphertext> &x, const std::vector<int> &steps, const GaloisKeys &gk, const SEALContext &context,
    Ciphertext &out)
{
    const size_t N = x[0].poly_modulus_degree(), decomp = x[0].coeff_modulus_size(), rns = decomp + 1;
    auto &q = context.get_context_data(x[0].parms_id())->parms().coeff_modulus();
    if (!lc::active(N) || !lc::use_defer())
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
        const size_t index =
            GaloisKeys::get_index(context.key_context_data()->galois_tool()->get_elt_from_step(steps[j]));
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
        modup_lc(c1p.data(), decomp, N, context, nullptr, &op);
        lc::ksmul(op, gk.data()[index], kidx, qs, a0.data(), a1.data(), lc::groups_hint(context));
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
        moddown_add_lc(out, acc0, acc1, context); /* one ModDown for the whole sum */
    out.is_ntt_form() = true;
}

void rotate_hoisted_upmem(
    const Ciphertext &ct, const std::vector<int> &steps, const GaloisKeys &gk, const SEALContext &context,
    std::vector<Ciphertext> &results)
{
    lc::hold_bad_ranks();
    if (lc::active(ct.poly_modulus_degree()))
    {
        const size_t N = ct.poly_modulus_degree(), decomp = ct.coeff_modulus_size(), rns = decomp + 1;
        int logN = 0;
        while ((size_t(1) << logN) < N)
            logN++;
        auto galois_tool = context.key_context_data()->galois_tool();
        std::vector<uint64_t> M((size_t)rns * decomp * N);
        modup_lc(ct.data(1), decomp, N, context, &M, nullptr); // shared ModUp, once
        std::vector<size_t> kidx;
        std::vector<Modulus> qs;
        ks_moduli(decomp, context, kidx, qs);
        for (int step : steps)
        {
            uint32_t elt = galois_tool->get_elt_from_step(step);
            size_t index = GaloisKeys::get_index(elt);
            std::vector<uint32_t> T(N);
            for (size_t i = N; i < (N << 1); i++)
            {
                uint32_t r = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
                uint64_t ir = (((uint64_t)elt * (uint64_t)r) >> 1) & (uint64_t)(N - 1);
                T[i - N] = reverse_bits<uint32_t>((uint32_t)ir, logN);
            }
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
            lc::ksmul(op, gk.data()[index], kidx, qs, acc0.data(), acc1.data(), lc::groups_hint(context));
            moddown_add_lc(res, acc0, acc1, context);
            res.is_ntt_form() = true;
            results.push_back(std::move(res));
        }
        return;
    }
    auto &context_data = *context.get_context_data(ct.parms_id());
    auto &parms = context_data.parms();
    auto &key_context_data = *context.key_context_data();
    auto &key_parms = key_context_data.parms();
    const size_t N = parms.poly_modulus_degree();
    const size_t decomp = parms.coeff_modulus().size();
    auto &key_modulus = key_parms.coeff_modulus();
    const size_t key_modulus_size = key_modulus.size();
    const size_t rns = decomp + 1;
    auto key_ntt = iter(key_context_data.small_ntt_tables());
    auto modswitch = key_context_data.rns_tool()->inv_q_last_mod_q();
    int logN = 0;
    while ((size_t(1) << logN) < N)
        logN++;
    auto galois_tool = key_context_data.galois_tool();

    // Shared ModUp of c1 (computed once)
    std::vector<uint64_t> t_c1(ct.data(1), ct.data(1) + decomp * N);
    inverse_ntt_negacyclic_harvey(RNSIter(t_c1.data(), N), decomp, key_ntt);
    std::vector<uint64_t> M((size_t)rns * decomp * N);
    for (size_t I = 0; I < rns; I++)
    {
        size_t ki = (I == decomp) ? (key_modulus_size - 1) : I;
        const Modulus &qk = key_modulus[ki];
        for (size_t J = 0; J < decomp; J++)
        {
            uint64_t *dst = M.data() + (I * decomp + J) * N;
            if (I == J)
                std::copy(ct.data(1) + J * N, ct.data(1) + J * N + N, dst);
            else
            {
                if (key_modulus[J].value() <= qk.value())
                    std::copy(t_c1.data() + J * N, t_c1.data() + J * N + N, dst);
                else
                    modulo_poly_coeffs(ConstCoeffIter(t_c1.data() + J * N), N, qk, CoeffIter(dst));
                ntt_negacyclic_harvey(CoeffIter(dst), key_ntt[ki]);
            }
        }
    }

    for (int step : steps)
    {
        uint32_t elt = galois_tool->get_elt_from_step(step);
        size_t index = GaloisKeys::get_index(elt);
        std::vector<uint32_t> T(N);
        uint32_t ccm1 = (uint32_t)N - 1;
        for (size_t i = N; i < (N << 1); i++)
        {
            uint32_t r = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
            uint64_t ir = ((uint64_t)elt * (uint64_t)r) >> 1;
            ir &= (uint64_t)ccm1;
            T[i - N] = reverse_bits<uint32_t>((uint32_t)ir, logN);
        }
        Ciphertext res = ct;
        for (size_t l = 0; l < decomp; l++)
            for (size_t n = 0; n < N; n++)
                res.data(0)[l * N + n] = ct.data(0)[l * N + T[n]];
        std::fill(res.data(1), res.data(1) + decomp * N, uint64_t(0));

        std::vector<uint64_t> op((size_t)rns * decomp * N), K0((size_t)rns * decomp * N), K1((size_t)rns * decomp * N);
        std::vector<Modulus> qs(rns);
        auto &kv = gk.data()[index];
        for (size_t I = 0; I < rns; I++)
        {
            size_t ki = (I == decomp) ? (key_modulus_size - 1) : I;
            qs[I] = key_modulus[ki];
            for (size_t J = 0; J < decomp; J++)
            {
                uint64_t *src = M.data() + (I * decomp + J) * N;
                uint64_t *d = op.data() + (I * decomp + J) * N;
                for (size_t n = 0; n < N; n++)
                    d[n] = src[T[n]];
                const uint64_t *k0 = kv[J].data().data(0) + ki * N;
                const uint64_t *k1 = kv[J].data().data(1) + ki * N;
                std::copy(k0, k0 + N, K0.data() + (I * decomp + J) * N);
                std::copy(k1, k1 + N, K1.data() + (I * decomp + J) * N);
            }
        }
        std::vector<uint64_t> acc0((size_t)rns * N), acc1((size_t)rns * N);
        ksmul_dpu_batch(op.data(), K0.data(), K1.data(), qs, decomp, N, acc0.data(), acc1.data());
        std::vector<uint64_t> tpp((size_t)2 * rns * N);
        for (size_t I = 0; I < rns; I++)
        {
            std::copy(acc0.data() + I * N, acc0.data() + I * N + N, tpp.data() + (0 * rns + I) * N);
            std::copy(acc1.data() + I * N, acc1.data() + I * N + N, tpp.data() + (1 * rns + I) * N);
        }

        const Modulus &qkm = key_modulus[key_modulus_size - 1];
        uint64_t qk = qkm.value(), qkh = qk >> 1;
        for (size_t c = 0; c < 2; c++)
        {
            uint64_t *pc = tpp.data() + c * rns * N;
            uint64_t *tl = pc + decomp * N;
            inverse_ntt_negacyclic_harvey_lazy(CoeffIter(tl), key_ntt[key_modulus_size - 1]);
            for (size_t n = 0; n < N; n++)
                tl[n] = barrett_reduce_64(tl[n] + qkh, qkm);
            for (size_t i = 0; i < decomp; i++)
            {
                const Modulus &qi = key_modulus[i];
                std::vector<uint64_t> tn(N);
                if (qk > qi.value())
                    modulo_poly_coeffs(ConstCoeffIter(tl), N, qi, CoeffIter(tn.data()));
                else
                    std::copy(tl, tl + N, tn.data());
                uint64_t fix = qi.value() - barrett_reduce_64(qkh, qi);
                for (size_t n = 0; n < N; n++)
                    tn[n] += fix;
                ntt_negacyclic_harvey_lazy(CoeffIter(tn.data()), key_ntt[i]);
                uint64_t ql = qi.value() << 2;
                uint64_t *pci = pc + i * N;
                for (size_t n = 0; n < N; n++)
                    pci[n] += ql - tn[n];
                multiply_poly_scalar_coeffmod(ConstCoeffIter(pci), N, modswitch[i], qi, CoeffIter(pci));
                uint64_t *ctc = res.data(c) + i * N;
                add_poly_coeffmod(ConstCoeffIter(pci), ConstCoeffIter(ctc), N, qi, CoeffIter(ctc));
            }
        }
        res.is_ntt_form() = true;
        results.push_back(std::move(res));
    }
}

}}} // namespace seal::upmem::upmem_backend
