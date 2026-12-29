/* Paper workloads (Conv, BConv, EvalMod, element-wise) on the split-limb
   backend, with the identical SEAL pipeline on the host CPU as reference.

   Parameters follow Section IV of the paper: N = 2^16 and a chain of `limbs`
   primes {60, 59 x (limbs-2), 60}, the last one special (data L = limbs-1).

   Workloads:
     Conv     (MatVec in the paper) BSGS product of a dense matrix and a 32x32
              input. All T = (I-4)*I diagonals are nonzero: T = 896, t1 = t2 = 30 -> 29 baby and 29 giant
              rotations (each a key switch), 896 PMul. On PIM the baby steps are
              hoisted (one shared ModUp), the baby ciphertexts stay on the DPUs
              and each giant step's inner sum is one Shoup multiply-accumulate
              launch (lc::bsgs_inner), and the giant rotations are summed with one
              ModDown (deferred scale-down). CPU: plain SEAL rotate/multiply_plain/
              add_many. Hoisting and the deferred ModDown give a noise-equivalent
              ciphertext, so Conv is checked by decryption (relative error < 1e-6).
     BConv    one ModUp: INTT of one polynomial (L limbs), fast base
              conversion Q -> P with |P| = L (an L x L matrix), NTT of the L
              new limbs.
     EvalMod  f(x) = prod (x - a_k), degree 4, balanced CMul + relinearize +
              rescale tree (evalpoly_upmem).
     prims    one rotation, PMul, HAdd, one accumulated term, CMul,
              relinearization, rescale, and HMult (CMul + relinearization +
              rescale), measured on a fresh DPU set, for composing larger images.
     elem     CAdd (constant added to c0) and ScalarMul over `count`
              ciphertexts, batched over the DPU set.
   PIM-D budgets map to k slices per limb: the largest power of two <= KMAX
   (env PAPER_KMAX, default 256, as the backend default) with limbs * k <= D.

   Usage: seal_paper kernels <limbs> <budget,...> [--cpu]
          seal_paper convimg <limbs> <img> <budget> [--cpu]
          seal_paper convimg_split <limbs> <img> <budget>
          seal_paper elem <limbs> <count> <budget> [--cpu]
     convimg_split: Conv of convimg with the baby-step and giant-step keys generated one after the
     other, for inputs whose keys do not fit in host memory together (64 x 64 at 30 limbs).
          seal_paper tables <limbs> <budget> <reps> [w1,w2,...]
     tables: every row of Tables 4 and 5 (arithmetic operations and algorithmic
     subroutines), one untimed warm-up and then <reps> timed runs, each printed
     as a "tab" row with the full breakdown of Section VII (copies by category, kernel
     launches and loads, CPU rearrangement of the exchanges); see print_tab().
     A "launch0" row gives the time of one launch of an empty kernel.
   CSV on stdout: row,<workload>,limbs,budget,dpus,k,variant,total_ms,xfer_ms,dpu_ms,host_ms,ok */
#include "seal/seal.h"
#include "seal/upmem/host/upmem_backend.h"
#include "seal/util/ntt.h"
#include "seal/util/polyarithsmallmod.h"
#include "seal/util/rns.h"
#include "seal/upmem/host/lc_layout.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace seal;
using namespace seal::util;

namespace ub = seal::upmem::upmem_backend;
namespace lc = seal::upmem::upmem_backend::lc;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

static bool same(const Ciphertext &a, const Ciphertext &b)
{
    return a.size() == b.size() && a.dyn_array().size() == b.dyn_array().size() &&
           std::equal(a.data(), a.data() + a.dyn_array().size(), b.data());
}

static uint32_t k_for(size_t limbs, uint32_t budget)
{
    const char *e = getenv("PAPER_KMAX"); /* slices-per-limb cap, default 256 (the NTT limit at N = 2^16) */
    uint32_t k = e ? (uint32_t)atoi(e) : 256;
    while (k > 1 && limbs * k > budget)
        k >>= 1;
    return k;
}

struct Env
{
    size_t N = 65536, limbs, L;
    unique_ptr<SEALContext> ctx;
    unique_ptr<KeyGenerator> kg;
    RelinKeys rk;
    GaloisKeys gk;
    unique_ptr<Evaluator> ev;
    unique_ptr<CKKSEncoder> enc;
    vector<Modulus> Q, P; /* data base, conversion target base (|P| = L) */
    Ciphertext ct;
    vector<Plaintext> pts;
    unique_ptr<Decryptor> dec;
    double scale = pow(2.0, 50);
    int T = 896, t1 = 30, t2 = 30;

    Env(size_t limbs_, bool galois, int img = 32) : limbs(limbs_)
    {
        T = (img - 4) * img; /* Toeplitz diagonals of a 5x5 kernel on an img x img input */
        t1 = (int)ceil(sqrt((double)T));
        t2 = (T + t1 - 1) / t1;
        vector<int> bits{ 60 };
        for (size_t i = 0; i + 2 < limbs; i++)
            bits.push_back(59);
        bits.push_back(60);
        const size_t Ld = limbs - 1;
        vector<int> all = bits;
        for (size_t i = 0; i < Ld; i++)
            all.push_back(59);
        auto primes = CoeffModulus::Create(N, all); /* one call keeps Q and P distinct */
        vector<Modulus> chain(primes.begin(), primes.begin() + limbs);
        P.assign(primes.begin() + limbs, primes.end());
        EncryptionParameters parms(scheme_type::ckks);
        parms.set_poly_modulus_degree(N);
        parms.set_coeff_modulus(chain);
        ctx.reset(new SEALContext(parms, true, sec_level_type::none));
        Q = ctx->first_context_data()->parms().coeff_modulus();
        L = Q.size();
        double t0 = now_ms();
        kg.reset(new KeyGenerator(*ctx));
        PublicKey pk;
        kg->create_public_key(pk);
        kg->create_relin_keys(rk);
        dec.reset(new Decryptor(*ctx, kg->secret_key()));
        if (galois)
        {
            vector<int> steps;
            for (int i = 1; i < t1; i++)
                steps.push_back(i);
            for (int j = 1; j < t2; j++)
                steps.push_back(j * t1);
            kg->create_galois_keys(steps, gk);
        }
        fprintf(stderr, "[paper] limbs=%zu L=%zu keygen %.0f ms\n", limbs, L, now_ms() - t0);
        ev.reset(new Evaluator(*ctx));
        enc.reset(new CKKSEncoder(*ctx));
        Encryptor e(*ctx, pk);
        vector<double> v(enc->slot_count());
        for (size_t i = 0; i < v.size(); i++)
            v[i] = 0.001 * (double)(i % 997);
        Plaintext p;
        enc->encode(v, scale, p);
        e.encrypt(p, ct);
        for (int d = 0; d < t1; d++)
        { /* t1 distinct diagonals, reused across giant steps */
            vector<double> w(enc->slot_count(), 0.01 * (d + 1));
            Plaintext q;
            enc->encode(w, scale, q);
            pts.push_back(q);
        }
    }
};

/* max |decode(a) - decode(b)| relative to max |decode(b)| */
static double decode_err_impl(Env &E, const Ciphertext &a, const Ciphertext &b);

/* NaN when a is not a valid ciphertext (the hardware-multiplier stand-in kernels give garbage) */
static double decode_err(Env &E, const Ciphertext &a, const Ciphertext &b)
{
    try
    {
        return decode_err_impl(E, a, b);
    }
    catch (const std::exception &)
    {
        return NAN;
    }
}

static double decode_err_impl(Env &E, const Ciphertext &a, const Ciphertext &b)
{
    Plaintext pa, pb;
    Ciphertext x = a, y = b;
    x.scale() = y.scale();
    E.dec->decrypt(x, pa);
    E.dec->decrypt(y, pb);
    vector<double> va, vb;
    E.enc->decode(pa, va);
    E.enc->decode(pb, vb);
    double err = 0, mag = 1e-30;
    for (size_t i = 0; i < va.size(); i++)
    {
        err = max(err, fabs(va[i] - vb[i]));
        mag = max(mag, fabs(vb[i]));
    }
    return err / mag;
}

/* BSGS Conv; `pim` selects the backend (DPU-resident inner sums) or SEAL ops */
static void conv(Env &E, bool pim, Ciphertext &out)
{
    vector<Ciphertext> baby(E.t1);
    baby[0] = E.ct;
    if (pim && lc::use_hoist())
    { /* hoisting: one ModUp shared by all baby-step rotations */
        vector<int> st;
        for (int i = 1; i < E.t1; i++)
            st.push_back(i);
        vector<Ciphertext> hv;
        ub::rotate_hoisted_upmem(E.ct, st, E.gk, *E.ctx, hv);
        for (int i = 1; i < E.t1; i++)
            baby[i] = hv[i - 1];
    }
    else
        for (int i = 1; i < E.t1; i++)
        {
            baby[i] = E.ct;
            if (pim)
                ub::rotate_upmem(baby[i], i, E.gk, *E.ctx);
            else
                E.ev->rotate_vector_inplace(baby[i], i, E.gk);
        }
    if (pim)
    {
        /* baby ciphertexts stay on the DPUs; each giant step pushes its diagonals */
        vector<const Ciphertext *> bp;
        for (auto &b : baby)
            bp.push_back(&b);
        vector<vector<const uint64_t *>> dg(E.t2);
        for (int j = 0; j < E.t2; j++)
            for (int i = 0; i < E.t1; i++)
            {
                const int d = j * E.t1 + i;
                dg[j].push_back(d < E.T ? E.pts[d % E.pts.size()].data() : nullptr);
            }
        vector<Ciphertext> inner(E.t2, E.ct);
        lc::bsgs_inner(bp, dg, inner, *E.ctx);
        /* giant steps: rotate and sum with one ModDown for the whole sum (deferred scale-down) */
        vector<int> gs;
        for (int j = 0; j < E.t2; j++)
            gs.push_back(j * E.t1);
        ub::rotate_sum_upmem(inner, gs, E.gk, *E.ctx, out);
        return;
    }
    vector<Ciphertext> giants;
    for (int j = 0; j < E.t2; j++)
    {
        vector<Ciphertext> terms;
        for (int i = 0; i < E.t1 && j * E.t1 + i < E.T; i++)
        {
            Ciphertext x = baby[i];
            const Plaintext &p = E.pts[(j * E.t1 + i) % E.pts.size()];
            E.ev->multiply_plain_inplace(x, p);
            terms.push_back(std::move(x));
        }
        Ciphertext inner;
        E.ev->add_many(terms, inner);
        if (j > 0)
            E.ev->rotate_vector_inplace(inner, j * E.t1, E.gk);
        giants.push_back(std::move(inner));
    }
    E.ev->add_many(giants, out);
}

/* one ModUp of c1: INTT (L limbs), BConv Q -> P, NTT (|P| limbs) */
static void bconv_sub(Env &E, bool pim, vector<uint64_t> &y)
{
    const size_t N = E.N, L = E.L, K = E.P.size();
    auto qt = E.ctx->first_context_data()->small_ntt_tables();
    static vector<unique_ptr<NTTTables>> pt;
    if (pt.empty())
    {
        int logN = 0;
        while ((size_t(1) << logN) < N)
            logN++;
        for (auto &p : E.P)
            pt.emplace_back(new NTTTables(logN, p));
    }
    vector<uint64_t> x(E.ct.data(1), E.ct.data(1) + L * N);
    y.assign(K * N, 0);
    if (pim)
    {
        vector<uint64_t *> px(L), py(K);
        vector<const NTTTables *> tq(L), tp(K);
        for (size_t l = 0; l < L; l++)
        {
            px[l] = x.data() + l * N;
            tq[l] = &qt[l];
        }
        for (size_t j = 0; j < K; j++)
        {
            py[j] = y.data() + j * N;
            tp[j] = pt[j].get();
        }
        lc::ntt(px, tq, true, lc::groups_hint(*E.ctx));
        ub::bconv(x.data(), y.data(), E.Q, E.P, N);
        lc::ntt(py, tp, false, lc::groups_hint(*E.ctx));
    }
    else
    {
        for (size_t l = 0; l < L; l++)
            inverse_ntt_negacyclic_harvey(CoeffIter(x.data() + l * N), qt[l]);
        auto pool = MemoryManager::GetPool();
        RNSBase ib(E.Q, pool), ob(E.P, pool);
        BaseConverter bc(ib, ob, pool);
        bc.fast_convert_array(ConstRNSIter(x.data(), N), RNSIter(y.data(), N), pool);
        for (size_t j = 0; j < K; j++)
            ntt_negacyclic_harvey(CoeffIter(y.data() + j * N), *pt[j]);
    }
}

static const vector<double> ROOTS{ 0.3, -0.6, 1.1, 0.2 };

static void evalmod(Env &E, bool pim, Ciphertext &out)
{
    if (pim)
    {
        ub::evalpoly_upmem(E.ct, ROOTS, E.rk, *E.ctx, out);
        return;
    }
    vector<Ciphertext> lv;
    for (double a : ROOTS)
    {
        Plaintext pa;
        E.enc->encode(a, E.ct.parms_id(), E.ct.scale(), pa);
        Ciphertext f = E.ct;
        E.ev->sub_plain_inplace(f, pa);
        lv.push_back(f);
    }
    while (lv.size() > 1)
    {
        vector<Ciphertext> nx;
        for (size_t k = 0; k + 1 < lv.size(); k += 2)
        {
            Ciphertext a;
            E.ev->multiply(lv[k], lv[k + 1], a);
            E.ev->relinearize_inplace(a, E.rk);
            E.ev->rescale_to_next_inplace(a);
            nx.push_back(a);
        }
        if (lv.size() & 1)
        {
            E.ev->mod_switch_to_next_inplace(lv.back()); /* as evalpoly_upmem */
            nx.push_back(lv.back());
        }
        lv = nx;
    }
    out = lv[0];
}

static size_t g_limbs = 0;
static uint32_t g_budget = 0;
static lc::Stats g_s0; /* backend counters at the start of the last timed() call */

static int g_failures = 0;

static void row(const char *w, const char *variant, double total, bool pimrow, bool ok)
{
    g_failures += !ok;
    if (pimrow)
        printf(
            "row,%s,%zu,%u,%u,%u,%s,%.2f,%.2f,%.2f,%.2f,%s,%.2f,%llu,%.2f,%llu,%llu\n", w, g_limbs, g_budget,
            lc::pool_dpus(), lc::pool_slices(), variant, total, ub::g_xfer_ms, ub::g_dpu_ms,
            total - ub::g_xfer_ms - ub::g_dpu_ms, ok ? "PASS" : "FAIL", lc::stats().xchg_ms - g_s0.xchg_ms,
            (unsigned long long)(lc::stats().xchg_bytes - g_s0.xchg_bytes), lc::stats().perm_ms - g_s0.perm_ms,
            (unsigned long long)(lc::stats().perm_bytes - g_s0.perm_bytes),
            (unsigned long long)(lc::stats().xfer_bytes - g_s0.xfer_bytes));
    else
        printf("row,%s,%zu,cpu,0,0,%s,%.2f,0,0,%.2f,%s\n", w, g_limbs, variant, total, total, ok ? "PASS" : "FAIL");
    fflush(stdout);
}

/* time f once with fresh breakdown counters */
static double timed(function<void()> f)
{
    ub::bench_reset();
    g_s0 = lc::stats();
    double t0 = now_ms();
    f();
    return now_ms() - t0;
}

/* 1 if a check failed, except with the stand-in kernels (_fast, _fn, _fnd), whose results are wrong on purpose */
static int exit_code(int failures)
{
    const char *s = getenv("HEPIM_BIN_SUFFIX");
    const bool standin = s && *s && string(s) != "_cnt";
    return failures && !standin ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        fprintf(
            stderr, "usage: seal_paper kernels <limbs> <budget,...> [--cpu]\n"
                    "       seal_paper convimg <limbs> <img> <budget> [--cpu]\n"
                    "       seal_paper convimg_split <limbs> <img> <budget>\n"
                    "       seal_paper elem <limbs> <count> <budget> [--cpu]\n"
                    "       seal_paper tables <limbs> <budget> <reps> [w1,w2,...]\n");
        return 1;
    }
    const string mode = argv[1];
    g_limbs = strtoul(argv[2], 0, 0);
    bool cpu = false;
    for (int i = 3; i < argc; i++)
        if (string(argv[i]) == "--cpu")
            cpu = true;
    printf(
        "#row,workload,limbs,budget,dpus,k,variant,total_ms,xfer_ms,dpu_ms,host_ms,ok,xchg_ms,xchg_bytes,perm_ms,perm_"
        "bytes,xfer_bytes\n");

    if (mode == "kernels")
    {
        vector<uint32_t> budgets;
        for (char *p = strtok(argv[3], ","); p; p = strtok(nullptr, ","))
            budgets.push_back(atoi(p));
        Env E(g_limbs, true);
        /* CPU references (also the results the PIM runs must equal) */
        Ciphertext rc, re;
        vector<uint64_t> rb;
        double c_conv = timed([&] { conv(E, false, rc); });
        double c_bconv = timed([&] { bconv_sub(E, false, rb); });
        double c_eval = timed([&] { evalmod(E, false, re); });
        /* HMult = CMul + relinearization + rescale, and rescale alone */
        Ciphertext r_hm, r_rs;
        auto seal_hmult = [&] {
            E.ev->multiply(E.ct, E.ct, r_hm);
            E.ev->relinearize_inplace(r_hm, E.rk);
            E.ev->rescale_to_next_inplace(r_hm);
        };
        double c_hmult = timed(seal_hmult);
        double c_rescale = timed([&] { E.ev->rescale_to_next(E.ct, r_rs); });
        /* references of the primitives */
        Ciphertext r_rot, r_pmul, r_hadd, r_cmul, r_relin;
        E.ev->rotate_vector(E.ct, 1, E.gk, r_rot);
        E.ev->multiply_plain(E.ct, E.pts[0], r_pmul);
        E.ev->add(E.ct, E.ct, r_hadd);
        E.ev->multiply(E.ct, E.ct, r_cmul);
        E.ev->relinearize(r_cmul, E.rk, r_relin);
        if (cpu)
        {
            g_budget = 0;
            row("conv32", "seal", c_conv, false, true);
            row("bconv", "seal", c_bconv, false, true);
            row("evalmod", "seal", c_eval, false, true);
            Ciphertext x = E.ct;
            row("prim_rotate", "seal", timed([&] { E.ev->rotate_vector_inplace(x, 1, E.gk); }), false, true);
            x = E.ct;
            row("prim_pmul", "seal", timed([&] { E.ev->multiply_plain_inplace(x, E.pts[0]); }), false, true);
            x = E.ct;
            row("prim_hadd", "seal", timed([&] { E.ev->add_inplace(x, E.ct); }), false, true);
            Ciphertext m;
            row("prim_cmul", "seal", timed([&] { E.ev->multiply(E.ct, E.ct, m); }), false, true);
            row("prim_relin", "seal", timed([&] { E.ev->relinearize_inplace(m, E.rk); }), false, true);
            row("prim_rescale", "seal", c_rescale, false, true);
            row("prim_hmult", "seal", c_hmult, false, true);
        }
        for (uint32_t b : budgets)
        {
            g_budget = b;
            setenv("HEPIM_LC_K", to_string(k_for(g_limbs, b)).c_str(), 1);
            lc::release();
            /* cold run: allocates the DPU set and makes tables and keys resident */
            Ciphertext o;
            double cold = timed([&] { conv(E, true, o); });
            double e1 = decode_err(E, o, rc);
            row("conv32", "cold", cold, true, e1 < 1e-6);
            double warm = timed([&] { conv(E, true, o); });
            double e2 = decode_err(E, o, rc);
            row("conv32", "warm", warm, true, e2 < 1e-6);
            fprintf(stderr, "[paper] conv32 relative decode error vs SEAL: %.2e / %.2e\n", e1, e2);
            vector<uint64_t> y;
            bconv_sub(E, true, y);
            double tb = timed([&] { bconv_sub(E, true, y); });
            row("bconv", "warm", tb, true, y == rb);
            /* PolyEval on a fresh DPU set, so that the keys of the Conv above do not crowd
               the relinearization key out of MRAM */
            lc::release();
            Ciphertext eo;
            evalmod(E, true, eo); /* warm-up: makes the relinearization key resident */
            double te = timed([&] { evalmod(E, true, eo); });
            row("evalmod", "warm", te, true, same(eo, re));
            /* primitives in steady state on a fresh DPU set, so that the keys of
               the Conv above do not crowd the relinearization key out of MRAM */
            lc::release();
            {
                Ciphertext w = E.ct;
                ub::rotate_upmem(w, 1, E.gk, *E.ctx);
            } /* warm-up */
            auto prim = [&](const char *name, Ciphertext &x, function<void()> run, const Ciphertext &ref) {
                const double t = timed(run);
                row(name, "warm", t, true, same(x, ref));
            };
            Ciphertext x = E.ct;
            prim("prim_rotate", x, [&] { ub::rotate_upmem(x, 1, E.gk, *E.ctx); }, r_rot);
            {
                Ciphertext w = E.ct;
                ub::pmul(w, E.pts[0], *E.ctx);
            } /* warm-up: Shoup factors of the plaintext */
            x = E.ct;
            prim("prim_pmul", x, [&] { ub::pmul(x, E.pts[0], *E.ctx); }, r_pmul);
            {
                Ciphertext w = E.ct;
                ub::hadd(w, E.ct, 2, *E.ctx);
            } /* warm-up */
            x = E.ct;
            prim("prim_hadd", x, [&] { ub::hadd(x, E.ct, 2, *E.ctx); }, r_hadd);
            vector<Ciphertext> t30(E.t1, E.ct);
            Ciphertext u, r_accum;
            E.ev->add_many(t30, r_accum);
            ub::reduce_sum(t30, *E.ctx, u); /* warm-up */
            prim("prim_accum30", u, [&] { ub::reduce_sum(t30, *E.ctx, u); }, r_accum);
            Ciphertext m = E.ct;
            m.resize(*E.ctx, E.ct.parms_id(), 3);
            {
                Ciphertext w = m;
                ub::cmul(w, E.ct, *E.ctx);
            } /* warm-up */
            prim("prim_cmul", m, [&] { ub::cmul(m, E.ct, *E.ctx); }, r_cmul);
            {
                Ciphertext w = m;
                ub::relinearize_upmem(w, E.rk, *E.ctx);
            } /* warm-up */
            const uint64_t tp0 = lc::stats().table_pushes, kp0 = lc::stats().key_pushes;
            prim("prim_relin", m, [&] { ub::relinearize_upmem(m, E.rk, *E.ctx); }, r_relin);
            fprintf(
                stderr, "[paper] budget %u: one warm relinearization re-sent %lu table sets and %lu keys\n", b,
                (unsigned long)(lc::stats().table_pushes - tp0), (unsigned long)(lc::stats().key_pushes - kp0));
            Ciphertext rs = E.ct;
            {
                Ciphertext w = E.ct;
                ub::rescale_upmem(w, *E.ctx);
            } /* warm-up */
            const double t_rs =
                timed([&] { ub::rescale_upmem(rs, *E.ctx); }); /* before the check: argument order is unspecified */
            row("prim_rescale", "warm", t_rs, true, same(rs, r_rs));
            Ciphertext hm0 = E.ct;
            hm0.resize(*E.ctx, E.ct.parms_id(), 3);
            auto hmult = [&](Ciphertext &h) {
                ub::cmul(h, E.ct, *E.ctx);
                ub::relinearize_upmem(h, E.rk, *E.ctx);
                ub::rescale_upmem(h, *E.ctx);
            };
            {
                Ciphertext w = hm0;
                hmult(w);
            } /* warm-up */
            Ciphertext hm = hm0;
            const double t_hm = timed([&] { hmult(hm); });
            row("prim_hmult", "warm", t_hm, true, same(hm, r_hm));
            /* fused inner sums at (t1, t2) for composing larger images */
            for (int t1 : { 10, 30 })
                for (int t2 : { 1, 8 })
                {
                    vector<const Ciphertext *> bp(t1, &E.ct);
                    vector<vector<const uint64_t *>> dg(t2, vector<const uint64_t *>(t1, E.pts[0].data()));
                    vector<Ciphertext> inner(t2, E.ct);
                    string nm = "prim_inner_t" + to_string(t1) + "_j" + to_string(t2);
                    lc::bsgs_inner(bp, dg, inner, *E.ctx); /* warm-up */
                    const double t = timed([&] { lc::bsgs_inner(bp, dg, inner, *E.ctx); });
                    Ciphertext ref;
                    E.ev->add_many(vector<Ciphertext>(t1, r_pmul), ref);
                    bool ok = true;
                    for (auto &c : inner)
                        ok = ok && same(c, ref);
                    row(nm.c_str(), "warm", t, true, ok);
                }
            auto &s = lc::stats();
            fprintf(
                stderr,
                "[paper] budget %u: pool %u DPUs, k=%u, %lu key pushes, %lu key hits, %lu table pushes, %lu kernel "
                "loads\n",
                b, lc::pool_dpus(), lc::pool_slices(), (unsigned long)s.key_pushes, (unsigned long)s.key_hits,
                (unsigned long)s.table_pushes, (unsigned long)s.loads);
        }
    }
    else if (mode == "tables")
    {
        if (argc < 5)
        {
            fprintf(stderr, "usage: seal_paper tables <limbs> <budget> <reps> [w1,w2,...]\n");
            return 1;
        }
        g_budget = (uint32_t)atoi(argv[3]);
        const int reps = atoi(argv[4]);
        string only = argc > 5 && argv[5][0] != '-' ? string(",") + argv[5] + "," : "";
        auto want = [&](const char *w) {
            return only.empty() || only.find(string(",") + w + ",") != string::npos;
        };
        Env E(g_limbs, true);
        const size_t N = E.N, L = E.L, hint = lc::groups_hint(*E.ctx);
        setenv("HEPIM_LC_K", to_string(k_for(g_limbs, g_budget)).c_str(), 1);
        lc::release();
        /* SEAL references (CPU, untimed here) */
        Ciphertext r_add = E.ct, r_cm, r_rl, r_rot = E.ct, r_hm, r_ev, r_conv;
        E.ev->add_inplace(r_add, E.ct);
        E.ev->multiply(E.ct, E.ct, r_cm);
        r_rl = r_cm;
        E.ev->relinearize_inplace(r_rl, E.rk);
        E.ev->rotate_vector_inplace(r_rot, 1, E.gk);
        E.ev->multiply(E.ct, E.ct, r_hm);
        E.ev->relinearize_inplace(r_hm, E.rk);
        E.ev->rescale_to_next_inplace(r_hm);
        vector<uint64_t> r_be;
        bconv_sub(E, false, r_be);
        if (want("polyeval"))
            evalmod(E, false, r_ev);
        if (want("conv32"))
            conv(E, false, r_conv);
        printf(
            "#tab,workload,rep,total_ms,launches,launch_ms,loads,load_ms,alloc_ms,"
            "stage_ms,intra_ms,cross_ms,key_ms,table_ms,init_ms,stage_b,intra_b,cross_b,key_b,table_b,init_b,"
            "stage_n,intra_n,cross_n,key_n,table_n,init_n,rearr_intra_ms,rearr_cross_ms,host_instr_ms,perm_b,route_b,"
            "mul_ops,add_ops,mul_max,add_max,mram_b,rearr_stage_ms,rearr_buf_ms,key_host_ms,body_ms,body_mean_ms,cyc_"
            "read_ms,ok\n");
        auto print_tab = [&](const char *w, int rep, double total, const lc::Stats &a, const lc::Stats &b,
                             const char *ok) {
            printf(
                "tab,%s,%d,%.3f,%llu,%.3f,%llu,%.3f,%.3f", w, rep, total, (unsigned long long)(b.launches - a.launches),
                b.dpu_ms - a.dpu_ms, (unsigned long long)(b.loads - a.loads), b.load_ms - a.load_ms,
                b.alloc_ms - a.alloc_ms);
            for (int c = 0; c < lc::CAT_N; c++)
                printf(",%.3f", b.cat_ms[c] - a.cat_ms[c]);
            for (int c = 0; c < lc::CAT_N; c++)
                printf(",%llu", (unsigned long long)(b.cat_bytes[c] - a.cat_bytes[c]));
            for (int c = 0; c < lc::CAT_N; c++)
                printf(",%llu", (unsigned long long)(b.cat_copies[c] - a.cat_copies[c]));
            printf(
                ",%.3f,%.3f,%.3f,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%s\n",
                b.rearr_intra_ms - a.rearr_intra_ms, b.rearr_cross_ms - a.rearr_cross_ms, b.host_ms - a.host_ms,
                (unsigned long long)(b.perm_bytes - a.perm_bytes), (unsigned long long)(b.route_bytes - a.route_bytes),
                (unsigned long long)(b.mul_ops - a.mul_ops), (unsigned long long)(b.add_ops - a.add_ops),
                (unsigned long long)b.mul_ops_max, (unsigned long long)b.add_ops_max,
                (unsigned long long)ub::g_mram_bytes, b.rearr_stage_ms - a.rearr_stage_ms,
                b.rearr_buf_ms - a.rearr_buf_ms, b.key_host_ms - a.key_host_ms, b.body_ms - a.body_ms,
                b.body_mean_ms - a.body_mean_ms, b.cyc_read_ms - a.cyc_read_ms, ok);
            fflush(stdout);
        };
        bool probed = false;
        auto probe = [&](const char *when) {
            double p10 = 0, p90 = 0;
            const double m = lc::launch_overhead_ms(200, &p10, &p90);
            printf("launch0,%s,%u,%.4f,%.4f,%.4f\n", when, lc::pool_dpus(), m, p10, p90);
            fflush(stdout);
        };
        /* prep() is untimed (fresh operands), run() is timed; check() runs after the last rep */
        auto measure = [&](const char *w, function<void()> prep, function<void()> run, function<bool()> check) {
            if (!want(w))
                return;
            prep();
            run(); /* warm-up: DPU set, kernels, tables, keys, Shoup factors */
            if (!probed)
            {
                probe("start");
                probed = true;
            }
            const auto k0 = lc::kernel_times();
            for (int r = 0; r < reps; r++)
            {
                prep();
                lc::stats().mul_ops_max = lc::stats().add_ops_max = 0;
                const lc::Stats a = lc::stats();
                ub::bench_reset();
                lc::op_start();
                const double t0 = now_ms();
                run();
                const double t = now_ms() - t0;
                const bool last = r + 1 == reps;
                const bool ok = !last || check();
                g_failures += !ok;
                print_tab(w, r, t, a, lc::stats(), last ? (ok ? "PASS" : "FAIL") : "-");
            }
            for (auto &kv : lc::kernel_times())
            { /* per-kernel launch time, mean per run */
                auto it = k0.find(kv.first);
                const double ms = kv.second.first - (it != k0.end() ? it->second.first : 0.0);
                const double n = (double)(kv.second.second - (it != k0.end() ? it->second.second : 0));
                if (n > 0)
                    printf("ktime,%s,%s,%.3f,%.1f\n", w, kv.first.c_str(), ms / reps, n / reps);
            }
        };
        /* Table 4: arithmetic operations */
        vector<uint64_t> buf(2 * L * N), out(L * N), y;
        vector<uint64_t *> pp(2 * L);
        vector<const NTTTables *> tt(2 * L);
        auto qt = E.ctx->first_context_data()->small_ntt_tables();
        for (size_t j = 0; j < 2 * L; j++)
        {
            pp[j] = buf.data() + j * N;
            tt[j] = &qt[j % L];
        }
        auto fresh_ct = [&] {
            std::copy(E.ct.data(), E.ct.data() + 2 * L * N, buf.begin());
        };
        auto ntt_ok = [&](bool inverse) {
            vector<uint64_t> r(E.ct.data(), E.ct.data() + 2 * L * N);
            for (size_t j = 0; j < 2 * L; j++)
                if (inverse)
                    inverse_ntt_negacyclic_harvey(CoeffIter(r.data() + j * N), *tt[j]);
                else
                    ntt_negacyclic_harvey(CoeffIter(r.data() + j * N), *tt[j]);
            return r == buf;
        };
        measure("ntt", fresh_ct, [&] { lc::ntt(pp, tt, false, hint); }, [&] { return ntt_ok(false); });
        measure("intt", fresh_ct, [&] { lc::ntt(pp, tt, true, hint); }, [&] { return ntt_ok(true); });
        Ciphertext x, m, r_pm;
        E.ev->multiply_plain(E.ct, E.pts[0], r_pm);
        measure("hadd", [&] { x = E.ct; }, [&] { ub::hadd(x, E.ct, 2, *E.ctx); }, [&] { return same(x, r_add); });
        measure("pmul", [&] { x = E.ct; }, [&] { ub::pmul(x, E.pts[0], *E.ctx); }, [&] { return same(x, r_pm); });
        auto fresh3 = [&] {
            m = E.ct;
            m.resize(*E.ctx, E.ct.parms_id(), 3);
        };
        measure("cmul", fresh3, [&] { ub::cmul(m, E.ct, *E.ctx); }, [&] { return same(m, r_cm); });
        vector<uint32_t> T(N);
        {
            int logN = 0;
            while ((size_t(1) << logN) < N)
                logN++;
            const uint32_t elt = E.ctx->key_context_data()->galois_tool()->get_elt_from_step(1);
            for (size_t i = N; i < 2 * N; i++)
            {
                const uint32_t r = reverse_bits<uint32_t>((uint32_t)i, logN + 1);
                T[i - N] = reverse_bits<uint32_t>((uint32_t)((((uint64_t)elt * r) >> 1) & (N - 1)), logN);
            }
        }
        measure(
            "automorph", [] {}, [&] { ub::automorph(E.ct.data(0), out.data(), T.data(), N, L); },
            [&] {
                for (size_t l = 0; l < L; l++)
                    for (size_t n = 0; n < N; n += 997)
                        if (out[l * N + n] != E.ct.data(0)[l * N + T[n]])
                            return false;
                return true;
            });
        vector<uint64_t> bx(E.ct.data(1), E.ct.data(1) + L * N), by(E.P.size() * N), rb(E.P.size() * N);
        {
            auto pool = MemoryManager::GetPool();
            RNSBase ib(E.Q, pool), ob(E.P, pool);
            BaseConverter bc(ib, ob, pool);
            bc.fast_convert_array(ConstRNSIter(bx.data(), N), RNSIter(rb.data(), N), pool);
        }
        measure("bconv", [] {}, [&] { ub::bconv(bx.data(), by.data(), E.Q, E.P, N); }, [&] { return by == rb; });
        /* Table 5: algorithmic subroutines */
        measure("basisext", [] {}, [&] { bconv_sub(E, true, y); }, [&] { return y == r_be; });
        measure(
            "relin", [&] { m = r_cm; }, [&] { ub::relinearize_upmem(m, E.rk, *E.ctx); }, [&] { return same(m, r_rl); });
        measure(
            "hrot", [&] { x = E.ct; }, [&] { ub::rotate_upmem(x, 1, E.gk, *E.ctx); }, [&] { return same(x, r_rot); });
        measure(
            "hmult", fresh3,
            [&] {
                ub::cmul(m, E.ct, *E.ctx);
                ub::relinearize_upmem(m, E.rk, *E.ctx);
                ub::rescale_upmem(m, *E.ctx);
            },
            [&] { return same(m, r_hm); });
        Ciphertext ev_o;
        measure("polyeval", [] {}, [&] { evalmod(E, true, ev_o); }, [&] { return same(ev_o, r_ev); });
        /* Conv last, on a fresh DPU set: its 58 rotation keys fill the key region */
        Ciphertext co;
        if (want("conv32"))
            lc::release();
        measure("conv32", [] {}, [&] { conv(E, true, co); }, [&] { return decode_err(E, co, r_conv) < 1e-6; });
        probe("end");
        auto &s = lc::stats();
        fprintf(
            stderr, "[tables] pool %u DPUs, k=%u, %lu key pushes, %lu key hits, %lu table pushes, %lu kernel loads\n",
            lc::pool_dpus(), lc::pool_slices(), (unsigned long)s.key_pushes, (unsigned long)s.key_hits,
            (unsigned long)s.table_pushes, (unsigned long)s.loads);
    }
    else if (mode == "convimg")
    {
        const int img = atoi(argv[3]);
        g_budget = argc > 4 ? atoi(argv[4]) : 2048;
        Env E(g_limbs, true, img);
        fprintf(stderr, "[paper] convimg %dx%d: T=%d t1=%d t2=%d\n", img, img, E.T, E.t1, E.t2);
        Ciphertext rc, o;
        double c_conv = timed([&] { conv(E, false, rc); });
        if (cpu)
            row("convimg", "seal", c_conv, false, true);
        setenv("HEPIM_LC_K", to_string(k_for(g_limbs, g_budget)).c_str(), 1);
        double cold = timed([&] { conv(E, true, o); });
        double e1 = decode_err(E, o, rc);
        row("convimg", "cold", cold, true, e1 < 1e-6);
        double warm = timed([&] { conv(E, true, o); });
        double e2 = decode_err(E, o, rc);
        row("convimg", "warm", warm, true, e2 < 1e-6);
        fprintf(stderr, "[paper] convimg relative decode error vs SEAL: %.2e / %.2e\n", e1, e2);
    }
    else if (mode == "convimg_split")
    {
        /* The Conv of conv() on an img x img input with its rotation keys generated in two phases,
           so that larger inputs fit host memory: the baby-step keys for the hoisted rotations, then
           the giant-step keys for the inner sums and the rotate-and-sum. Only the kernels are timed.
           A SEAL reference computed with the same keys checks the PIM result. */
        const int img = atoi(argv[3]);
        g_budget = argc > 4 ? atoi(argv[4]) : 2048;
        Env E(g_limbs, false, img);
        fprintf(stderr, "[paper] convimg_split %dx%d: T=%d t1=%d t2=%d\n", img, img, E.T, E.t1, E.t2);
        setenv("HEPIM_LC_K", to_string(k_for(g_limbs, g_budget)).c_str(), 1);
        vector<int> bs, gs, gsk;
        for (int i = 1; i < E.t1; i++)
            bs.push_back(i);
        for (int j = 0; j < E.t2; j++)
            gs.push_back(j * E.t1);
        for (int j = 1; j < E.t2; j++)
            gsk.push_back(j * E.t1);
        double tk = now_ms();
        E.kg->create_galois_keys(bs, E.gk);
        fprintf(stderr, "[paper] baby keys: %zu in %.0f ms\n", bs.size(), now_ms() - tk);
        vector<Ciphertext> hv, hv2;
        const double b_cold = timed([&] { ub::rotate_hoisted_upmem(E.ct, bs, E.gk, *E.ctx, hv); });
        vector<double> b_warm(3);
        for (auto &t : b_warm)
        {
            hv2.clear();
            t = timed([&] { ub::rotate_hoisted_upmem(E.ct, bs, E.gk, *E.ctx, hv2); });
        }
        vector<Ciphertext> rb(E.t1);
        rb[0] = E.ct;
        for (int i = 1; i < E.t1; i++)
        {
            rb[i] = E.ct;
            E.ev->rotate_vector_inplace(rb[i], i, E.gk);
        }
        const double eb = decode_err(E, hv2[E.t1 / 2 - 1], rb[E.t1 / 2]);
        fprintf(
            stderr, "[paper] baby phase: cold %.0f ms, warm %.0f / %.0f / %.0f ms, decode error %.2e\n", b_cold,
            b_warm[0], b_warm[1], b_warm[2], eb);
        E.gk = GaloisKeys();
        lc::release(); /* drop the DPU set and its resident baby keys before the giant keys */
        tk = now_ms();
        E.kg->create_galois_keys(gsk, E.gk);
        fprintf(stderr, "[paper] giant keys: %zu in %.0f ms\n", gsk.size(), now_ms() - tk);
        vector<Ciphertext> baby(E.t1);
        baby[0] = E.ct;
        for (int i = 1; i < E.t1; i++)
            baby[i] = hv2[i - 1];
        vector<const Ciphertext *> bp;
        for (auto &b : baby)
            bp.push_back(&b);
        vector<vector<const uint64_t *>> dg(E.t2);
        for (int j = 0; j < E.t2; j++)
            for (int i = 0; i < E.t1; i++)
            {
                const int d = j * E.t1 + i;
                dg[j].push_back(d < E.T ? E.pts[d % E.pts.size()].data() : nullptr);
            }
        Ciphertext o;
        auto giant = [&] {
            vector<Ciphertext> inner(E.t2, E.ct);
            lc::bsgs_inner(bp, dg, inner, *E.ctx);
            ub::rotate_sum_upmem(inner, gs, E.gk, *E.ctx, o);
        };
        const double g_cold = timed(giant);
        vector<double> g_warm(3);
        for (auto &t : g_warm)
            t = timed(giant);
        /* SEAL reference with the same diagonals and keys */
        vector<Ciphertext> giants;
        for (int j = 0; j < E.t2; j++)
        {
            vector<Ciphertext> terms;
            for (int i = 0; i < E.t1 && j * E.t1 + i < E.T; i++)
            {
                Ciphertext x = rb[i];
                E.ev->multiply_plain_inplace(x, E.pts[(j * E.t1 + i) % E.pts.size()]);
                terms.push_back(std::move(x));
            }
            Ciphertext inner;
            E.ev->add_many(terms, inner);
            if (j > 0)
                E.ev->rotate_vector_inplace(inner, j * E.t1, E.gk);
            giants.push_back(std::move(inner));
        }
        Ciphertext rc;
        E.ev->add_many(giants, rc);
        const double e = decode_err(E, o, rc);
        { /* explicit check: magnitudes and non-finite values of both outputs */
            auto dv = [&](const Ciphertext &c, double sc) {
                Ciphertext x = c;
                x.scale() = sc;
                Plaintext q;
                E.dec->decrypt(x, q);
                vector<double> v;
                E.enc->decode(q, v);
                return v;
            };
            vector<double> va = dv(o, rc.scale()), vb = dv(rc, rc.scale());
            size_t nf = 0;
            double mx = 0, ma = 0, er = 0;
            for (size_t i = 0; i < va.size(); i++)
            {
                if (!std::isfinite(va[i]) || !std::isfinite(vb[i]))
                {
                    nf++;
                    continue;
                }
                mx = max(mx, fabs(vb[i]));
                ma = max(ma, fabs(va[i]));
                er = max(er, fabs(va[i] - vb[i]));
            }
            fprintf(
                stderr, "[paper] check: max|SEAL| %.3e, max|PIM| %.3e, max|diff| %.3e, non-finite %zu, scale 2^%.1f\n",
                mx, ma, er, nf, log2(rc.scale()));
        }
        fprintf(
            stderr,
            "[paper] giant phase: cold %.0f ms, warm %.0f / %.0f / %.0f ms; Conv relative decode error vs SEAL %.2e\n",
            g_cold, g_warm[0], g_warm[1], g_warm[2], e);
        row("convimg_split", "cold", b_cold + g_cold, true, e < 1e-6);
        vector<double> w(3);
        for (int r = 0; r < 3; r++)
        {
            w[r] = b_warm[r] + g_warm[r];
            row("convimg_split", ("warm_r" + to_string(r)).c_str(), w[r], true, e < 1e-6);
        }
        sort(w.begin(), w.end());
        row("convimg_split", "warm_median", w[1], true, e < 1e-6);
    }
    else if (mode == "elem")
    {
        const size_t count = strtoul(argv[3], 0, 0);
        g_budget = argc > 4 ? atoi(argv[4]) : 2048;
        Env E(g_limbs, false);
        setenv("HEPIM_LC_K", to_string(k_for(g_limbs, g_budget)).c_str(), 1);
        const size_t N = E.N, L = E.L;
        vector<Ciphertext> cts(count, E.ct), ref, a;
        Plaintext pc; /* CAdd constant, NTT form at the data level */
        E.enc->encode(0.25, E.ct.parms_id(), E.ct.scale(), pc);
        const uint64_t s = 12345;
        auto check = [&] {
            bool ok = true;
            for (size_t i = 0; i < count; i++)
                ok = ok && same(a[i], ref[i]);
            return ok;
        };
        /* CAdd pairs the c0 limbs of two ciphertexts per row */
        auto cadd = [&] {
            vector<lc::Row> rows;
            for (size_t i = 0; i < count; i += 2)
                for (size_t l = 0; l < L; l++)
                {
                    lc::Row w;
                    w.q = &E.Q[l];
                    w.a0 = a[i].data(0) + l * N;
                    w.b0 = pc.data() + l * N;
                    if (i + 1 < count)
                    {
                        w.a1 = a[i + 1].data(0) + l * N;
                        w.b1 = pc.data() + l * N;
                    }
                    rows.push_back(w);
                }
            lc::ew(EW_ADD, rows, N, lc::groups_hint(*E.ctx));
        };
        auto smul = [&] {
            vector<lc::Row> rows;
            for (size_t i = 0; i < count; i++)
                for (size_t l = 0; l < L; l++)
                {
                    lc::Row w;
                    w.q = &E.Q[l];
                    w.a0 = a[i].data(0) + l * N;
                    w.a1 = a[i].data(1) + l * N;
                    w.s = s % E.Q[l].value();
                    rows.push_back(w);
                }
            lc::ew(EW_SMUL, rows, N, lc::groups_hint(*E.ctx));
        };
        /* CAdd: CPU reference, then the DPUs (warm-up call first) */
        ref = cts;
        double c_add = timed([&] {
            for (auto &c : ref)
                E.ev->add_plain_inplace(c, pc);
        });
        if (cpu)
            row("cadd_x", "seal", c_add, false, true);
        a = cts;
        cadd();
        a = cts;
        double t_add = timed(cadd);
        row("cadd_x", "warm", t_add, true, check());
        /* ScalarMul */
        ref = cts;
        double c_sm = timed([&] {
            for (auto &c : ref)
                for (size_t p = 0; p < 2; p++)
                    for (size_t l = 0; l < L; l++)
                        multiply_poly_scalar_coeffmod(
                            ConstCoeffIter(c.data(p) + l * N), N, s % E.Q[l].value(), E.Q[l],
                            CoeffIter(c.data(p) + l * N));
        });
        if (cpu)
            row("scalarmul_x", "seal", c_sm, false, true);
        a = cts;
        double t_sm = timed(smul);
        row("scalarmul_x", "warm", t_sm, true, check());
    }
    else
    {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 1;
    }
    return exit_code(g_failures);
}
