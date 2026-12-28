/* CPU baseline for the HE-PIM paper workloads, stock Microsoft SEAL 4.1.2.

   The workloads, parameters, and inputs are those of benchmarks/run_paper.cpp
   (the PIM driver), so the rows here are the same computation as its "seal"
   rows: N = 2^16, the chain {60, 59 x (limbs - 2), 60}, scale 2^50.

     conv32   MatVec: BSGS product of a dense matrix (896 diagonals) and a 32x32 input,
              with a complete key switching for every rotation
     conv32_hoist  the same MatVec with the algorithm of the PIM backend: one ModUp
              for all baby steps, fused inner sums, and one ModDown for all giant
              steps (hoisted_conv.h). Two more kinds of rows follow it:
                step,conv32_hoist,<part>,limbs,ms   parts of the last run
                check,conv32_hoist,limbs,<max abs error of the decrypted output>
     bconv    one ModUp of c1: INTT (L limbs), BConv Q -> P (|P| = L), NTT
     evalmod  degree-4 product tree with relinearization and rescale
     prim_*   rotate, pmul, hadd, cmul, relin, rescale, hmult (cmul+relin+rescale),
              ntt and intt (both polynomials, every limb), automorph (the Galois
              permutation of a rotation by one slot, both polynomials, no key switching)

   Usage: cpu_paper tab2 <limbs>             Table 4 operations on operands already in
                                             memory, no copy timed (ntt, intt, pmul, hadd,
                                             cmul, automorph, bconv; see main); warm-up, then
                                             REPS runs (default 11), CSV on stdout:
                                             tab2,<op>,limbs,threads,median_ms,min_ms,max_ms,n
          cpu_paper kernels <limbs>          one row per workload (warm-up, then
                                             the median of REPS runs, default 3;
                                             ONLY=<workload> runs one of them)
          cpu_paper convimg <limbs> <img> [hoist]
                                             Conv on an img x img input
          cpu_paper thru <limbs> <op> <threads> <iters>
                                             throughput of <op> with <threads>
                                             independent ciphertexts, one per
                                             thread, thread-local memory pools
   CSV on stdout: row,<workload>,limbs,threads,ms_per_op,ops_per_s */
#include "seal/seal.h"
#include "seal/util/galois.h"
#include "seal/util/ntt.h"
#include "seal/util/rns.h"
#include "hoisted_conv.h"
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

using namespace std;
using namespace seal;
using namespace seal::util;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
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
    vector<Modulus> Q, P;
    Ciphertext ct;
    vector<Plaintext> pts;
    vector<double> v; /* the slots of ct */
    double scale = pow(2.0, 50);
    int T = 896, t1 = 30, t2 = 30;

    /* galois: 0 none, 1 the BSGS steps of the Conv, 2 step 1 only */
    Env(size_t limbs_, int galois, int img = 32) : limbs(limbs_)
    {
        T = (img - 4) * img;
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
        auto primes = CoeffModulus::Create(N, all);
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
        if (galois == 1)
        {
            vector<int> steps;
            for (int i = 1; i < t1; i++)
                steps.push_back(i);
            for (int j = 1; j < t2; j++)
                steps.push_back(j * t1);
            kg->create_galois_keys(steps, gk);
        }
        else if (galois == 2)
            kg->create_galois_keys(vector<int>{ 1 }, gk);
        fprintf(stderr, "[cpu] limbs=%zu L=%zu keygen %.0f ms\n", limbs, L, now_ms() - t0);
        ev.reset(new Evaluator(*ctx));
        enc.reset(new CKKSEncoder(*ctx));
        Encryptor e(*ctx, pk);
        v.resize(enc->slot_count());
        for (size_t i = 0; i < v.size(); i++)
            v[i] = 0.001 * (double)(i % 997);
        Plaintext p;
        enc->encode(v, scale, p);
        e.encrypt(p, ct);
        for (int d = 0; d < t1; d++)
        {
            vector<double> w(enc->slot_count(), 0.01 * (d + 1));
            Plaintext q;
            enc->encode(w, scale, q);
            pts.push_back(q);
        }
    }
};

static void conv(Env &E, Ciphertext &out)
{
    vector<Ciphertext> baby(E.t1);
    baby[0] = E.ct;
    for (int i = 1; i < E.t1; i++)
    {
        baby[i] = E.ct;
        E.ev->rotate_vector_inplace(baby[i], i, E.gk);
    }
    vector<Ciphertext> giants;
    for (int j = 0; j < E.t2; j++)
    {
        vector<Ciphertext> terms;
        for (int i = 0; i < E.t1 && j * E.t1 + i < E.T; i++)
        {
            Ciphertext x = baby[i];
            E.ev->multiply_plain_inplace(x, E.pts[(j * E.t1 + i) % E.pts.size()]);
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

static vector<int> bsgs_steps(const Env &E)
{
    vector<int> s;
    for (int i = 1; i < E.t1; i++)
        s.push_back(i);
    for (int j = 1; j < E.t2; j++)
        s.push_back(j * E.t1);
    return s;
}

/* the diagonals d = j t1 + i of conv() */
static vector<const Plaintext *> diagonals(const Env &E)
{
    vector<const Plaintext *> d(E.T);
    for (int k = 0; k < E.T; k++)
        d[k] = &E.pts[k % E.pts.size()];
    return d;
}

static void report_hoist(Env &E, const char *w, const hoisted::Steps &s, const Ciphertext &out)
{
    const pair<const char *, double> part[] = {
        { "modup", s.modup }, { "baby", s.baby }, { "inner", s.inner }, { "giant", s.giant }, { "moddown", s.moddown }
    };
    for (auto &p : part)
        printf("step,%s,%s,%zu,%.3f\n", w, p.first, E.limbs, p.second);
    /* slot s of Conv is the sum over the T diagonals d of w_d * v[s + d] */
    Plaintext p;
    vector<double> got;
    Decryptor(*E.ctx, E.kg->secret_key()).decrypt(out, p);
    E.enc->decode(p, got);
    double err = 0;
    for (size_t k = 0; k < got.size(); k++)
    {
        double e = 0;
        for (int d = 0; d < E.T; d++)
            e += 0.01 * (d % E.t1 + 1) * E.v[(k + d) % got.size()];
        err = max(err, fabs(got[k] - e));
    }
    printf("check,%s,%zu,%.3e\n", w, E.limbs, err);
    fflush(stdout);
}

static void bconv_sub(Env &E, vector<uint64_t> &y)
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
    for (size_t l = 0; l < L; l++)
        inverse_ntt_negacyclic_harvey(CoeffIter(x.data() + l * N), qt[l]);
    auto pool = MemoryManager::GetPool();
    RNSBase ib(E.Q, pool), ob(E.P, pool);
    BaseConverter bc(ib, ob, pool);
    bc.fast_convert_array(ConstRNSIter(x.data(), N), RNSIter(y.data(), N), pool);
    for (size_t j = 0; j < K; j++)
        ntt_negacyclic_harvey(CoeffIter(y.data() + j * N), *pt[j]);
}

static const vector<double> ROOTS{ 0.3, -0.6, 1.1, 0.2 };

static void evalmod(Env &E, Ciphertext &out)
{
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
            E.ev->rescale_to_next_inplace(lv.back());
            nx.push_back(lv.back());
        }
        lv = nx;
    }
    out = lv[0];
}

/* one operation on thread-private data; returns nothing, mutates its state */
struct OpState
{
    Ciphertext a, m, c; /* c: E.ct in coefficient form */
    MemoryPoolHandle pool;
};

static function<void(OpState &)> op_of(Env &E, const string &op)
{
    if (op == "rotate")
        return [&E](OpState &s) {
            Ciphertext x = E.ct;
            E.ev->rotate_vector_inplace(x, 1, E.gk, s.pool);
        };
    if (op == "relin")
        return [&E](OpState &s) {
            Ciphertext x = s.m;
            E.ev->relinearize_inplace(x, E.rk, s.pool);
        };
    if (op == "rescale")
        return [&E](OpState &s) {
            Ciphertext x;
            E.ev->rescale_to_next(E.ct, x, s.pool);
        };
    if (op == "pmul")
        return [&E](OpState &s) {
            Ciphertext x = E.ct;
            E.ev->multiply_plain_inplace(x, E.pts[0], s.pool);
        };
    if (op == "hadd")
        return [&E](OpState &s) {
            Ciphertext x = E.ct;
            E.ev->add_inplace(x, E.ct);
        };
    if (op == "cmul")
        return [&E](OpState &s) {
            Ciphertext x;
            E.ev->multiply(E.ct, E.ct, x, s.pool);
        };
    if (op == "ntt")
        return [&E](OpState &s) {
            Ciphertext x = s.c;
            E.ev->transform_to_ntt_inplace(x);
        };
    if (op == "intt")
        return [&E](OpState &s) {
            Ciphertext x = E.ct;
            E.ev->transform_from_ntt_inplace(x);
        };
    if (op == "automorph")
        return [&E](OpState &s) {
            auto cd = E.ctx->get_context_data(E.ct.parms_id());
            auto gt = cd->galois_tool();
            const uint32_t elt = gt->get_elt_from_step(1);
            const size_t L = cd->parms().coeff_modulus().size();
            Ciphertext x = E.ct;
            for (size_t c = 0; c < 2; c++)
                gt->apply_galois_ntt(ConstRNSIter(E.ct.data(c), E.N), L, elt, RNSIter(x.data(c), E.N));
        };
    if (op == "hmult")
        return [&E](OpState &s) {
            Ciphertext x;
            E.ev->multiply(E.ct, E.ct, x, s.pool);
            E.ev->relinearize_inplace(x, E.rk, s.pool);
            E.ev->rescale_to_next_inplace(x, s.pool);
        };
    fprintf(stderr, "unknown op %s\n", op.c_str());
    exit(1);
}

/* perf stat --control fifo:<ctl>,<ack> -D -1: count only the measured runs
   (env PERF_CTL and PERF_ACK name the two fifos) */
static void perf_ctl(const char *cmd)
{
    static int ctl = -2, ack = -1;
    if (ctl == -2)
    {
        const char *c = getenv("PERF_CTL"), *a = getenv("PERF_ACK");
        ctl = c ? open(c, O_WRONLY) : -1;
        ack = a ? open(a, O_RDONLY) : -1;
    }
    if (ctl < 0)
        return;
    if (write(ctl, cmd, strlen(cmd)) < 0)
        return;
    char buf[16];
    if (ack >= 0 && read(ack, buf, sizeof buf) < 0)
        return;
}

static void row(const char *w, size_t limbs, int threads, double ms_per_op, double ops_per_s)
{
    printf("row,%s,%zu,%d,%.3f,%.4f\n", w, limbs, threads, ms_per_op, ops_per_s);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    const string mode = argc > 1 ? argv[1] : "";
    const int needed = mode == "tab2" || mode == "kernels" ? 3 : mode == "convimg" ? 4 : mode == "thru" ? 6 : 0;
    if (!needed || argc < needed)
    {
        fprintf(
            stderr, "usage: cpu_paper tab2 <limbs>\n"
                    "       cpu_paper kernels <limbs>\n"
                    "       cpu_paper convimg <limbs> <img> [hoist]\n"
                    "       cpu_paper thru <limbs> <op> <threads> <iters>\n");
        return 1;
    }
    const size_t limbs = strtoul(argv[2], 0, 0);
    if (mode != "tab2")
        printf("#row,workload,limbs,threads,ms_per_op,ops_per_s\n");
    const int reps = getenv("REPS") ? atoi(getenv("REPS")) : 3;
    const string only = getenv("ONLY") ? getenv("ONLY") : "";
    auto want = [&](const char *w) {
        return only.empty() || only == w;
    };
    /* warm-up, then the median of reps runs */
    auto measure = [&](const char *w, function<void()> f, int r) {
        if (!want(w))
            return;
        f();
        vector<double> t;
        perf_ctl("enable\n");
        for (int i = 0; i < r; i++)
        {
            double t0 = now_ms();
            f();
            t.push_back(now_ms() - t0);
        }
        perf_ctl("disable\n");
        sort(t.begin(), t.end());
        const double med = t[t.size() / 2];
        row(w, limbs, 1, med, 1000.0 / med);
    };

    if (mode == "kernels")
    {
        const bool needs_bsgs = only.empty() || only == "conv32" || only == "conv32_hoist";
        Env E(limbs, needs_bsgs ? 1 : 2);
        Ciphertext o, m;
        vector<uint64_t> y;
        measure("conv32", [&] { conv(E, o); }, 1);
        measure("bconv", [&] { bconv_sub(E, y); }, reps);
        measure("evalmod", [&] { evalmod(E, o); }, reps);
        OpState s;
        s.pool = MemoryManager::GetPool();
        E.ev->multiply(E.ct, E.ct, s.m);
        E.ev->transform_from_ntt(E.ct, s.c);
        for (const char *op :
             { "rotate", "pmul", "hadd", "cmul", "relin", "rescale", "hmult", "ntt", "intt", "automorph" })
        {
            const string w = string("prim_") + op;
            auto f = op_of(E, op);
            measure(w.c_str(), [&] { f(s); }, reps);
        }
        if (want("conv32_hoist"))
        { /* last, because it permutes the rotation keys in place */
            hoisted::permute_keys(*E.ctx, E.gk, bsgs_steps(E));
            hoisted::Conv hconv(*E.ctx, E.ct, E.gk);
            const auto diag = diagonals(E);
            measure("conv32_hoist", [&] { hconv(diag, E.t1, o); }, reps);
            report_hoist(E, "conv32_hoist", hconv.steps, o);
        }
    }
    else if (mode == "tab2")
    {
        /* Table 4 operations at the top data level (L primes), each on operands already in
           memory, in place where SEAL allows it so that no ciphertext copy is timed:
             ntt        Evaluator::transform_to_ntt_inplace of a ciphertext (2 polynomials x L)
             intt       Evaluator::transform_from_ntt_inplace of the same
             pmul       Evaluator::multiply_plain_inplace, ciphertext x plaintext, NTT form
                        (the scale is reset before each call, so it does not grow)
             hadd       Evaluator::add_inplace of two ciphertexts
             cmul       Evaluator::multiply_inplace of two ciphertexts, into three polynomials
             automorph  GaloisTool::apply_galois_ntt of one polynomial (c0, L limbs), rotation
                        by one slot, out of place, no key switching
             bconv      BaseConverter::fast_convert_array of c1 in coefficient form from the
                        L data primes Q to the |P| = L extra primes, no NTT/INTT */
        const int r = getenv("REPS") ? atoi(getenv("REPS")) : 11;
        Env E(limbs, 0);
        const size_t N = E.N, L = E.L, K = E.P.size();
        fprintf(stderr, "[cpu] tab2 L=%zu K=%zu reps=%d\n", L, K, r);
        printf("#tab2,workload,limbs,threads,median_ms,min_ms,max_ms,n\n");
        auto stats = [&](
                         const char *w, function<void()> f, function<void()> prepare = [] {}) {
            if (!want(w))
                return;
            prepare();
            f();
            vector<double> t;
            for (int i = 0; i < r; i++)
            {
                prepare(); /* neither timed nor counted */
                perf_ctl("enable\n");
                double t0 = now_ms();
                f();
                t.push_back(now_ms() - t0);
                perf_ctl("disable\n");
            }
            sort(t.begin(), t.end());
            printf("tab2,%s,%zu,1,%.3f,%.3f,%.3f,%d\n", w, limbs, t[t.size() / 2], t.front(), t.back(), r);
            fflush(stdout);
        };
        Ciphertext c, x, y = E.ct;
        E.ev->transform_from_ntt(E.ct, c); /* E.ct in coefficient form */
        x = c;
        stats("ntt", [&] {
            x.is_ntt_form() = false;
            E.ev->transform_to_ntt_inplace(x);
        });
        stats("intt", [&] {
            x.is_ntt_form() = true;
            E.ev->transform_from_ntt_inplace(x);
        });
        stats("pmul", [&] {
            y.scale() = E.scale;
            E.ev->multiply_plain_inplace(y, E.pts[0]);
        });
        Ciphertext sum = E.ct, prod;
        stats("hadd", [&] { E.ev->add_inplace(sum, E.ct); });
        stats("cmul", [&] { E.ev->multiply_inplace(prod, E.ct); }, [&] { prod = E.ct; });
        auto gt = E.ctx->first_context_data()->galois_tool();
        const uint32_t elt = gt->get_elt_from_step(1);
        vector<uint64_t> z(L * N);
        stats("automorph", [&] { gt->apply_galois_ntt(ConstRNSIter(E.ct.data(0), N), L, elt, RNSIter(z.data(), N)); });
        auto pool = MemoryManager::GetPool();
        RNSBase ib(E.Q, pool), ob(E.P, pool);
        BaseConverter bc(ib, ob, pool);
        vector<uint64_t> xb(c.data(1), c.data(1) + L * N), yb(K * N);
        stats("bconv", [&] { bc.fast_convert_array(ConstRNSIter(xb.data(), N), RNSIter(yb.data(), N), pool); });
    }
    else if (mode == "convimg")
    {
        const int img = atoi(argv[3]);
        const bool hoist = argc > 4 && string(argv[4]) == "hoist";
        Env E(limbs, 1, img);
        if (hoist)
            hoisted::permute_keys(*E.ctx, E.gk, bsgs_steps(E));
        hoisted::Conv hconv(*E.ctx, E.ct, E.gk);
        const auto diag = diagonals(E);
        Ciphertext o;
        double t0 = now_ms();
        if (hoist)
            hconv(diag, E.t1, o);
        else
            conv(E, o);
        const double t = now_ms() - t0;
        const string w = "convimg" + to_string(img) + (hoist ? "_hoist" : "");
        row(w.c_str(), limbs, 1, t, 1000.0 / t);
        if (hoist)
            report_hoist(E, w.c_str(), hconv.steps, o);
    }
    else if (mode == "thru")
    {
        const string op = argv[3];
        const int threads = atoi(argv[4]), iters = atoi(argv[5]);
        Env E(limbs, op == "rotate" ? 2 : 0);
        auto f = op_of(E, op);
        vector<OpState> st(threads);
        for (auto &s : st)
        {
            s.pool = MemoryPoolHandle::New();
            E.ev->multiply(E.ct, E.ct, s.m, s.pool);
        }
        omp_set_num_threads(threads);
#pragma omp parallel
        f(st[omp_get_thread_num()]); /* warm-up: fills every thread's memory pool */
        double t0 = now_ms();
#pragma omp parallel
        {
            OpState &s = st[omp_get_thread_num()];
            for (int i = 0; i < iters; i++)
                f(s);
        }
        const double t = now_ms() - t0;
        const double ops = (double)threads * iters;
        row(("thru_" + op).c_str(), limbs, threads, t / iters, ops / (t / 1000.0));
    }
    return 0;
}
