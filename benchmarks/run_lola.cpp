/* LoLA-x^2 (MNIST) end to end on the split-limb PIM backend, against the
   identical SEAL pipeline on the host CPU as reference.

   Topology:
     conv 5x5, 5 output maps   BSGS over T = 896 Toeplitz diagonals of a 32x32
                               input; the baby rotations are shared by the 5 maps
     x^2 on each of the 5 maps CMul + relinearize + rescale
     dense 845 -> 100          BSGS over T = 1024 diagonals split over the 5
                               ciphertexts (205 each), partial sums added
     x^2                       CMul + relinearize + rescale
     dense 100 -> 10           BSGS over T = 128 diagonals
   Every linear layer is followed by a rescale, so the network consumes five
   levels and needs six data primes: the chain is {60, 59 x 5, 60} (7 limbs,
   the last one special).

   On PIM every linear layer runs as Conv: hoisted baby-step
   rotations (one ModUp), DPU-resident inner sums (lc::bsgs_inner), and the
   giant steps rotated and summed with one deferred ModDown (rotate_sum_upmem).
   Weights are synthetic; the check is that the PIM pipeline decrypts to the
   same values as the SEAL pipeline (relative error), since hoisting and the
   deferred ModDown are noise-equivalent, not bit-identical.

   Usage: seal_lola [reps]      CSV on stdout:
     row,lola,<layer>,pim_ms,cpu_ms      per layer and total
     check,lola,<rel_err>,<PASS|FAIL> */
#include "seal/seal.h"
#include "seal/upmem/host/lc_layout.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>
using namespace std;
using namespace seal;

namespace seal { namespace upmem { namespace upmem_backend {
void hadd(Ciphertext &, const Ciphertext &, size_t, const SEALContext &, Ciphertext &, const size_t);
void upmem_ckks_multiply_3poly(Ciphertext &, const Ciphertext &, const SEALContext &, Ciphertext &, const size_t);
void relinearize_upmem(Ciphertext &, const RelinKeys &, const SEALContext &);
void rescale_upmem(Ciphertext &, const SEALContext &);
void rotate_upmem(Ciphertext &, int, const GaloisKeys &, const SEALContext &);
void rotate_hoisted_upmem(
    const Ciphertext &, const vector<int> &, const GaloisKeys &, const SEALContext &, vector<Ciphertext> &);
void rotate_sum_upmem(
    const vector<Ciphertext> &, const vector<int> &, const GaloisKeys &, const SEALContext &, Ciphertext &);
}}} // namespace seal::upmem::upmem_backend
namespace ub = seal::upmem::upmem_backend;
namespace lc = seal::upmem::upmem_backend::lc;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

/* time inside the key-switching calls of the PIM path (rotations and relinearization) */
static double g_ks_ms = 0;
#define KS(call)                   \
    do                             \
    {                              \
        double k0_ = now_ms();     \
        call;                      \
        g_ks_ms += now_ms() - k0_; \
    } while (0)

static const size_t N = 65536, LIMBS = 7;

struct Env
{
    unique_ptr<SEALContext> ctx;
    unique_ptr<KeyGenerator> kg;
    RelinKeys rk;
    GaloisKeys gk;
    unique_ptr<Evaluator> ev;
    unique_ptr<CKKSEncoder> enc;
    unique_ptr<Decryptor> dec;
    Ciphertext x;
    double scale;
};

static void bsgs_dims(int T, int &t1, int &t2)
{
    t1 = (int)ceil(sqrt((double)T));
    t2 = (T + t1 - 1) / t1;
}

/* t1 distinct synthetic diagonals per map, encoded at the level of `at` with
   the ciphertext's scale, reused across giant steps (as in Conv) */
/* positive weights a * [0.5, 1.5) with a = gain / T keep every layer's output
   near 0.1, far above the CKKS noise and below the headroom of the last level */
static vector<vector<Plaintext>> make_diags(Env &E, const Ciphertext &at, int T, int maps, int seed, double gain)
{
    int t1, t2;
    bsgs_dims(T, t1, t2);
    vector<vector<Plaintext>> d(maps);
    for (int m = 0; m < maps; m++)
        for (int i = 0; i < t1; i++)
        {
            vector<double> w(E.enc->slot_count());
            for (size_t s = 0; s < w.size(); s++)
                w[s] = gain / T * (0.5 + (double)((s * 7 + i * 13 + m * 29 + seed * 31) % 17) / 17.0);
            Plaintext p;
            E.enc->encode(w, at.parms_id(), E.scale, p);
            d[m].push_back(p);
        }
    return d;
}

/* BSGS linear layer of T diagonals on x, one output per map (baby rotations shared) */
static void bsgs(
    Env &E, bool pim, const Ciphertext &x, int T, const vector<vector<Plaintext>> &diags, vector<Ciphertext> &outs)
{
    int t1, t2;
    bsgs_dims(T, t1, t2);
    const int maps = (int)diags.size();
    vector<Ciphertext> baby(t1);
    baby[0] = x;
    if (pim)
    {
        vector<int> st;
        for (int i = 1; i < t1; i++)
            st.push_back(i);
        vector<Ciphertext> hv;
        KS(ub::rotate_hoisted_upmem(x, st, E.gk, *E.ctx, hv));
        for (int i = 1; i < t1; i++)
            baby[i] = hv[i - 1];
    }
    else
        for (int i = 1; i < t1; i++)
        {
            baby[i] = x;
            E.ev->rotate_vector_inplace(baby[i], i, E.gk);
        }
    outs.assign(maps, Ciphertext());
    for (int m = 0; m < maps; m++)
    {
        const vector<Plaintext> &pd = diags[m];
        if (pim)
        {
            vector<const Ciphertext *> bp;
            for (auto &b : baby)
                bp.push_back(&b);
            vector<vector<const uint64_t *>> dg(t2);
            for (int j = 0; j < t2; j++)
                for (int i = 0; i < t1; i++)
                {
                    const int d = j * t1 + i;
                    dg[j].push_back(d < T ? pd[i % pd.size()].data() : nullptr);
                }
            vector<Ciphertext> inner(t2, x);
            lc::bsgs_inner(bp, dg, inner, *E.ctx);
            vector<int> gs;
            for (int j = 0; j < t2; j++)
                gs.push_back(j * t1);
            KS(ub::rotate_sum_upmem(inner, gs, E.gk, *E.ctx, outs[m]));
        }
        else
        {
            vector<Ciphertext> giants;
            for (int j = 0; j < t2; j++)
            {
                vector<Ciphertext> terms;
                for (int i = 0; i < t1 && j * t1 + i < T; i++)
                {
                    Ciphertext y = baby[i];
                    E.ev->multiply_plain_inplace(y, pd[i % pd.size()]);
                    terms.push_back(std::move(y));
                }
                Ciphertext inner;
                E.ev->add_many(terms, inner);
                if (j > 0)
                    E.ev->rotate_vector_inplace(inner, j * t1, E.gk);
                giants.push_back(std::move(inner));
            }
            E.ev->add_many(giants, outs[m]);
        }
        outs[m].scale() = x.scale() * pd[0].scale();
    }
}

static void rescale(Env &E, bool pim, Ciphertext &c)
{
    if (pim)
        ub::rescale_upmem(c, *E.ctx);
    else
        E.ev->rescale_to_next_inplace(c);
}

static void square(Env &E, bool pim, Ciphertext &c)
{
    if (pim)
    {
        Ciphertext a = c;
        a.resize(*E.ctx, c.parms_id(), 3);
        Ciphertext unused;
        ub::upmem_ckks_multiply_3poly(a, c, *E.ctx, unused, 1);
        a.scale() = c.scale() * c.scale();
        KS(ub::relinearize_upmem(a, E.rk, *E.ctx));
        ub::rescale_upmem(a, *E.ctx);
        c = a;
    }
    else
    {
        E.ev->square_inplace(c);
        E.ev->relinearize_inplace(c, E.rk);
        E.ev->rescale_to_next_inplace(c);
    }
}

struct Layers
{
    double t[5] = { 0, 0, 0, 0, 0 };
};

/* LOLA_DEBUG=1: keep the first output ciphertext of every layer for a per-layer check */
static bool g_debug = getenv("LOLA_DEBUG") && atoi(getenv("LOLA_DEBUG")) > 0;
static vector<Ciphertext> *g_snap = nullptr;

static void snap(const Ciphertext &c)
{
    if (g_snap)
        g_snap->push_back(c);
}

/* the whole network; diagonals are built outside the timed region */
static Ciphertext lola(
    Env &E, bool pim, Layers &L, const vector<vector<Plaintext>> &d1, const vector<vector<Plaintext>> &d2,
    const vector<vector<Plaintext>> &d3)
{
    double t = now_ms();
    vector<Ciphertext> maps;
    bsgs(E, pim, E.x, 896, d1, maps); /* conv, 5 maps */
    for (auto &m : maps)
        rescale(E, pim, m);
    L.t[0] += now_ms() - t;
    snap(maps[0]);
    t = now_ms();
    for (auto &m : maps)
        square(E, pim, m);
    L.t[1] += now_ms() - t;
    snap(maps[0]);
    t = now_ms();
    Ciphertext h; /* dense 845 -> 100: 205 diagonals on each of the 5 maps, partial sums added */
    for (size_t c = 0; c < maps.size(); c++)
    {
        vector<Ciphertext> part;
        bsgs(E, pim, maps[c], 205, vector<vector<Plaintext>>{ d2[c] }, part);
        if (c == 0)
            h = part[0];
        else if (pim)
            ub::hadd(h, part[0], 2, *E.ctx, h, 1);
        else
            E.ev->add_inplace(h, part[0]);
    }
    rescale(E, pim, h);
    L.t[2] += now_ms() - t;
    snap(h);
    t = now_ms();
    square(E, pim, h);
    L.t[3] += now_ms() - t;
    snap(h);
    t = now_ms();
    vector<Ciphertext> o; /* dense 100 -> 10 */
    bsgs(E, pim, h, 128, d3, o);
    rescale(E, pim, o[0]);
    L.t[4] += now_ms() - t;
    snap(o[0]);
    return o[0];
}

int main(int argc, char **argv)
{
    const int reps = argc > 1 ? atoi(argv[1]) : 1;
    Env E;
    vector<int> bits{ 60 };
    for (size_t i = 0; i + 2 < LIMBS; i++)
        bits.push_back(59);
    bits.push_back(60);
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, bits));
    E.ctx.reset(new SEALContext(parms, true, sec_level_type::none));
    /* scale = the 59-bit primes, so each rescale keeps the scale near 2^59 */
    E.scale = (double)E.ctx->first_context_data()->parms().coeff_modulus().back().value();
    double t0 = now_ms();
    E.kg.reset(new KeyGenerator(*E.ctx));
    PublicKey pk;
    E.kg->create_public_key(pk);
    E.kg->create_relin_keys(E.rk);
    vector<int> steps;
    for (int T : { 896, 205, 128 })
    {
        int t1, t2;
        bsgs_dims(T, t1, t2);
        for (int i = 1; i < t1; i++)
            steps.push_back(i);
        for (int j = 1; j < t2; j++)
            steps.push_back(j * t1);
    }
    sort(steps.begin(), steps.end());
    steps.erase(unique(steps.begin(), steps.end()), steps.end());
    E.kg->create_galois_keys(steps, E.gk);
    E.dec.reset(new Decryptor(*E.ctx, E.kg->secret_key()));
    E.ev.reset(new Evaluator(*E.ctx));
    E.enc.reset(new CKKSEncoder(*E.ctx));
    fprintf(stderr, "[lola] N=%zu limbs=%zu keygen %.0f ms, %zu galois keys\n", N, LIMBS, now_ms() - t0, steps.size());

    Encryptor enc(*E.ctx, pk);
    vector<double> img(E.enc->slot_count(), 0.0);
    for (size_t i = 0; i < 32 * 32; i++)
        img[i] = 0.5 * (double)((i * 37) % 255) / 255.0; /* zero-padded 28x28 in 32x32 */
    Plaintext p;
    E.enc->encode(img, E.scale, p);
    enc.encrypt(p, E.x);

    /* diagonals at the level each layer runs at */
    auto level_after = [&](int rescales) {
        Ciphertext c = E.x;
        for (int r = 0; r < rescales; r++)
            E.ev->mod_switch_to_next_inplace(c);
        return c;
    };
    auto d1 = make_diags(E, level_after(0), 896, 5, 1, 1.0);
    vector<vector<Plaintext>> d2;
    for (int c = 0; c < 5; c++)
        d2.push_back(make_diags(E, level_after(2), 205, 1, 10 + c, 1.0)[0]);
    auto d3 = make_diags(E, level_after(4), 128, 1, 20, 1.0);

    printf("#row,net,layer,pim_ms,cpu_ms\n");
    Layers Lp, Lc;
    Ciphertext op, oc;
    auto decode = [&](Ciphertext c, double scale) {
        Plaintext q;
        c.scale() = scale;
        E.dec->decrypt(c, q);
        vector<double> v;
        E.enc->decode(q, v);
        return v;
    };
    if (g_debug)
    {
        /* plaintext reference of the input, then both pipelines layer by layer */
        vector<Ciphertext> sp, sc;
        Layers dl;
        g_snap = &sp;
        lola(E, true, dl, d1, d2, d3);
        g_snap = &sc;
        lola(E, false, dl, d1, d2, d3);
        g_snap = nullptr;
        const char *nm[5] = { "conv", "square5", "dense1", "square1", "dense2" };
        auto vx = decode(E.x, E.x.scale());
        double mx = 0;
        for (double v : vx)
            mx = max(mx, fabs(v));
        fprintf(
            stderr, "[dbg] input level=%zu scale=2^%.2f max=%.3e\n", E.x.coeff_modulus_size(), log2(E.x.scale()), mx);
        for (size_t i = 0; i < sc.size(); i++)
        {
            auto vc = decode(sc[i], sc[i].scale()), vp = decode(sp[i], sc[i].scale());
            double e = 0, m = 1e-30;
            for (size_t k = 0; k < vc.size(); k++)
            {
                e = max(e, fabs(vc[k] - vp[k]));
                m = max(m, fabs(vc[k]));
            }
            fprintf(
                stderr, "[dbg] %-8s level=%zu scale_cpu=2^%.2f scale_pim=2^%.2f max_cpu=%.3e max_diff=%.3e\n", nm[i],
                sc[i].coeff_modulus_size(), log2(sc[i].scale()), log2(sp[i].scale()), m, e);
        }
        return 0;
    }
    lola(E, true, Lp, d1, d2, d3); /* warm-up: DPU allocation, kernel load, table and key pushes */
    Lp = Layers();
    g_ks_ms = 0;
    for (int r = 0; r < reps; r++)
        op = lola(E, true, Lp, d1, d2, d3);
    const double ks_pim = g_ks_ms / reps;
    for (int r = 0; r < reps; r++)
        oc = lola(E, false, Lc, d1, d2, d3);
    const char *names[5] = { "conv5x5_5maps", "square_5", "dense_845_100", "square_1", "dense_100_10" };
    double tp = 0, tc = 0;
    for (int i = 0; i < 5; i++)
    {
        printf("row,lola,%s,%.1f,%.1f\n", names[i], Lp.t[i] / reps, Lc.t[i] / reps);
        tp += Lp.t[i] / reps;
        tc += Lc.t[i] / reps;
    }
    printf("row,lola,total,%.1f,%.1f\n", tp, tc);
    printf("ks,lola,pim_keyswitch_ms,%.1f\n", ks_pim);

    Plaintext a, b;
    Ciphertext x = op;
    x.scale() = oc.scale();
    E.dec->decrypt(x, a);
    E.dec->decrypt(oc, b);
    vector<double> va, vb;
    E.enc->decode(a, va);
    E.enc->decode(b, vb);
    double err = 0, mag = 1e-30;
    for (size_t i = 0; i < va.size(); i++)
    {
        err = max(err, fabs(va[i] - vb[i]));
        mag = max(mag, fabs(vb[i]));
    }
    const double rel = err / mag;
    printf("check,lola,%.3e,%s,level=%zu,mag=%.3e\n", rel, rel < 1e-3 ? "PASS" : "FAIL", oc.coeff_modulus_size(), mag);
    return 0;
}
