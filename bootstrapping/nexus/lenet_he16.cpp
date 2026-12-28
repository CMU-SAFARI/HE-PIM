/* LeNet-5 with approximate ReLU, end to end under CKKS with bootstrapping.

   Parameters are those of NEXUS at its original degree: N = 2^16, 2^14
   sparse slots (every vector repeats with period 16384), Hamming weight 192,
   primes {51, 46 x 15, 51 x 14, 51 special}, scale 2^46. The network works in
   the 16 levels below the bootstrapping levels and bootstraps once with the
   NEXUS bootstrapper (Bootstrapper::bootstrap_3).

   Topology on one 32x32 (zero-padded MNIST-size) image, one ciphertext per layer:
     conv1 5x5, 1 -> 6 maps          150 diagonals     1 level
     ReLU                            0.5x + q(x^2)     5 levels
     avg-pool 2x2                    2 rotations       (1/4 folded into conv2)
     conv2 5x5, 6 -> 16 maps         800 diagonals     1 level
     ReLU                                              5 levels
     avg-pool 2x2                    2 rotations       (1/4 folded into fc1)
     fc1 400 -> 120                  2724 diagonals    1 level
     bootstrapping (NEXUS)
     ReLU                                              5 levels
     fc2 120 -> 84                   203 diagonals     1 level
     ReLU                                              5 levels
     fc3 84 -> 10                    93 diagonals      1 level
   ReLU(x) is approximated by 0.5 x + sum_k a_k x^(2k), k <= 4 (Chebyshev-weighted
   least squares of |x| on [-1, 1], max error 0.037), evaluated by Horner in x^2.
   Weights are synthetic, with the absolute weights of every output summing to
   0.9 so that every value stays in [-1, 1] as bootstrapping requires.

   Every linear layer is a baby-step giant-step (BSGS) diagonal product. On the
   PIM system (built with USE_UPMEM) it uses the kernels of Conv: hoisted
   baby rotations, DPU-resident inner sums (lc::bsgs_inner), and the giant
   steps rotated and summed with one ModDown (rotate_sum_upmem). Every other
   operation, including all of bootstrapping, goes through SEAL's Evaluator with
   the dispatch switch on, so it also runs on the DPUs. On the CPU the same
   program uses SEAL's rotate_vector, multiply_plain, and add_many. With
   `hoist`, the linear layers on the CPU use the algorithm of the PIM system
   (hoisted_conv.h), and every other operation is unchanged.

   The decrypted output is checked against the same network evaluated on
   cleartext vectors in double precision.

   Usage: lenet_he16 [warmup 0|1] [timed reps] [hoist]
   CSV on stdout (the network is lenet_hoist instead of lenet with `hoist`):
     row,lenet,<layer>,<ms>                   per layer and total
     ks,lenet,<keyswitch_ms>,<boot_ms>,<boot_keyswitch_ms>      (PIM only)
     pim,lenet,<dpu_ms>,<xfer_ms>,<host_ms>,<encode_ms>         (PIM only)
     check,lenet,<fc1_err>,<boot_err>,<final_rel_err>,<PASS|FAIL>,<final_mag> */
#include <NTL/RR.h>
#include <seal/seal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <malloc.h>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "Bootstrapper.h"
#include "hoisted_conv.h"

#if USE_UPMEM
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/host/upmem_backend.h"
#include "seal/upmem/host/bench.h"
namespace ub = seal::upmem::upmem_backend;
namespace lc = seal::upmem::upmem_backend::lc;
#endif

using namespace std;
using namespace seal;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

static const int P = 16384; /* sparse slots: every vector has period P */
static const size_t SLOTS = 32768;

/* ReLU(x) ~ 0.5 x + sum_k A[k] x^(2k), A = c/2 for |x| ~ sum_k c_k x^(2k) */
static const double C_ABS[5] = { 0.07463542, 2.69641896, -4.96091223, 5.17752238, -1.98814863 };

static double A(int k) { return 0.5 * C_ABS[k]; }

struct Ctx
{
    unique_ptr<SEALContext> ctx;
    unique_ptr<KeyGenerator> kg;
    RelinKeys rk;
    GaloisKeys gk;
    unique_ptr<CKKSEncoder> enc;
    unique_ptr<Encryptor> encr;
    unique_ptr<Decryptor> dec;
    unique_ptr<Evaluator> ev;
    unique_ptr<Bootstrapper> boot;
    bool pim = false;
    bool hoist = false; /* hoisted linear layers on the CPU */
    GaloisKeys hk; /* with hoist: the keys of the linear layers, permuted by hoisted::permute_keys */
    Ciphertext fc1_ct, boot_ct; /* kept for the check */
};

/* function-local static: SEAL objects must not be constructed before SEAL's memory manager */
static Ctx &ctx_ref()
{
    static Ctx c;
    return c;
}

#define E ctx_ref()
static double g_lin_ks = 0; /* key switching of the hoisted and summed rotations in the PIM linear layers */

static parms_id_type pid_limbs(size_t limbs)
{
    auto cd = E.ctx->first_context_data();
    while (cd && cd->parms().coeff_modulus().size() != limbs)
        cd = cd->next_context_data();
    if (!cd)
        throw runtime_error("no level with the requested limb count");
    return cd->parms_id();
}

static double q_last(const parms_id_type &pid)
{
    return (double)E.ctx->get_context_data(pid)->parms().coeff_modulus().back().value();
}

static vector<double> full(const vector<double> &v)
{
    vector<double> f(SLOTS);
    for (size_t i = 0; i < SLOTS; i++)
        f[i] = v[i % P];
    return f;
}

/* deterministic synthetic weights in [-1, 1] */
static uint64_t g_seed = 0x9E3779B97F4A7C15ull;

static double rnd()
{
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(g_seed >> 11) / (double)(1ull << 53) * 2.0 - 1.0;
}

/* Linear layers */

struct Triple
{
    int out, in;
    double w;
};

struct Linear
{
    string name;
    vector<Triple> tr;
    int t1 = 1;
    vector<int> B, G; /* baby and giant steps */
    map<int, vector<double>> D; /* diagonal d -> values at output positions */
    parms_id_type pid;
    vector<vector<Plaintext>> pt; /* [giant][baby] */
    vector<vector<char>> has;

    void plan()
    {
        for (auto &t : tr)
        {
            int d = ((t.in - t.out) % P + P) % P;
            auto &v = D[d];
            if (v.empty())
                v.assign(P, 0.0);
            v[t.out] += t.w;
        }
        size_t best = SIZE_MAX;
        for (int t = 1; t <= 512; t <<= 1)
        {
            std::set<int> b, g;
            for (auto &kv : D)
            {
                b.insert(kv.first % t);
                g.insert(kv.first - kv.first % t);
            }
            size_t cost = b.size() + g.size();
            if (cost < best)
            {
                best = cost;
                t1 = t;
                B.assign(b.begin(), b.end());
                G.assign(g.begin(), g.end());
            }
        }
        fprintf(
            stderr, "[lenet] %s: %zu weights, %zu diagonals, t1=%d, %zu babies, %zu giants\n", name.c_str(), tr.size(),
            D.size(), t1, B.size(), G.size());
    }

    /* diagonals pre-rotated by -g for giant g, encoded at the input level with scale q_last so rescale keeps the scale */
    void encode(const parms_id_type &at)
    {
        pid = at;
        const double s = q_last(at);
        pt.assign(G.size(), vector<Plaintext>(B.size()));
        has.assign(G.size(), vector<char>(B.size(), 0));
        for (size_t j = 0; j < G.size(); j++)
            for (size_t i = 0; i < B.size(); i++)
            {
                auto it = D.find(G[j] + B[i]);
                if (it == D.end())
                    continue;
                vector<double> v(P);
                for (int x = 0; x < P; x++)
                    v[x] = it->second[((x - G[j]) % P + P) % P];
                E.enc->encode(full(v), at, s, pt[j][i]);
                has[j][i] = 1;
            }
    }

    void steps(std::set<int> &st) const
    {
        for (int b : B)
            if (b)
                st.insert(b);
        for (int g : G)
            if (g)
                st.insert(g);
    }

    /* cleartext: y[out] = sum w x[in] */
    vector<double> clear(const vector<double> &x) const
    {
        vector<double> y(P, 0.0);
        for (auto &t : tr)
            y[t.out] += t.w * x[t.in];
        return y;
    }

    Ciphertext apply(const Ciphertext &x) const
    {
        if (x.parms_id() != pid)
            throw runtime_error(name + ": input level differs from the encoded diagonals");
        Ciphertext out;
#if USE_UPMEM
        if (E.pim)
        {
            vector<int> st;
            for (int b : B)
                if (b)
                    st.push_back(b);
            vector<Ciphertext> hv;
            double k0 = now_ms();
            if (!st.empty())
                ub::rotate_hoisted_upmem(x, st, E.gk, *E.ctx, hv);
            g_lin_ks += now_ms() - k0;
            vector<Ciphertext> baby(B.size());
            for (size_t i = 0, h = 0; i < B.size(); i++)
                baby[i] = B[i] ? hv[h++] : x;
            vector<const Ciphertext *> bp;
            for (auto &b : baby)
                bp.push_back(&b);
            vector<vector<const uint64_t *>> dg(G.size(), vector<const uint64_t *>(B.size(), nullptr));
            for (size_t j = 0; j < G.size(); j++)
                for (size_t i = 0; i < B.size(); i++)
                    if (has[j][i])
                        dg[j][i] = pt[j][i].data();
            vector<Ciphertext> inner(G.size(), x);
            lc::bsgs_inner(bp, dg, inner, *E.ctx);
            for (auto &c : inner)
                c.scale() = x.scale() * q_last(pid);
            k0 = now_ms();
            ub::rotate_sum_upmem(inner, G, E.gk, *E.ctx, out);
            g_lin_ks += now_ms() - k0;
        }
        else
#endif
            if (E.hoist)
        {
            hoisted::Diagonals d(G.size(), vector<const Plaintext *>(B.size(), nullptr));
            for (size_t j = 0; j < G.size(); j++)
                for (size_t i = 0; i < B.size(); i++)
                    if (has[j][i])
                        d[j][i] = &pt[j][i];
            vector<Ciphertext> outs;
            hoisted::Conv(*E.ctx, x, E.hk)(B, G, { d }, outs);
            out = std::move(outs[0]);
        }
        else
        {
            vector<Ciphertext> baby(B.size());
            for (size_t i = 0; i < B.size(); i++)
            {
                if (B[i])
                    E.ev->rotate_vector(x, B[i], E.gk, baby[i]);
                else
                    baby[i] = x;
            }
            vector<Ciphertext> giants;
            for (size_t j = 0; j < G.size(); j++)
            {
                vector<Ciphertext> terms;
                for (size_t i = 0; i < B.size(); i++)
                {
                    if (!has[j][i])
                        continue;
                    Ciphertext y;
                    E.ev->multiply_plain(baby[i], pt[j][i], y);
                    terms.push_back(std::move(y));
                }
                Ciphertext inner;
                E.ev->add_many(terms, inner);
                if (G[j])
                    E.ev->rotate_vector_inplace(inner, G[j], E.gk);
                giants.push_back(std::move(inner));
            }
            E.ev->add_many(giants, out);
        }
        out.scale() = x.scale() * q_last(pid);
        E.ev->rescale_to_next_inplace(out);
        out.scale() = x.scale();
        return out;
    }
};

/* layouts within the first 8192 slots of each period */
static const int OFF[4] = { 0, 1, 32, 33 };

static int base2(int n) { return 1024 * (n / 4) + OFF[n % 4]; } /* conv2 output map n, 4 maps interleaved per 1024 */

static void normalize(vector<Triple> &tr, size_t from, double scale)
{
    double s = 0;
    for (size_t i = from; i < tr.size(); i++)
        s += fabs(tr[i].w);
    for (size_t i = from; i < tr.size(); i++)
        tr[i].w *= 0.9 / s * scale;
}

static Linear conv1()
{
    Linear L;
    L.name = "conv1";
    for (int m = 0; m < 6; m++)
    {
        double w[5][5];
        for (auto &r : w)
            for (double &v : r)
                v = rnd();
        for (int r = 0; r < 28; r++)
            for (int c = 0; c < 28; c++)
            {
                size_t from = L.tr.size();
                for (int i = 0; i < 5; i++)
                    for (int j = 0; j < 5; j++)
                        L.tr.push_back({ 1024 * m + 32 * r + c, 32 * (r + i) + c + j, w[i][j] });
                normalize(L.tr, from, 1.0);
            }
    }
    return L;
}

/* reads the pooled sums (4 terms) of map m at 1024 m + 64 p + 2 q, so weights carry the 1/4 */
static Linear conv2()
{
    Linear L;
    L.name = "conv2";
    for (int n = 0; n < 16; n++)
    {
        vector<double> w(6 * 25);
        for (double &v : w)
            v = rnd();
        for (int r = 0; r < 10; r++)
            for (int c = 0; c < 10; c++)
            {
                size_t from = L.tr.size();
                for (int m = 0; m < 6; m++)
                    for (int i = 0; i < 5; i++)
                        for (int j = 0; j < 5; j++)
                            L.tr.push_back(
                                { base2(n) + 64 * r + 2 * c, 1024 * m + 64 * (r + i) + 2 * (c + j),
                                  w[m * 25 + i * 5 + j] });
                normalize(L.tr, from, 0.25);
            }
    }
    return L;
}

/* reads the pooled sums of conv2 map n at base2(n) + 128 p + 4 q */
static Linear fc1()
{
    Linear L;
    L.name = "fc1";
    for (int o = 0; o < 120; o++)
    {
        size_t from = L.tr.size();
        for (int n = 0; n < 16; n++)
            for (int p = 0; p < 5; p++)
                for (int q = 0; q < 5; q++)
                    L.tr.push_back({ o, base2(n) + 128 * p + 4 * q, rnd() });
        normalize(L.tr, from, 0.25);
    }
    return L;
}

static Linear dense(const char *name, int nin, int nout)
{
    Linear L;
    L.name = name;
    for (int o = 0; o < nout; o++)
    {
        size_t from = L.tr.size();
        for (int k = 0; k < nin; k++)
            L.tr.push_back({ o, k, rnd() });
        normalize(L.tr, from, 1.0);
    }
    return L;
}

/* Nonlinear and pooling */

static void mul_cst(Ciphertext &c, double v)
{
    Plaintext p;
    const double s = c.scale();
    E.enc->encode(v, c.parms_id(), q_last(c.parms_id()), p);
    E.ev->multiply_plain_inplace(c, p);
    E.ev->rescale_to_next_inplace(c);
    c.scale() = s;
}

static void add_cst(Ciphertext &c, double v)
{
    Plaintext p;
    E.enc->encode(v, c.parms_id(), c.scale(), p);
    E.ev->add_plain_inplace(c, p);
}

/* 0.5 x + q(x^2) with q in Horner form: 5 levels */
static Ciphertext relu(const Ciphertext &x)
{
    Ciphertext y;
    E.ev->square(x, y);
    E.ev->relinearize_inplace(y, E.rk);
    E.ev->rescale_to_next_inplace(y);
    Ciphertext t = y;
    mul_cst(t, A(4));
    add_cst(t, A(3));
    for (int k = 2; k >= 0; k--)
    {
        Ciphertext yy = y;
        E.ev->mod_switch_to_inplace(yy, t.parms_id());
        E.ev->multiply_inplace(t, yy);
        E.ev->relinearize_inplace(t, E.rk);
        E.ev->rescale_to_next_inplace(t);
        add_cst(t, A(k));
    }
    /* linear term at the same level and scale: x one level above t, times 0.5 encoded so that rescale lands on t's scale */
    Ciphertext xl = x;
    auto above = E.ctx->get_context_data(t.parms_id())->prev_context_data()->parms_id();
    E.ev->mod_switch_to_inplace(xl, above);
    Plaintext h;
    E.enc->encode(0.5, above, t.scale() * q_last(above) / xl.scale(), h);
    E.ev->multiply_plain_inplace(xl, h);
    E.ev->rescale_to_next_inplace(xl);
    xl.scale() = t.scale();
    E.ev->add_inplace(t, xl);
    return t;
}

static vector<double> relu_clear(const vector<double> &x)
{
    vector<double> r(P);
    for (int i = 0; i < P; i++)
    {
        double y = x[i] * x[i], q = A(4);
        for (int k = 3; k >= 0; k--)
            q = q * y + A(k);
        r[i] = 0.5 * x[i] + q;
    }
    return r;
}

/* sum over the 2x2 window: x + rot(x, a), then + rot(., b) */
static Ciphertext pool(const Ciphertext &x, int a, int b)
{
    Ciphertext s = x, t;
    E.ev->rotate_vector(s, a, E.gk, t);
    E.ev->add_inplace(s, t);
    E.ev->rotate_vector(s, b, E.gk, t);
    E.ev->add_inplace(s, t);
    return s;
}

static vector<double> pool_clear(const vector<double> &x, int a, int b)
{
    vector<double> s(P), r(P);
    for (int i = 0; i < P; i++)
        s[i] = x[i] + x[(i + a) % P];
    for (int i = 0; i < P; i++)
        r[i] = s[i] + s[(i + b) % P];
    return r;
}

/* Network */

struct Net
{
    Linear c1, c2, f1, f2, f3;
};

static const char *NAMES[12] = { "conv1", "relu1",     "pool1", "conv2", "relu2", "pool2",
                                 "fc1",   "bootstrap", "relu3", "fc2",   "relu4", "fc3" };

struct Times
{
    double t[12] = { 0 };
    double boot_ks = 0;
};

static double ks_now()
{
#if USE_UPMEM
    return seal::upmem::ks_ms();
#else
    return 0;
#endif
}

/* LENET_DEBUG=1: decrypt after every stage and compare all P slots with the cleartext stage */
static vector<vector<double>> g_ref; /* cleartext after each of the 12 stages */
static bool g_debug = getenv("LENET_DEBUG") && atoi(getenv("LENET_DEBUG")) > 0;
static void dbg(int k, const Ciphertext &c)
{
    if (!g_debug)
        return;
    Plaintext q;
    E.dec->decrypt(c, q);
    vector<double> v;
    E.enc->decode(q, v);
    double e = 0, m = 1e-30;
    for (int i = 0; i < P; i++)
    {
        e = max(e, fabs(v[i] - g_ref[k][i]));
        m = max(m, fabs(g_ref[k][i]));
    }
    fprintf(
        stderr, "[dbg] %-9s limbs=%zu scale=2^%.3f max_ref=%.3e max_err=%.3e\n", NAMES[k], c.coeff_modulus_size(),
        log2(c.scale()), m, e);
}

static Ciphertext run(Net &n, const Ciphertext &x, Times &T)
{
    int k = 0;
    double t = now_ms();
    auto lap = [&]() {
        const double u = now_ms();
        T.t[k++] += u - t;
        t = u;
    };
    Ciphertext c = n.c1.apply(x);
    lap();
    dbg(0, c);
    c = relu(c);
    lap();
    dbg(1, c);
    c = pool(c, 1, 32);
    lap();
    dbg(2, c);
    c = n.c2.apply(c);
    lap();
    dbg(3, c);
    c = relu(c);
    lap();
    dbg(4, c);
    c = pool(c, 2, 64);
    lap();
    dbg(5, c);
    c = n.f1.apply(c);
    lap();
    dbg(6, c);
    E.fc1_ct = c;
    const double k0 = ks_now();
    E.ev->mod_switch_to_inplace(c, E.ctx->last_parms_id());
    Ciphertext b;
    E.boot->bootstrap_3(b, c);
    T.boot_ks += ks_now() - k0;
    E.boot_ct = b;
    lap();
    dbg(7, b);
    c = relu(b);
    lap();
    dbg(8, c);
    c = n.f2.apply(c);
    lap();
    dbg(9, c);
    c = relu(c);
    lap();
    dbg(10, c);
    c = n.f3.apply(c);
    lap();
    dbg(11, c);
    return c;
}

/* Move the keys of the linear layers from gk to hk and permute them for hoisting. A key that pooling or
   bootstrapping (the steps in other) also uses stays in gk, and hk gets a copy. */
static void split_keys(const std::set<int> &linear, const std::set<int> &other)
{
    auto gt = E.ctx->key_context_data()->galois_tool();
    std::set<uint32_t> keep;
    for (int s : other)
        keep.insert(gt->get_elt_from_step(s));
    E.hk.data().resize(E.gk.data().size());
    size_t copies = 0;
    for (int s : linear)
    {
        const uint32_t elt = gt->get_elt_from_step(s);
        auto &from = E.gk.data()[GaloisKeys::get_index(elt)], &to = E.hk.data()[GaloisKeys::get_index(elt)];
        if (keep.count(elt))
        {
            to = from;
            copies++;
        }
        else
            to = std::move(from);
    }
    hoisted::permute_keys(*E.ctx, E.hk, vector<int>(linear.begin(), linear.end()));
    fprintf(stderr, "[lenet] %zu keys for the linear layers, %zu of them copies\n", linear.size(), copies);
}

int main(int argc, char **argv)
{
    const bool warmup = argc > 1 ? atoi(argv[1]) != 0 : true;
#if USE_UPMEM
    E.pim = true;
#endif
    E.hoist = !E.pim && argc > 3 && string(argv[3]) == "hoist";
    const char *name = E.hoist ? "lenet_hoist" : "lenet";
    long boundary_K = 25, deg = 59, scale_factor = 2, inverse_deg = 1, logN = 16, loge = 10, logn = 14;
    int logp = 46, logq = 51, log_special_prime = 51, hw = 192, remaining_level = 15, boot_level = 14;
    int total_level = remaining_level + boot_level;
    vector<int> bits{ logq };
    for (int i = 0; i < remaining_level; i++)
        bits.push_back(logp);
    for (int i = 0; i < boot_level; i++)
        bits.push_back(logq);
    bits.push_back(log_special_prime);
    EncryptionParameters parms(scheme_type::ckks);
    const double scale = pow(2.0, logp);
    parms.set_poly_modulus_degree(1 << logN);
    parms.set_coeff_modulus(CoeffModulus::Create(1 << logN, bits));
    parms.set_secret_key_hamming_weight(hw);
    parms.set_sparse_slots(1 << logn);
    E.ctx.reset(new SEALContext(parms, true, sec_level_type::none));

    double t0 = now_ms();
    Net net{ conv1(), conv2(), fc1(), dense("fc2", 120, 84), dense("fc3", 84, 10) };
    for (Linear *L : { &net.c1, &net.c2, &net.f1, &net.f2, &net.f3 })
        L->plan();

    E.kg.reset(new KeyGenerator(*E.ctx));
    PublicKey pk;
    E.kg->create_public_key(pk);
    E.kg->create_relin_keys(E.rk);
    E.enc.reset(new CKKSEncoder(*E.ctx));
    E.encr.reset(new Encryptor(*E.ctx, pk));
    E.dec.reset(new Decryptor(*E.ctx, E.kg->secret_key()));
    E.ev.reset(new Evaluator(*E.ctx, *E.enc));
#if USE_UPMEM
    seal::upmem::dispatch_flag() = false;
#endif
    E.boot.reset(new Bootstrapper(
        loge, logn, logN - 1, total_level, scale, boundary_K, deg, scale_factor, inverse_deg, *E.ctx, *E.kg, *E.enc,
        *E.encr, *E.dec, *E.ev, E.rk, E.gk));
    E.boot->prepare_mod_polynomial();
    vector<int> bsteps;
    bsteps.push_back(0);
    for (int i = 0; i < logN - 1; i++)
        bsteps.push_back(1 << i);
    E.boot->addLeftRotKeys_Linear_to_vector_3(bsteps);
    std::set<int> st;
    for (Linear *L : { &net.c1, &net.c2, &net.f1, &net.f2, &net.f3 })
        L->steps(st);
    for (int s : { 1, 32, 2, 64 })
        st.insert(s);
    std::set<uint32_t> elts;
    auto gt = E.ctx->key_context_data()->galois_tool();
    for (int s : bsteps)
        elts.insert(gt->get_elt_from_step(s));
    const size_t nboot = elts.size();
    for (int s : st)
        elts.insert(gt->get_elt_from_step(s));
    /* The NEXUS transform coefficients and the diagonals do not use the Galois keys. Building them first and
       returning their freed temporaries to the OS keeps the setup peak below host memory, since the Galois keys
       alone take about 177 GB. Outside every timed region. */
    E.boot->slot_vec.push_back(logn);
    E.boot->generate_LT_coefficient_3();

    /* diagonals at the level each linear layer runs at (16 limbs after encryption or bootstrapping, 5 per ReLU, 1 per linear) */
    double t1 = now_ms();
    net.c1.encode(pid_limbs(16));
    net.c2.encode(pid_limbs(10));
    net.f1.encode(pid_limbs(4));
    net.f2.encode(pid_limbs(11));
    net.f3.encode(pid_limbs(5));
    fprintf(stderr, "[lenet] diagonals encoded in %.0f ms\n", now_ms() - t1);
    malloc_trim(0);

    /* SEAL leaves the temporaries of key generation in the glibc heap (about 0.4 GB per key here), which would
       push the setup peak past host memory. Generating the keys in batches and returning the freed heap to the
       OS after each batch bounds this to one batch. Every key is the one create_galois_keys produces for its
       element; only where its temporaries live changes. */
    {
        const vector<uint32_t> all(elts.begin(), elts.end());
        const size_t batch = 16;
        for (size_t b0 = 0; b0 < all.size(); b0 += batch)
        {
            const vector<uint32_t> part(all.begin() + b0, all.begin() + std::min(all.size(), b0 + batch));
            GaloisKeys g;
            E.kg->create_galois_keys(part, g);
            if (b0 == 0)
            {
                E.gk = std::move(g);
                continue;
            }
            for (uint32_t elt : part)
            {
                const size_t i = GaloisKeys::get_index(elt);
                E.gk.data()[i] = std::move(g.data()[i]);
            }
            g = GaloisKeys();
            malloc_trim(0);
        }
        malloc_trim(0);
    }
    if (E.hoist)
    {
        std::set<int> other(bsteps.begin(), bsteps.end()), linear;
        other.insert({ 1, 32, 2, 64 });
        for (Linear *L : { &net.c1, &net.c2, &net.f1, &net.f2, &net.f3 })
            L->steps(linear);
        split_keys(linear, other);
    }
    fprintf(
        stderr, "[lenet] setup %.0f ms, %zu Galois keys (%zu for bootstrapping, %zu LeNet steps)\n", now_ms() - t0,
        elts.size(), nboot, st.size());
    malloc_trim(0);

    /* input image: 28x28 values in [0, 1], zero-padded to 32x32 at slots 32 r + c */
    vector<double> img(P, 0.0);
    for (int r = 2; r < 30; r++)
        for (int c = 2; c < 30; c++)
            img[32 * r + c] = 0.5 + 0.5 * sin(0.37 * r * c + 0.11 * r);
    Plaintext p;
    Ciphertext x;
    E.enc->encode(full(img), pid_limbs(16), scale, p);
    E.encr->encrypt(p, x);

    /* cleartext reference */
    vector<double> h = net.c1.clear(img);
    g_ref.push_back(h);
    h = relu_clear(h);
    g_ref.push_back(h);
    h = pool_clear(h, 1, 32);
    g_ref.push_back(h);
    h = net.c2.clear(h);
    g_ref.push_back(h);
    h = relu_clear(h);
    g_ref.push_back(h);
    h = pool_clear(h, 2, 64);
    g_ref.push_back(h);
    const vector<double> ref_fc1 = net.f1.clear(h);
    g_ref.push_back(ref_fc1);
    g_ref.push_back(ref_fc1); /* bootstrapping keeps the values */
    h = relu_clear(ref_fc1);
    g_ref.push_back(h);
    h = net.f2.clear(h);
    g_ref.push_back(h);
    h = relu_clear(h);
    g_ref.push_back(h);
    const vector<double> ref = net.f3.clear(h);
    g_ref.push_back(ref);

#if USE_UPMEM
    seal::upmem::dispatch_flag() = E.pim;
#endif
    bool all_pass = true;
    auto check = [&](const char *tag, const Ciphertext &out) {
        auto dec = [&](const Ciphertext &c) {
            Plaintext q;
            E.dec->decrypt(c, q);
            vector<double> v;
            E.enc->decode(q, v);
            return v;
        };
        auto err = [](const vector<double> &a, const vector<double> &b, int n, double &mag) {
            double e = 0;
            mag = 1e-30;
            for (int i = 0; i < n; i++)
            {
                e = max(e, fabs(a[i] - b[i]));
                mag = max(mag, fabs(b[i]));
            }
            return e;
        };
        double m1, m2, m3;
        const double e1 = err(dec(E.fc1_ct), ref_fc1, 120, m1), e2 = err(dec(E.boot_ct), ref_fc1, 120, m2),
                     e3 = err(dec(out), ref, 10, m3);
        const bool pass = e3 / m3 < 1e-2;
        all_pass &= pass;
        printf("%s,%s,%.3e,%.3e,%.3e,%s,%.3e\n", tag, name, e1, e2, e3 / m3, pass ? "PASS" : "FAIL", m3);
        fflush(stdout);
    };
    if (warmup)
    {
        Times w;
        double tw = now_ms();
        Ciphertext wo = run(net, x, w);
        fprintf(stderr, "[lenet] warm-up %.0f ms\n", now_ms() - tw);
        check("check_warmup", wo);
    }
    /* timed runs, each checked: "rep,<r>" precedes its rows */
    const int reps = argc > 2 ? atoi(argv[2]) : 1;
    for (int rep = 0; rep < reps; rep++)
    {
#if USE_UPMEM
        seal::upmem::dispatch_flag() = E.pim;
        const double e0 = seal::upmem::encode_ms();
        const double x0 = ub::g_xfer_ms, d0 = ub::g_dpu_ms;
#endif
        const double k0 = ks_now();
        g_lin_ks = 0;
        Times T;
        double tt = now_ms();
        Ciphertext out = run(net, x, T);
        tt = now_ms() - tt;
        const double ks_disp = ks_now() - k0;
#if USE_UPMEM
        seal::upmem::dispatch_flag() = false;
#endif
        printf("rep,%d\n#row,net,layer,ms\n", rep);
        for (int i = 0; i < 12; i++)
            printf("row,%s,%s,%.1f\n", name, NAMES[i], T.t[i]);
        printf("row,%s,total,%.1f\n", name, tt);
#if USE_UPMEM
        /* key switching = dispatched relinearizations and rotations + the hoisted and summed rotations of the linear layers */
        printf("ks,lenet,%.1f,%.1f,%.1f\n", ks_disp + g_lin_ks, T.t[7], T.boot_ks);
        printf(
            "pim,lenet,%.1f,%.1f,%.1f,%.1f\n", ub::g_dpu_ms - d0, ub::g_xfer_ms - x0,
            tt - (ub::g_dpu_ms - d0) - (ub::g_xfer_ms - x0), seal::upmem::encode_ms() - e0);
#endif
        check("check", out);
    }
    return !all_pass;
}
