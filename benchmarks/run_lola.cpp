/* LoLA-x^2 (MNIST) end to end on the split-limb PIM backend and with SEAL on the host CPU.

   lola_network.h defines the network, its packing, and its synthetic weights:
     conv 5x5, 5 maps, stride 2   25 diagonals per map, the 24 rotations are shared by the 5 maps
     x^2 on each of the 5 maps    CMul + relinearize + rescale
     dense 845 -> 100             128 diagonals for each map, partial sums added, 3 rotations
     x^2                          CMul + relinearize + rescale
     dense 100 -> 10              16 diagonals, 3 rotations
   Every linear layer is followed by a rescale, so the network consumes five
   levels and needs six data primes: the chain is {60, 59 x 5, 60} (7 limbs,
   the last one special).

   On PIM, the baby-step rotations of a linear layer are hoisted (one ModUp), the
   inner sums run on the DPUs (lc::bsgs_inner), and the giant steps are rotated and
   summed with one deferred ModDown (rotate_sum_upmem). The check compares the ten
   decrypted outputs of both systems with the network computed on the cleartext image.

   Usage: seal_lola [reps]      CSV on stdout:
     row,lola,<layer>,pim_ms,cpu_ms      per layer and total
     check,<pim|cpu>,<rel_err>,<PASS|FAIL> */
#include "seal/seal.h"
#include "seal/upmem/host/lc_layout.h"
#include "lola_network.h"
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

/* diagonals[map][giant step][baby step], encoded at the level of `at`. An empty plaintext is a zero diagonal. */
using Diagonals = vector<vector<vector<Plaintext>>>;

static Diagonals encode(Env &E, const lola::Layer &l, const Ciphertext &at, int first_map, int maps)
{
    Diagonals d(maps, vector<vector<Plaintext>>(l.giant.size(), vector<Plaintext>(l.baby.size())));
    for (int m = 0; m < maps; m++)
        for (size_t j = 0; j < l.giant.size(); j++)
            for (size_t i = 0; i < l.baby.size(); i++)
                if (l.nonzero(l.giant[j] + l.baby[i]))
                    E.enc->encode(
                        lola::diagonal(l, first_map + m, l.giant[j], l.baby[i], E.enc->slot_count()), at.parms_id(),
                        E.scale, d[m][j][i]);
    return d;
}

/* linear layer on x without its rescale, one output per map (the baby-step rotations are shared) */
static void linear(
    Env &E, bool pim, const lola::Layer &l, const Ciphertext &x, const Diagonals &diags, vector<Ciphertext> &outs)
{
    const size_t t1 = l.baby.size(), t2 = l.giant.size();
    vector<Ciphertext> baby;
    if (pim)
    {
        vector<int> steps(l.baby.begin() + 1, l.baby.end()); /* the first baby step is 0 */
        KS(ub::rotate_hoisted_upmem(x, steps, E.gk, *E.ctx, baby));
        baby.insert(baby.begin(), x);
    }
    else
        for (int step : l.baby)
        {
            baby.push_back(x);
            if (step)
                E.ev->rotate_vector_inplace(baby.back(), step, E.gk);
        }
    outs.assign(diags.size(), Ciphertext());
    for (size_t m = 0; m < diags.size(); m++)
    {
        if (pim)
        {
            vector<const Ciphertext *> bp;
            for (auto &b : baby)
                bp.push_back(&b);
            vector<vector<const uint64_t *>> dg(t2);
            for (size_t j = 0; j < t2; j++)
                for (const Plaintext &d : diags[m][j])
                    dg[j].push_back(d.coeff_count() ? d.data() : nullptr);
            vector<Ciphertext> inner(t2, x);
            lc::bsgs_inner(bp, dg, inner, *E.ctx);
            KS(ub::rotate_sum_upmem(inner, l.giant, E.gk, *E.ctx, outs[m]));
        }
        else
        {
            vector<Ciphertext> giants;
            for (size_t j = 0; j < t2; j++)
            {
                vector<Ciphertext> terms;
                for (size_t i = 0; i < t1; i++)
                {
                    if (!diags[m][j][i].coeff_count())
                        continue;
                    terms.push_back(baby[i]);
                    E.ev->multiply_plain_inplace(terms.back(), diags[m][j][i]);
                }
                Ciphertext inner;
                E.ev->add_many(terms, inner);
                if (l.giant[j])
                    E.ev->rotate_vector_inplace(inner, l.giant[j], E.gk);
                giants.push_back(std::move(inner));
            }
            E.ev->add_many(giants, outs[m]);
        }
        outs[m].scale() = x.scale() * E.scale;
    }
}

/* the rotate-and-add steps of a dense layer */
static void sum_blocks(Env &E, bool pim, const lola::Layer &l, Ciphertext &c)
{
    for (int step : l.sum)
    {
        Ciphertext r = c;
        if (pim)
        {
            KS(ub::rotate_upmem(r, step, E.gk, *E.ctx));
            ub::hadd(c, r, 2, *E.ctx, c, 1);
        }
        else
        {
            E.ev->rotate_vector_inplace(r, step, E.gk);
            E.ev->add_inplace(c, r);
        }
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

/* the whole network. The diagonals are encoded outside the timed region. */
static Ciphertext network(
    Env &E, bool pim, Layers &L, const Diagonals &d1, const vector<Diagonals> &d2, const Diagonals &d3)
{
    static const lola::Layer conv = lola::conv(), dense1 = lola::dense1(), dense2 = lola::dense2();
    double t = now_ms();
    auto lap = [&](int layer) {
        const double n = now_ms();
        L.t[layer] += n - t;
        t = n;
    };
    vector<Ciphertext> maps, part;
    linear(E, pim, conv, E.x, d1, maps);
    for (auto &m : maps)
        rescale(E, pim, m);
    lap(0);
    for (auto &m : maps)
        square(E, pim, m);
    lap(1);
    Ciphertext h;
    for (size_t c = 0; c < maps.size(); c++)
    {
        linear(E, pim, dense1, maps[c], d2[c], part);
        if (c == 0)
            h = part[0];
        else if (pim)
            ub::hadd(h, part[0], 2, *E.ctx, h, 1);
        else
            E.ev->add_inplace(h, part[0]);
    }
    rescale(E, pim, h);
    sum_blocks(E, pim, dense1, h);
    lap(2);
    square(E, pim, h);
    lap(3);
    linear(E, pim, dense2, h, d3, part);
    rescale(E, pim, part[0]);
    sum_blocks(E, pim, dense2, part[0]);
    lap(4);
    return part[0];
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
    vector<int> steps = lola::steps(false), sums = lola::steps(true);
    steps.insert(steps.end(), sums.begin(), sums.end());
    sort(steps.begin(), steps.end());
    steps.erase(unique(steps.begin(), steps.end()), steps.end());
    E.kg->create_galois_keys(steps, E.gk);
    E.dec.reset(new Decryptor(*E.ctx, E.kg->secret_key()));
    E.ev.reset(new Evaluator(*E.ctx));
    E.enc.reset(new CKKSEncoder(*E.ctx));
    fprintf(stderr, "[lola] N=%zu limbs=%zu keygen %.0f ms, %zu galois keys\n", N, LIMBS, now_ms() - t0, steps.size());

    Encryptor enc(*E.ctx, pk);
    Plaintext p;
    E.enc->encode(lola::input(E.enc->slot_count()), E.scale, p);
    enc.encrypt(p, E.x);

    /* diagonals at the level each layer runs at */
    auto level_after = [&](int rescales) {
        Ciphertext c = E.x;
        for (int r = 0; r < rescales; r++)
            E.ev->mod_switch_to_next_inplace(c);
        return c;
    };
    const Diagonals d1 = encode(E, lola::conv(), level_after(0), 0, lola::MAPS);
    vector<Diagonals> d2;
    for (int m = 0; m < lola::MAPS; m++)
        d2.push_back(encode(E, lola::dense1(), level_after(2), m, 1));
    const Diagonals d3 = encode(E, lola::dense2(), level_after(4), 0, 1);

    printf("#row,net,layer,pim_ms,cpu_ms\n");
    Layers Lp, Lc;
    Ciphertext op, oc;
    network(E, true, Lp, d1, d2, d3); /* warm-up: DPU allocation, kernel load, table and key pushes */
    Lp = Layers();
    g_ks_ms = 0;
    for (int r = 0; r < reps; r++)
        op = network(E, true, Lp, d1, d2, d3);
    const double ks_pim = g_ks_ms / reps;
    for (int r = 0; r < reps; r++)
        oc = network(E, false, Lc, d1, d2, d3);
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

    const vector<double> ref = lola::evaluate();
    bool ok = true;
    for (bool pim : { true, false })
    {
        Ciphertext &x = pim ? op : oc;
        x.scale() = oc.scale();
        E.dec->decrypt(x, p);
        vector<double> v;
        E.enc->decode(p, v);
        double err = 0, mag = 0;
        for (size_t i = 0; i < ref.size(); i++)
        {
            err = max(err, fabs(v[i] - ref[i]));
            mag = max(mag, fabs(ref[i]));
        }
        const bool pass = err / mag < 1e-6;
        printf("check,%s,%.3e,%s,mag=%.3e\n", pim ? "pim" : "cpu", err / mag, pass ? "PASS" : "FAIL", mag);
        ok = ok && pass;
    }
    return ok ? 0 : 1;
}
