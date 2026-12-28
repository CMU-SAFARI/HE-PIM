/* LoLA-x^2 (MNIST) end to end with Microsoft SEAL on one CPU core: the CPU
   baseline of run_lola.cpp. Same parameters (N = 2^16, chain {60, 59 x 5, 60}),
   and the same network, packing, and rotations (benchmarks/lola_network.h). By
   default it uses SEAL's rotate_vector, multiply_plain and add_many. With `hoist`,
   the linear layers use the algorithm of the PIM backend instead (hoisted_conv.h).
   The check compares the ten decrypted outputs with the network computed on the
   cleartext image.

   Usage: cpu_lola [reps] [hoist]      CSV on stdout, where <net> is lola or lola_hoist:
     row,<net>,<layer>,cpu_ms             per layer and total
     check,<net>,<rel_err>,<PASS|FAIL>    against the cleartext network */
#include "seal/seal.h"
#include "hoisted_conv.h"
#include "../../benchmarks/lola_network.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
using namespace std;
using namespace seal;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

static const size_t N = 65536, LIMBS = 7;

struct Env
{
    unique_ptr<SEALContext> ctx;
    unique_ptr<KeyGenerator> kg;
    RelinKeys rk;
    GaloisKeys gk, gk_sum; /* keys of the linear layers and of the rotate-and-add steps */
    unique_ptr<Evaluator> ev;
    unique_ptr<CKKSEncoder> enc;
    unique_ptr<Decryptor> dec;
    Ciphertext x;
    double scale;
    bool hoist = false; /* gk then holds the keys that hoisted::permute_keys permutes */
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
static void linear(Env &E, const lola::Layer &l, const Ciphertext &x, const Diagonals &diags, vector<Ciphertext> &outs)
{
    if (E.hoist)
    {
        vector<hoisted::Diagonals> d(diags.size(), hoisted::Diagonals(l.giant.size()));
        for (size_t m = 0; m < diags.size(); m++)
            for (size_t j = 0; j < l.giant.size(); j++)
                for (const Plaintext &p : diags[m][j])
                    d[m][j].push_back(p.coeff_count() ? &p : nullptr);
        hoisted::Conv(*E.ctx, x, E.gk)(l.baby, l.giant, d, outs);
        return;
    }
    vector<Ciphertext> baby;
    for (int step : l.baby)
    {
        baby.push_back(x);
        if (step)
            E.ev->rotate_vector_inplace(baby.back(), step, E.gk);
    }
    outs.assign(diags.size(), Ciphertext());
    for (size_t m = 0; m < diags.size(); m++)
    {
        vector<Ciphertext> giants;
        for (size_t j = 0; j < l.giant.size(); j++)
        {
            vector<Ciphertext> terms;
            for (size_t i = 0; i < l.baby.size(); i++)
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
}

/* the rotate-and-add steps of a dense layer */
static void sum_blocks(Env &E, const lola::Layer &l, Ciphertext &c)
{
    for (int step : l.sum)
    {
        Ciphertext r = c;
        E.ev->rotate_vector_inplace(r, step, E.gk_sum);
        E.ev->add_inplace(c, r);
    }
}

static void square(Env &E, Ciphertext &c)
{
    E.ev->square_inplace(c);
    E.ev->relinearize_inplace(c, E.rk);
    E.ev->rescale_to_next_inplace(c);
}

struct Layers
{
    double t[5] = { 0, 0, 0, 0, 0 };
};

static Ciphertext network(Env &E, Layers &L, const Diagonals &d1, const vector<Diagonals> &d2, const Diagonals &d3)
{
    static const lola::Layer conv = lola::conv(), dense1 = lola::dense1(), dense2 = lola::dense2();
    double t = now_ms();
    auto lap = [&](int layer) {
        const double n = now_ms();
        L.t[layer] += n - t;
        t = n;
    };
    vector<Ciphertext> maps, part;
    linear(E, conv, E.x, d1, maps);
    for (auto &m : maps)
        E.ev->rescale_to_next_inplace(m);
    lap(0);
    for (auto &m : maps)
        square(E, m);
    lap(1);
    Ciphertext h;
    for (size_t c = 0; c < maps.size(); c++)
    {
        linear(E, dense1, maps[c], d2[c], part);
        if (c == 0)
            h = part[0];
        else
            E.ev->add_inplace(h, part[0]);
    }
    E.ev->rescale_to_next_inplace(h);
    sum_blocks(E, dense1, h);
    lap(2);
    square(E, h);
    lap(3);
    linear(E, dense2, h, d3, part);
    E.ev->rescale_to_next_inplace(part[0]);
    sum_blocks(E, dense2, part[0]);
    lap(4);
    return part[0];
}

int main(int argc, char **argv)
{
    const int reps = argc > 1 ? atoi(argv[1]) : 1;
    Env E;
    E.hoist = argc > 2 && string(argv[2]) == "hoist";
    const char *net = E.hoist ? "lola_hoist" : "lola";
    vector<int> bits{ 60 };
    for (size_t i = 0; i + 2 < LIMBS; i++)
        bits.push_back(59);
    bits.push_back(60);
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    parms.set_coeff_modulus(CoeffModulus::Create(N, bits));
    E.ctx.reset(new SEALContext(parms, true, sec_level_type::none));
    E.scale = (double)E.ctx->first_context_data()->parms().coeff_modulus().back().value();
    E.kg.reset(new KeyGenerator(*E.ctx));
    PublicKey pk;
    E.kg->create_public_key(pk);
    E.kg->create_relin_keys(E.rk);
    auto keys = [&](bool sums, GaloisKeys &gk) {
        vector<int> steps = lola::steps(sums);
        sort(steps.begin(), steps.end());
        steps.erase(unique(steps.begin(), steps.end()), steps.end());
        E.kg->create_galois_keys(steps, gk);
        return steps;
    };
    const vector<int> steps = keys(false, E.gk);
    keys(true, E.gk_sum);
    if (E.hoist)
        hoisted::permute_keys(*E.ctx, E.gk, steps);
    E.dec.reset(new Decryptor(*E.ctx, E.kg->secret_key()));
    E.ev.reset(new Evaluator(*E.ctx));
    E.enc.reset(new CKKSEncoder(*E.ctx));

    Encryptor enc(*E.ctx, pk);
    Plaintext p;
    E.enc->encode(lola::input(E.enc->slot_count()), E.scale, p);
    enc.encrypt(p, E.x);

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

    printf("#row,net,layer,cpu_ms\n");
    Layers L;
    Ciphertext out = network(E, L, d1, d2, d3); /* warm-up */
    L = Layers();
    for (int r = 0; r < reps; r++)
        out = network(E, L, d1, d2, d3);
    const char *names[5] = { "conv5x5_5maps", "square_5", "dense_845_100", "square_1", "dense_100_10" };
    double tot = 0;
    for (int i = 0; i < 5; i++)
    {
        printf("row,%s,%s,%.1f\n", net, names[i], L.t[i] / reps);
        tot += L.t[i] / reps;
    }
    printf("row,%s,total,%.1f\n", net, tot);

    const vector<double> ref = lola::evaluate();
    E.dec->decrypt(out, p);
    vector<double> v;
    E.enc->decode(p, v);
    double err = 0, mag = 0;
    for (size_t i = 0; i < ref.size(); i++)
    {
        err = max(err, fabs(v[i] - ref[i]));
        mag = max(mag, fabs(ref[i]));
    }
    const bool pass = err / mag < 1e-6;
    printf("check,%s,%.3e,%s,mag=%.3e\n", net, err / mag, pass ? "PASS" : "FAIL", mag);
    return pass ? 0 : 1;
}
