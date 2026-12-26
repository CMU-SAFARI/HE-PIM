/* LoLA-x^2 (MNIST) end to end with Microsoft SEAL on one CPU core: the CPU
   baseline of run_lola.cpp. Same parameters (N = 2^16, chain {60, 59 x 5, 60}),
   synthetic weights, topology and BSGS schedule; SEAL's rotate_vector,
   multiply_plain and add_many. With `hoist`, the linear layers use the algorithm
   of the PIM backend instead (hoisted_conv.h). The decrypted output is checked
   against the same network evaluated on cleartext vectors in double precision.

   Usage: cpu_lola [reps] [hoist]      CSV on stdout, where <net> is lola or lola_hoist:
     row,<net>,<layer>,cpu_ms             per layer and total
     check,<net>,<rel_err>,<PASS|FAIL>    against the cleartext network */
#include "seal/seal.h"
#include "hoisted_conv.h"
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
    GaloisKeys gk;
    unique_ptr<Evaluator> ev;
    unique_ptr<CKKSEncoder> enc;
    unique_ptr<Decryptor> dec;
    Ciphertext x;
    double scale;
    bool hoist = false; /* gk then holds the keys that hoisted::permute_keys permutes */
};

static void bsgs_dims(int T, int &t1, int &t2)
{
    t1 = (int)ceil(sqrt((double)T));
    t2 = (T + t1 - 1) / t1;
}

/* identical to run_lola.cpp */
static vector<double> weight(size_t slots, int T, int i, int m, int seed, double gain)
{
    vector<double> w(slots);
    for (size_t s = 0; s < slots; s++)
        w[s] = gain / T * (0.5 + (double)((s * 7 + i * 13 + m * 29 + seed * 31) % 17) / 17.0);
    return w;
}

static vector<vector<Plaintext>> make_diags(Env &E, const Ciphertext &at, int T, int maps, int seed, double gain)
{
    int t1, t2;
    bsgs_dims(T, t1, t2);
    vector<vector<Plaintext>> d(maps);
    for (int m = 0; m < maps; m++)
        for (int i = 0; i < t1; i++)
        {
            Plaintext p;
            E.enc->encode(weight(E.enc->slot_count(), T, i, m, seed, gain), at.parms_id(), E.scale, p);
            d[m].push_back(p);
        }
    return d;
}

static void bsgs(Env &E, const Ciphertext &x, int T, const vector<vector<Plaintext>> &diags, vector<Ciphertext> &outs)
{
    int t1, t2;
    bsgs_dims(T, t1, t2);
    const int maps = (int)diags.size();
    if (E.hoist)
    {
        vector<int> baby, giant;
        for (int i = 0; i < t1; i++)
            baby.push_back(i);
        for (int j = 0; j < t2; j++)
            giant.push_back(j * t1);
        vector<hoisted::Diagonals> d(maps, hoisted::Diagonals(t2));
        for (int m = 0; m < maps; m++)
            for (int k = 0; k < T; k++)
                d[m][k / t1].push_back(&diags[m][k % t1]);
        hoisted::Conv(*E.ctx, x, E.gk)(baby, giant, d, outs);
        return;
    }
    vector<Ciphertext> baby(t1);
    baby[0] = x;
    for (int i = 1; i < t1; i++)
    {
        baby[i] = x;
        E.ev->rotate_vector_inplace(baby[i], i, E.gk);
    }
    outs.assign(maps, Ciphertext());
    for (int m = 0; m < maps; m++)
    {
        const vector<Plaintext> &pd = diags[m];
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

static Ciphertext lola(
    Env &E, Layers &L, const vector<vector<Plaintext>> &d1, const vector<vector<Plaintext>> &d2,
    const vector<vector<Plaintext>> &d3)
{
    double t = now_ms();
    vector<Ciphertext> maps;
    bsgs(E, E.x, 896, d1, maps);
    for (auto &m : maps)
        E.ev->rescale_to_next_inplace(m);
    L.t[0] += now_ms() - t;
    t = now_ms();
    for (auto &m : maps)
        square(E, m);
    L.t[1] += now_ms() - t;
    t = now_ms();
    Ciphertext h;
    for (size_t c = 0; c < maps.size(); c++)
    {
        vector<Ciphertext> part;
        bsgs(E, maps[c], 205, vector<vector<Plaintext>>{ d2[c] }, part);
        if (c == 0)
            h = part[0];
        else
            E.ev->add_inplace(h, part[0]);
    }
    E.ev->rescale_to_next_inplace(h);
    L.t[2] += now_ms() - t;
    t = now_ms();
    square(E, h);
    L.t[3] += now_ms() - t;
    t = now_ms();
    vector<Ciphertext> o;
    bsgs(E, h, 128, d3, o);
    E.ev->rescale_to_next_inplace(o[0]);
    L.t[4] += now_ms() - t;
    return o[0];
}

/* the same network on cleartext slot vectors (rotation = cyclic left shift) */
static vector<double> rot(const vector<double> &v, int k)
{
    const size_t n = v.size();
    vector<double> r(n);
    for (size_t i = 0; i < n; i++)
        r[i] = v[(i + k) % n];
    return r;
}

static vector<double> clear_bsgs(const vector<double> &x, int T, int m, int seed, double gain)
{
    int t1, t2;
    bsgs_dims(T, t1, t2);
    const size_t n = x.size();
    vector<double> out(n, 0.0);
    for (int j = 0; j < t2; j++)
    {
        vector<double> inner(n, 0.0);
        for (int i = 0; i < t1 && j * t1 + i < T; i++)
        {
            vector<double> b = rot(x, i), w = weight(n, T, i, m, seed, gain);
            for (size_t s = 0; s < n; s++)
                inner[s] += b[s] * w[s];
        }
        inner = rot(inner, j * t1);
        for (size_t s = 0; s < n; s++)
            out[s] += inner[s];
    }
    return out;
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
    if (E.hoist)
        hoisted::permute_keys(*E.ctx, E.gk, steps);
    E.dec.reset(new Decryptor(*E.ctx, E.kg->secret_key()));
    E.ev.reset(new Evaluator(*E.ctx));
    E.enc.reset(new CKKSEncoder(*E.ctx));

    Encryptor enc(*E.ctx, pk);
    vector<double> img(E.enc->slot_count(), 0.0);
    for (size_t i = 0; i < 32 * 32; i++)
        img[i] = 0.5 * (double)((i * 37) % 255) / 255.0;
    Plaintext p;
    E.enc->encode(img, E.scale, p);
    enc.encrypt(p, E.x);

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

    printf("#row,net,layer,cpu_ms\n");
    Layers L;
    Ciphertext out;
    for (int r = 0; r < reps; r++)
        out = lola(E, L, d1, d2, d3);
    const char *names[5] = { "conv5x5_5maps", "square_5", "dense_845_100", "square_1", "dense_100_10" };
    double tot = 0;
    for (int i = 0; i < 5; i++)
    {
        printf("row,%s,%s,%.1f\n", net, names[i], L.t[i] / reps);
        tot += L.t[i] / reps;
    }
    printf("row,%s,total,%.1f\n", net, tot);

    /* cleartext reference */
    vector<double> h(img.size(), 0.0);
    for (int c = 0; c < 5; c++)
    {
        vector<double> m = clear_bsgs(img, 896, c, 1, 1.0);
        for (double &v : m)
            v = v * v;
        vector<double> part = clear_bsgs(m, 205, 0, 10 + c, 1.0);
        for (size_t s = 0; s < h.size(); s++)
            h[s] += part[s];
    }
    for (double &v : h)
        v = v * v;
    vector<double> ref = clear_bsgs(h, 128, 0, 20, 1.0);

    Plaintext a;
    E.dec->decrypt(out, a);
    vector<double> va;
    E.enc->decode(a, va);
    double err = 0, mag = 1e-30;
    for (size_t i = 0; i < va.size(); i++)
    {
        err = max(err, fabs(va[i] - ref[i]));
        mag = max(mag, fabs(ref[i]));
    }
    printf("check,%s,%.3e,%s,mag=%.3e\n", net, err / mag, err / mag < 1e-3 ? "PASS" : "FAIL", mag);
    return 0;
}
