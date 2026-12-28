/* Checks the split-layout linear-layer kernels (hoisted rotation, bsgs_inner,
   rotate_sum) against SEAL at N = 2^15 with the 32 moduli of bootstrapping.
   The exit code is 1 if a check fails. */
#include <seal/seal.h>
#include "seal/upmem/host/lc_layout.h"
#include "seal/upmem/host/upmem_backend.h"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <memory>
#include <vector>
using namespace std;
using namespace seal;
namespace ub = seal::upmem::upmem_backend;
namespace lc = seal::upmem::upmem_backend::lc;

int main(int argc, char **argv)
{
    const size_t limbs = argc > 1 ? atoi(argv[1]) : 17;
    vector<int> bits{ 51 };
    for (int i = 0; i < 16; i++)
        bits.push_back(46);
    for (int i = 0; i < 14; i++)
        bits.push_back(51);
    bits.push_back(51);
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(1 << 15);
    parms.set_coeff_modulus(CoeffModulus::Create(1 << 15, bits));
    parms.set_secret_key_hamming_weight(192);
    parms.set_sparse_slots(1 << 13);
    SEALContext ctx(parms, true, sec_level_type::none);
    KeyGenerator kg(ctx);
    PublicKey pk;
    kg.create_public_key(pk);
    GaloisKeys gk;
    vector<int> steps{ 1, 32, 1024, 7168 };
    kg.create_galois_keys(steps, gk);
    CKKSEncoder enc(ctx);
    Encryptor encr(ctx, pk);
    Decryptor dec(ctx, kg.secret_key());
    Evaluator ev(ctx, enc);
    upmem::dispatch_flag() = false;
    auto cd = ctx.first_context_data();
    while (cd->parms().coeff_modulus().size() != limbs)
        cd = cd->next_context_data();
    auto pid = cd->parms_id();
    const double scale = pow(2.0, 46);
    vector<double> v(enc.slot_count());
    for (size_t i = 0; i < v.size(); i++)
        v[i] = sin(0.01 * (i % 8192));
    Plaintext p;
    enc.encode(v, pid, scale, p);
    Ciphertext x;
    encr.encrypt(p, x);
    int fails = 0;
    auto same = [&](const char *name, const Ciphertext &a, const Ciphertext &b) {
        const bool ok = a.size() == b.size() && a.parms_id() == b.parms_id() &&
                        memcmp(
                            a.data(), b.data(), a.size() * a.poly_modulus_degree() * a.coeff_modulus_size() * 8) == 0;
        printf("%-28s limbs=%zu %s\n", name, limbs, ok ? "OK" : "WRONG");
        fails += !ok;
    };
    auto cmp = [&](const char *name, const Ciphertext &a, const Ciphertext &b) {
        Plaintext pa, pb;
        dec.decrypt(a, pa);
        dec.decrypt(b, pb);
        vector<double> va, vb;
        enc.decode(pa, va);
        enc.decode(pb, vb);
        double e = 0, m = 0;
        for (size_t i = 0; i < va.size(); i++)
        {
            e = max(e, fabs(va[i] - vb[i]));
            m = max(m, fabs(vb[i]));
        }
        const bool ok = e < 1e-4 * max(m, 1e-9) + 1e-6;
        printf("%-28s limbs=%zu max_ref=%.3e max_err=%.3e %s\n", name, limbs, m, e, ok ? "OK" : "WRONG");
        fails += !ok;
        fflush(stdout);
    };
    /* 1. hoisted rotations: reference first, then check that the call leaves x and the keys intact */
    vector<int> st{ 1, 32, 1024 };
    Ciphertext x0 = x, rbefore;
    ev.rotate_vector(x, 1, gk, rbefore);
    vector<Ciphertext> hv;
    ub::rotate_hoisted_upmem(x, st, gk, ctx, hv);
    same("input unchanged", x0, x);
    Ciphertext rafter;
    ev.rotate_vector(x0, 1, gk, rafter);
    same("keys unchanged", rbefore, rafter);
    for (size_t i = 0; i < st.size(); i++)
    {
        Ciphertext r;
        ev.rotate_vector(x, st[i], gk, r);
        char nm[64];
        snprintf(nm, sizeof nm, "rotate_hoisted %d", st[i]);
        cmp(nm, hv[i], r);
    }
    /* 2. bsgs_inner: out[j] = sum_i baby[i] * diag[j][i] */
    vector<double> w(enc.slot_count());
    for (size_t i = 0; i < w.size(); i++)
        w[i] = 0.25 * cos(0.03 * (i % 8192));
    Plaintext d;
    enc.encode(w, pid, (double)cd->parms().coeff_modulus().back().value(), d);
    vector<Ciphertext> baby{ x, hv[0] };
    vector<const Ciphertext *> bp{ &baby[0], &baby[1] };
    vector<vector<const uint64_t *>> dg{ { d.data(), d.data() }, { nullptr, d.data() } };
    vector<Ciphertext> inner(2, x);
    lc::bsgs_inner(bp, dg, inner, ctx);
    Ciphertext r0, r1, t;
    ev.multiply_plain(baby[0], d, r0);
    ev.multiply_plain(baby[1], d, t);
    ev.add_inplace(r0, t);
    ev.multiply_plain(baby[1], d, r1);
    inner[0].scale() = r0.scale();
    inner[1].scale() = r1.scale();
    cmp("bsgs_inner giant 0", inner[0], r0);
    cmp("bsgs_inner giant 1 (null)", inner[1], r1);
    /* 3. rotate_sum: out = inner0 + rot(inner1, 7168) */
    Ciphertext out;
    ub::rotate_sum_upmem(inner, vector<int>{ 0, 7168 }, gk, ctx, out);
    Ciphertext ref = r1;
    ev.rotate_vector_inplace(ref, 7168, gk);
    ev.add_inplace(ref, r0);
    out.scale() = ref.scale();
    cmp("rotate_sum {0, 7168}", out, ref);
    return fails != 0;
}
