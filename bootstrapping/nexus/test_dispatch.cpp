/* Checks that every Evaluator operation routed to the DPUs (HEPIM_DISPATCH)
   produces the same ciphertext as SEAL on the host, bit for bit, at
   N = 2^15 and at two levels. The exit code is 1 if a check fails. */
#include "seal/seal.h"
#include "seal/upmem/host/upmem_backend.h"
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
using namespace std;
using namespace seal;

static bool same(const Ciphertext &a, const Ciphertext &b)
{
    if (a.size() != b.size() || a.parms_id() != b.parms_id() || a.is_ntt_form() != b.is_ntt_form())
        return false;
    if (a.scale() != b.scale())
        return false;
    return memcmp(a.data(), b.data(), a.size() * a.poly_modulus_degree() * a.coeff_modulus_size() * 8) == 0;
}

int main()
{
    const size_t N = 1 << 15;
    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(N);
    vector<int> bits{ 51 };
    for (int i = 0; i < 8; i++)
        bits.push_back(46);
    bits.push_back(51);
    parms.set_coeff_modulus(CoeffModulus::Create(N, bits));
    parms.set_secret_key_hamming_weight(192);
    parms.set_sparse_slots(1 << 13);
    SEALContext ctx(parms, true, sec_level_type::none);
    KeyGenerator kg(ctx);
    PublicKey pk;
    kg.create_public_key(pk);
    RelinKeys rk;
    kg.create_relin_keys(rk);
    GaloisKeys gk;
    vector<int> steps{ 1, 2, 4, 64, 512, -3 };
    vector<uint32_t> elts;
    for (int s : steps)
        elts.push_back(ctx.key_context_data()->galois_tool()->get_elt_from_step(s));
    elts.push_back(2 * N - 1); /* complex conjugation */
    kg.create_galois_keys(elts, gk);
    CKKSEncoder enc(ctx);
    Encryptor encr(ctx, pk);
    Evaluator ev(ctx, enc);
    const double scale = pow(2.0, 46);
    vector<double> v1(enc.slot_count()), v2(enc.slot_count());
    for (size_t i = 0; i < v1.size(); i++)
    {
        v1[i] = sin(0.01 * i);
        v2[i] = cos(0.02 * i);
    }
    Plaintext p1, p2;
    enc.encode(v1, scale, p1);
    enc.encode(v2, scale, p2);
    Ciphertext a, b;
    encr.encrypt(p1, a);
    encr.encrypt(p2, b);

    int fails = 0, total = 0;
    auto check = [&](const string &name, function<void(Ciphertext &)> op) {
        for (int lvl = 0; lvl < 2; lvl++)
        {
            Ciphertext x = a;
            if (lvl)
                ev.mod_switch_to_inplace(
                    x, ctx.first_context_data()->next_context_data()->next_context_data()->parms_id());
            Ciphertext ref = x, pim = x;
            upmem::dispatch_flag() = false;
            op(ref);
            upmem::dispatch_flag() = true;
            op(pim);
            upmem::dispatch_flag() = false;
            bool ok = same(ref, pim);
            total++;
            if (!ok)
                fails++;
            printf("%-22s limbs=%zu %s\n", name.c_str(), x.coeff_modulus_size(), ok ? "EQUAL" : "DIFFERENT");
            fflush(stdout);
        }
    };
    auto at = [&](const Ciphertext &x, const Ciphertext &y) {
        Ciphertext z = y;
        ev.mod_switch_to_inplace(z, x.parms_id());
        return z;
    };
    auto atp = [&](const Ciphertext &x, const Plaintext &p) {
        Plaintext q = p;
        ev.mod_switch_to_inplace(q, x.parms_id());
        return q;
    };
    check("add", [&](Ciphertext &x) { ev.add_inplace(x, at(x, b)); });
    check("add_self", [&](Ciphertext &x) { ev.add_inplace(x, x); });
    check("sub", [&](Ciphertext &x) { ev.sub_inplace(x, at(x, b)); });
    check("negate", [&](Ciphertext &x) { ev.negate_inplace(x); });
    check("add_plain", [&](Ciphertext &x) { ev.add_plain_inplace(x, atp(x, p2)); });
    check("sub_plain", [&](Ciphertext &x) { ev.sub_plain_inplace(x, atp(x, p2)); });
    check("multiply_plain", [&](Ciphertext &x) { ev.multiply_plain_inplace(x, atp(x, p2)); });
    check("multiply", [&](Ciphertext &x) { ev.multiply_inplace(x, at(x, b)); });
    check("square", [&](Ciphertext &x) { ev.square_inplace(x); });
    check("multiply_relin", [&](Ciphertext &x) {
        ev.multiply_inplace(x, at(x, b));
        ev.relinearize_inplace(x, rk);
    });
    check("mul_relin_rescale", [&](Ciphertext &x) {
        ev.multiply_inplace(x, at(x, b));
        ev.relinearize_inplace(x, rk);
        ev.rescale_to_next_inplace(x);
    });
    for (int s : steps)
        check("rotate " + to_string(s), [&](Ciphertext &x) { ev.rotate_vector_inplace(x, s, gk); });
    check("conjugate", [&](Ciphertext &x) { ev.complex_conjugate_inplace(x, gk); });
    check("intt_ntt", [&](Ciphertext &x) {
        ev.transform_from_ntt_inplace(x);
        ev.transform_to_ntt_inplace(x);
    });
    check("intt", [&](Ciphertext &x) { ev.transform_from_ntt_inplace(x); });
    check("multiply_const", [&](Ciphertext &x) { ev.multiply_const_inplace(x, 0.37); });
    check("add_const", [&](Ciphertext &x) { ev.add_const_inplace(x, 0.37); });
    printf("dispatch check: %d/%d equal\n", total - fails, total);
    return fails != 0;
}
