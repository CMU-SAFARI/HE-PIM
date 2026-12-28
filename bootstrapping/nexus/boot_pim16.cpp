/* NEXUS CKKS bootstrapping (Bootstrapper::bootstrap_3) on the UPMEM PIM system.

   The NEXUS bootstrapper (src/bootstrapping of NEXUS, unmodified) runs against
   the SEAL of this directory with the SEAL-4.1-bs extensions merged in. With the
   dispatch switch on, every CKKS ciphertext operation the bootstrapper issues
   through SEAL's Evaluator (add, sub, negate, multiply, square, relinearize,
   rescale, plaintext add/sub/multiply, NTT and inverse NTT, rotation and
   conjugation) executes on the DPUs. The host encodes plaintexts (diagonals and
   constants, as NEXUS does on the CPU), performs ModRaise's centered lift of
   limb 0 into every limb, drops limbs (mod_switch_to), and moves data.

   Parameters are those of NEXUS at its original degree: N = 2^16, 2^14 sparse
   slots, Hamming weight 192, primes {51, 46 x 15, 51 x 14, 51 special}, cosine
   degree 59, K = 25, double-angle factor 2.

   The same input is bootstrapped twice: on the host CPU (SEAL, dispatch off,
   the NEXUS CPU baseline) and on the PIM system (dispatch on). Every routed
   operation is bit-exact with SEAL, so the two output ciphertexts must be
   identical; both are also decrypted and compared with the input.

   Output (stdout, CSV):
     boot,cpu,<total_ms>
     boot,pim,<total_ms>,<dpu_ms>,<xfer_ms>,<host_ms>,<xchg_ms>,<perm_ms>,<encode_ms>,<other_ms>
     check,<bit_equal 0|1>,<cpu_mean_err>,<pim_mean_err>,<out_limbs> */
#include <NTL/RR.h>
#include <seal/seal.h>
#include "seal/upmem/host/upmem_backend.h"
#include "seal/upmem/host/lc_layout.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>

#include "Bootstrapper.h"

using namespace std;
using namespace seal;
namespace lc = seal::upmem::upmem_backend::lc;

static double now_ms()
{
    return chrono::duration<double, milli>(chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    long boundary_K = 25;
    long deg = 59;
    long scale_factor = 2;
    long inverse_deg = 1;
    long logN = 16;
    long loge = 10;
    long logn = 14;
    long sparse_slots = (1 << logn);
    int logp = 46;
    int logq = 51;
    int log_special_prime = 51;
    int secret_key_hamming_weight = 192;
    int remaining_level = 15;
    int boot_level = 14;
    int total_level = remaining_level + boot_level;

    vector<int> coeff_bit_vec;
    coeff_bit_vec.push_back(logq);
    for (int i = 0; i < remaining_level; i++)
        coeff_bit_vec.push_back(logp);
    for (int i = 0; i < boot_level; i++)
        coeff_bit_vec.push_back(logq);
    coeff_bit_vec.push_back(log_special_prime);

    EncryptionParameters parms(scheme_type::ckks);
    double scale = pow(2.0, logp);
    size_t poly_modulus_degree = (size_t)(1 << logN);
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, coeff_bit_vec));
    parms.set_secret_key_hamming_weight(secret_key_hamming_weight);
    parms.set_sparse_slots(sparse_slots);
    SEALContext context(parms, true, sec_level_type::none);

    KeyGenerator keygen(context);
    auto secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);
    RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);
    GaloisKeys gal_keys;
    CKKSEncoder encoder(context);
    Encryptor encryptor(context, public_key);
    Evaluator evaluator(context, encoder);
    Decryptor decryptor(context, secret_key);
    size_t slot_count = encoder.slot_count();

    upmem::dispatch_flag() = false; /* setup on the host, as NEXUS */
    Bootstrapper bootstrapper(
        loge, logn, logN - 1, total_level, scale, boundary_K, deg, scale_factor, inverse_deg, context, keygen, encoder,
        encryptor, decryptor, evaluator, relin_keys, gal_keys);
    double t0 = now_ms();
    bootstrapper.prepare_mod_polynomial();
    vector<int> gal_steps_vector;
    gal_steps_vector.push_back(0);
    for (int i = 0; i < logN - 1; i++)
        gal_steps_vector.push_back((1 << i));
    bootstrapper.addLeftRotKeys_Linear_to_vector_3(gal_steps_vector);
    keygen.create_galois_keys(gal_steps_vector, gal_keys);
    bootstrapper.slot_vec.push_back(logn);
    bootstrapper.generate_LT_coefficient_3();
    fprintf(
        stderr, "[boot] setup %.0f ms, %zu galois steps, %zu limbs at key level\n", now_ms() - t0,
        gal_steps_vector.size(), context.key_context_data()->parms().coeff_modulus().size());

    mt19937_64 rnd(12345);
    uniform_real_distribution<double> dist(-1, 1);
    vector<double> sparse(sparse_slots), input(slot_count), before(slot_count), after_cpu(slot_count),
        after_pim(slot_count);
    for (long i = 0; i < sparse_slots; i++)
        sparse[i] = dist(rnd);
    for (size_t i = 0; i < slot_count; i++)
        input[i] = sparse[i % sparse_slots];
    Plaintext plain;
    Ciphertext cipher;
    encoder.encode(input, scale, plain);
    encryptor.encrypt(plain, cipher);
    for (int i = 0; i < total_level; i++)
        evaluator.mod_switch_to_next_inplace(cipher);
    decryptor.decrypt(cipher, plain);
    encoder.decode(plain, before);

    auto mean_err = [&](const Ciphertext &c, vector<double> &out) {
        Plaintext p;
        decryptor.decrypt(c, p);
        encoder.decode(p, out);
        double e = 0;
        for (long i = 0; i < sparse_slots; i++)
            e += fabs(before[i] - out[i]);
        return e / sparse_slots;
    };

    /* CPU: SEAL on one host core (the NEXUS CPU baseline) */
    Ciphertext in_cpu = cipher, out_cpu;
    double tc = now_ms();
    bootstrapper.bootstrap_3(out_cpu, in_cpu);
    tc = now_ms() - tc;
    printf("boot,cpu,%.1f\n", tc);
    fflush(stdout);

    /* PIM: warm-up run (DPU allocation, kernel loads, twiddle and key pushes), then the timed run */
    upmem::dispatch_flag() = true;
    {
        Ciphertext w = cipher, o;
        double tw = now_ms();
        bootstrapper.bootstrap_3(o, w);
        fprintf(stderr, "[boot] pim warm-up %.0f ms\n", now_ms() - tw);
    }
    /* timed PIM runs, each checked against the CPU output bit for bit */
    const int reps = argc > 1 ? atoi(argv[1]) : 1;
    double ec = mean_err(out_cpu, after_cpu);
    bool all_equal = true;
    for (int rep = 0; rep < reps; rep++)
    {
        upmem::dispatch_flag() = true;
        lc::Stats s0 = lc::stats();
        double e0 = upmem::encode_ms();
        Ciphertext in_pim = cipher, out_pim;
        double tp = now_ms();
        bootstrapper.bootstrap_3(out_pim, in_pim);
        tp = now_ms() - tp;
        upmem::dispatch_flag() = false;
        lc::Stats s1 = lc::stats();
        const double dpu = s1.dpu_ms - s0.dpu_ms, xfer = s1.xfer_ms - s0.xfer_ms, host = s1.host_ms - s0.host_ms;
        const double xchg = s1.xchg_ms - s0.xchg_ms, perm = s1.perm_ms - s0.perm_ms, enc = upmem::encode_ms() - e0;
        printf(
            "boot,pim,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n", tp, dpu, xfer, host, xchg, perm, enc,
            tp - dpu - xfer - host - enc);
        bool equal = out_cpu.size() == out_pim.size() && out_cpu.parms_id() == out_pim.parms_id() &&
                     out_cpu.scale() == out_pim.scale() &&
                     memcmp(
                         out_cpu.data(), out_pim.data(),
                         out_cpu.size() * out_cpu.poly_modulus_degree() * out_cpu.coeff_modulus_size() * 8) == 0;
        all_equal &= equal;
        double ep = mean_err(out_pim, after_pim);
        printf("check,%d,%.3e,%.3e,%zu\n", equal ? 1 : 0, ec, ep, out_pim.coeff_modulus_size());
        fflush(stdout);
    }
    return !all_equal;
}
