#include "seal/seal.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace std;
using namespace seal;

template <typename T>
inline void print_vector(std::vector<T> vec, std::size_t print_size = 4, int prec = 3)
{
    /*
    Save the formatting information for std::cout.
    */
    std::ios old_fmt(nullptr);
    old_fmt.copyfmt(std::cout);

    std::size_t slot_count = vec.size();

    std::cout << std::fixed << std::setprecision(prec);
    std::cout << std::endl;
    if (slot_count <= 2 * print_size)
    {
        std::cout << "    [";
        for (std::size_t i = 0; i < slot_count; i++)
        {
            std::cout << " " << vec[i] << ((i != slot_count - 1) ? "," : " ]\n");
        }
    }
    else
    {
        vec.resize(std::max(vec.size(), 2 * print_size));
        std::cout << "    [";
        for (std::size_t i = 0; i < print_size; i++)
        {
            std::cout << " " << vec[i] << ",";
        }
        if (vec.size() > 2 * print_size)
        {
            std::cout << " ...,";
        }
        for (std::size_t i = slot_count - print_size; i < slot_count; i++)
        {
            std::cout << " " << vec[i] << ((i != slot_count - 1) ? "," : " ]\n");
        }
    }
    std::cout << std::endl;

    /*
    Restore the old std::cout formatting.
    */
    std::cout.copyfmt(old_fmt);
}

int main(int argc, char **argv)
{
    // Runtime options: -n <poly_modulus_degree> -b <coeff_bits> -l <limbs>
    int poly_modulus_degree = 8192;
    int coeff_bits = 40;
    int limbs = 1;
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) == "-n" && i + 1 < argc)
        {
            poly_modulus_degree = atoi(argv[++i]);
        }
        else if (std::string(argv[i]) == "-b" && i + 1 < argc)
        {
            coeff_bits = atoi(argv[++i]);
        }
        else if (std::string(argv[i]) == "-l" && i + 1 < argc)
        {
            limbs = atoi(argv[++i]);
        }
    }

    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(poly_modulus_degree);

    // Try a set of candidate coeff_modulus vectors until we get a usable SEALContext.
    std::vector<std::vector<int>> candidates = { { 60, (int)coeff_bits },
                                                 { (int)coeff_bits, (int)coeff_bits },
                                                 { 40, 40, (int)coeff_bits },
                                                 { 60, 40, (int)coeff_bits },
                                                 { (int)coeff_bits } };

    bool parms_ok = false;
    for (auto &cand : candidates)
    {
        try
        {
            parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, cand));
            SEALContext ctx_try(parms);
            // Try to create a KeyGenerator to ensure parameters are usable.
            try
            {
                KeyGenerator kg(ctx_try);
                if (ctx_try.using_keyswitching() || cand.size() > 1)
                {
                    parms_ok = true;
                    break;
                }
            }
            catch (...)
            {
                // continue trying other candidates
            }
        }
        catch (...)
        {
            // candidate invalid, try next
        }
    }

    if (!parms_ok)
    {
        // Last resort: try single-modulus and let SEAL throw later if unusable.
        parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, { (int)coeff_bits }));
    }

    double scale = pow(2.0, 40);

    SEALContext context(parms);
    try
    {
        KeyGenerator keygen(context);
        auto secret_key = keygen.secret_key();
        PublicKey public_key;
        keygen.create_public_key(public_key);
        RelinKeys relin_keys;
        keygen.create_relin_keys(relin_keys);
        GaloisKeys gal_keys;
        keygen.create_galois_keys(gal_keys);
        Encryptor encryptor(context, public_key);
        Evaluator evaluator(context);
        Decryptor decryptor(context, secret_key);

        CKKSEncoder encoder(context);
        size_t slot_count = encoder.slot_count();

        vector<double> input_1, input_2;

        input_1.reserve(slot_count);
        double curr_point = 1.1;
        double step_size = 1.0 / (static_cast<double>(slot_count) - 1);
        for (size_t i = 0; i < slot_count; i++)
        {
            input_1.push_back(curr_point);
            curr_point += step_size;
        }
        print_vector(input_1, 3, 7);
        Plaintext x_plain_1;
        encoder.encode(input_1, scale, x_plain_1);
        Ciphertext x_encrypted_1;
        encryptor.encrypt(x_plain_1, x_encrypted_1);

        input_2.reserve(slot_count);
        curr_point = 0.1;
        step_size = 1.0 / (static_cast<double>(slot_count) - 1);
        for (size_t i = 0; i < slot_count; i++)
        {
            input_2.push_back(curr_point);
            curr_point += step_size;
        }
        print_vector(input_2, 3, 7);
        Plaintext x_plain_2;
        encoder.encode(input_2, scale, x_plain_2);
        Ciphertext x_encrypted_2;
        encryptor.encrypt(x_plain_2, x_encrypted_2);

        std::cout << "UPMEM subtract" << std::endl;
        Ciphertext x_encrypted_upmem;
        auto t0 = std::chrono::steady_clock::now();
        evaluator.sub_upmem(x_encrypted_1, x_encrypted_2, x_encrypted_upmem, limbs);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t1 - t0).count();
        std::cout << "DPU Kernel Time (ms): " << ms << std::endl;

        Plaintext plain_result_upmem;
        decryptor.decrypt(x_encrypted_upmem, plain_result_upmem);
        vector<double> result_upmem;
        encoder.decode(plain_result_upmem, result_upmem);
        print_vector(result_upmem, 3, 7);
    }
    catch (const std::exception &e)
    {
        std::cerr << "SEAL error: " << e.what() << std::endl;
        return 0;
    }

    return 0;
}
