#pragma once
#include <cstddef>
#include <cstdint>
#include "seal/ciphertext.h"
#include "seal/context.h"
#include "seal/plaintext.h"

/* Element-wise ciphertext operations on the DPUs. Every operation works in place on its first operand,
   which must be in NTT form (hadd, hsub, and negate also accept coefficient form). The functions do not
   update the scale of the ciphertext. */
namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {
            /* HAdd and HSub of the first `size` polynomials */
            void hadd(Ciphertext &a, const Ciphertext &b, std::size_t size, const SEALContext &context);
            void hsub(Ciphertext &a, const Ciphertext &b, std::size_t size, const SEALContext &context);
            void negate(Ciphertext &a, const SEALContext &context);
            /* PMul and ScalarMul of a ciphertext of two polynomials */
            void pmul(Ciphertext &a, const Plaintext &plain, const SEALContext &context);
            void scalar_mul(Ciphertext &a, std::uint64_t scalar, const SEALContext &context);
            /* CMul of two ciphertexts of two polynomials. `a` receives three polynomials. */
            void cmul(Ciphertext &a, const Ciphertext &b, const SEALContext &context);
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
