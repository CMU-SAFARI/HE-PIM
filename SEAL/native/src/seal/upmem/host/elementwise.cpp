#include "seal/upmem/host/elementwise.h"
#include "seal/upmem/host/lc_layout.h"
#include <stdexcept>

namespace seal
{
    namespace upmem
    {
        namespace upmem_backend
        {

            void hadd(Ciphertext &a, const Ciphertext &b, std::size_t size, const SEALContext &context)
            {
                lc::prepare(a.poly_modulus_degree());
                lc::ct_ew(EW_ADD, a, &b, size, context);
            }

            void hsub(Ciphertext &a, const Ciphertext &b, std::size_t size, const SEALContext &context)
            {
                lc::prepare(a.poly_modulus_degree());
                lc::ct_ew(EW_SUB, a, &b, size, context);
            }

            void negate(Ciphertext &a, const SEALContext &context)
            {
                lc::prepare(a.poly_modulus_degree());
                lc::ct_ew(EW_NEG, a, nullptr, a.size(), context);
            }

            void pmul(Ciphertext &a, const Plaintext &plain, const SEALContext &context)
            {
                lc::prepare(a.poly_modulus_degree());
                if (a.size() != 2)
                    throw std::invalid_argument("pmul: the ciphertext must have two polynomials");
                lc::ct_ew(EW_PMUL, a, nullptr, 2, context, plain.data());
            }

            void scalar_mul(Ciphertext &a, std::uint64_t scalar, const SEALContext &context)
            {
                lc::prepare(a.poly_modulus_degree());
                if (a.size() != 2)
                    throw std::invalid_argument("scalar_mul: the ciphertext must have two polynomials");
                lc::ct_ew(EW_SMUL, a, nullptr, 2, context, nullptr, scalar);
            }

            void cmul(Ciphertext &a, const Ciphertext &b, const SEALContext &context)
            {
                lc::prepare(a.poly_modulus_degree());
                if (a.size() < 3)
                    a.resize(context, a.parms_id(), 3);
                lc::ct_ew(EW_CMUL3, a, &b, 3, context);
            }
        } // namespace upmem_backend
    } // namespace upmem
} // namespace seal
