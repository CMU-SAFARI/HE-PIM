#include <cstdint>
#include <vector>
extern "C"
{
#include <dpu.h>
#include <dpu_log.h>
#include <dpu_management.h>
}
#include "seal/ciphertext.h"
#include "seal/context.h"
#include "seal/relinkeys.h"
#include "seal/galoiskeys.h"

namespace seal { namespace upmem { namespace upmem_backend {
void relinearize_upmem(Ciphertext &encrypted, const RelinKeys &relin_keys, const SEALContext &context);
// Galois automorphism with Galois element galois_elt (e.g. 2N-1 for complex
// conjugation) followed by key switching, as SEAL's apply_galois_inplace.
void apply_galois_upmem(
    Ciphertext &encrypted, std::uint32_t galois_elt, const GaloisKeys &galois_keys, const SEALContext &context);
void rotate_upmem(Ciphertext &encrypted, int step, const GaloisKeys &galois_keys, const SEALContext &context);
void rotate_hoisted_upmem(
    const Ciphertext &ct, const std::vector<int> &steps, const GaloisKeys &gk, const SEALContext &context,
    std::vector<Ciphertext> &results);
// out = sum_j Rot(x[j], steps[j]) with one ModDown for the whole sum (deferred
// scale-down): the key-switch products of every rotation are accumulated in
// the extended basis P*Q. step 0 adds x[j] unrotated. The result decrypts to
// the same value as summing individual rotations; its noise differs slightly.
void rotate_sum_upmem(
    const std::vector<Ciphertext> &x, const std::vector<int> &steps, const GaloisKeys &gk, const SEALContext &context,
    Ciphertext &out);
}}} // namespace seal::upmem::upmem_backend
