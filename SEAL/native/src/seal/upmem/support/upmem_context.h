#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>
#include <getopt.h>
#include <assert.h>
#include <math.h>
#include <time.h>
#include <memory>
#include "seal/context.h"

namespace seal { namespace upmem { namespace upmem_backend {
class UpmemPrecomp
{
public:
    UpmemPrecomp(
        std::shared_ptr<const SEALContext::ContextData> &context_data, const uint64_t n_rows, const uint64_t n_columns);
    void setNTTTwiddleFactors(
        std::shared_ptr<const SEALContext::ContextData> &context_data, const uint64_t n_rows, const uint64_t n_columns);
    void setAutoIndexMap(std::shared_ptr<const SEALContext::ContextData> &context_data);
    void setPjHatInvModpj(std::shared_ptr<const SEALContext::ContextData> &context_data);
    void setPjHatModqj(std::shared_ptr<const SEALContext::ContextData> &context_data);

    std::vector<std::shared_ptr<uint64_t>> get_forward_twfs() const { return forward_twfs_; }

    std::vector<std::shared_ptr<uint64_t>> get_inverse_twfs() const { return inverse_twfs_; }

private:
    std::shared_ptr<uint64_t> outerNTTTwiddleFactors_;
    std::shared_ptr<uint64_t> outerInvNTTTwiddleFactors_;

    std::shared_ptr<uint64_t> innerRowNTTTwiddleFactors_;
    std::shared_ptr<uint64_t> innerColNTTTwiddleFactors_;

    std::shared_ptr<uint64_t> innerRowInvNTTTwiddleFactors_;
    std::shared_ptr<uint64_t> innerColInvNTTTwiddleFactors_;

    std::vector<std::shared_ptr<uint64_t>> forward_twfs_;
    std::vector<std::shared_ptr<uint64_t>> inverse_twfs_;

    std::shared_ptr<std::shared_ptr<uint64_t>> pjHatInvModpj;
    std::shared_ptr<uint64_t> pjHatModqj;

    std::shared_ptr<std::shared_ptr<uint64_t>> AutomorphismIndexMap;
};
}}} // namespace seal::upmem::upmem_backend
