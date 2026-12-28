#pragma once

#include "seal/upmem/host/negate.h"
#include "seal/upmem/host/addition.h"
#include "seal/upmem/host/subtraction.h"
#include "seal/upmem/host/multiplication.h"
#include "seal/upmem/host/upmem_ntt.h"
#include "seal/upmem/host/reduce_sum.h"
#include "seal/upmem/host/relinearize.h"
#include "seal/upmem/host/evalmod.h"

namespace seal { namespace upmem {
/* HEPIM_DISPATCH: route the Evaluator ciphertext operations to the DPUs
       (initialized from the environment, settable at run time for tests). */
bool &dispatch_flag();
/* time of the key switching routed through the Evaluator (relinearization, rotation, conjugation) */
double &ks_ms();
}} // namespace seal::upmem
