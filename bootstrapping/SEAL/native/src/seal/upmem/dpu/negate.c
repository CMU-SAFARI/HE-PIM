#include <stdint.h>
#include <stdio.h>
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <perfcounter.h>
#include <barrier.h>

#include "seal/upmem/support/negate_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host negate_context NEGATE_CONTEXT;

BARRIER_INIT(my_barrier, NR_TASKLETS);

extern int negate(void);

int main(void) { return negate(); }

int negate()
{
    unsigned int tasklet_id = me();

    if (tasklet_id == 0)
    {
        printf("Executing Negate\n");
        mem_reset();
    }

    barrier_wait(&my_barrier);

    uint64_t input_size_dpu = NEGATE_CONTEXT.size_in_bytes;
    size_t input_size_per_tasklet = input_size_dpu / NR_TASKLETS;

    size_t ele_per_dpu = NEGATE_CONTEXT.limb_count * NEGATE_CONTEXT.N; // Total number of coefficients on DPU

    size_t ele_per_tasklet = ele_per_dpu / NR_TASKLETS; // Each tasklet processes 1/16 of the polynomial

    uint64_t MODULUS_VALUE = 0;

#if UPMEM_PRINT
    if (tasklet_id == 0)
    {
        printf("Negate on DPU\n");
        printf("No. of tasklets: %u\n", NR_TASKLETS);
        printf("No. of elements per tasklet: %zu\n", ele_per_tasklet);
        printf("Input size per tasklet (in bytes): %zu\n", input_size_per_tasklet);
        printf("Total input size on DPU (in bytes): %lu\n", input_size_dpu);
    }
#endif

    uint32_t blocks_per_tasklet =
        ele_per_tasklet / NEGATE_BLOCK_SIZE; // Each tasklet processes NEGATE_BLOCK_SIZE coefficients at a time
    if (ele_per_tasklet % NEGATE_BLOCK_SIZE != 0)
    {
        blocks_per_tasklet += 1;
    }

    uint64_t mram_base_addr_per_tasklet =
        (uint64_t)(DPU_MRAM_HEAP_POINTER + (tasklet_id * ele_per_tasklet * sizeof(uint64_t)));
    uint64_t modulus_base_addr_per_tasklet =
        (uint64_t)(DPU_MRAM_HEAP_POINTER + input_size_dpu + (tasklet_id * blocks_per_tasklet * sizeof(uint64_t)));

    uint64_t *cache_;
    if (ele_per_tasklet < NEGATE_BLOCK_SIZE)
    {
        cache_ = (uint64_t *)mem_alloc(input_size_per_tasklet);
    }
    else
    {
        cache_ = (uint64_t *)mem_alloc(NEGATE_BLOCK_SIZE * sizeof(uint64_t));
    }

    size_t current_batch_size;
    for (size_t b = 0; b < blocks_per_tasklet; ++b)
    {
        current_batch_size = NEGATE_BLOCK_SIZE;
        if (b == blocks_per_tasklet - 1 && (ele_per_tasklet % NEGATE_BLOCK_SIZE != 0))
        {
            current_batch_size = ele_per_tasklet % NEGATE_BLOCK_SIZE;
        }
        // Read a batch of coefficients from MRAM
        mram_read(
            (__mram_ptr void const *)(mram_base_addr_per_tasklet + b * NEGATE_BLOCK_SIZE * sizeof(uint64_t)), cache_,
            current_batch_size * sizeof(uint64_t));
        mram_read(
            (__mram_ptr void const *)(modulus_base_addr_per_tasklet + b * sizeof(uint64_t)), &MODULUS_VALUE,
            sizeof(uint64_t));

        // Perform negation on the batch
        for (size_t i = 0; i < current_batch_size; ++i)
        {
            cache_[i] = negate_uint_mod(cache_[i], MODULUS_VALUE);
        }

        // Write back the negated coefficients to MRAM
        mram_write(
            cache_, (__mram_ptr void *)(mram_base_addr_per_tasklet + b * NEGATE_BLOCK_SIZE * sizeof(uint64_t)),
            current_batch_size * sizeof(uint64_t));
    }

    barrier_wait(&my_barrier);

    return 0;
}
