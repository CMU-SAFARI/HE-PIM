/*
*	Number Theoretic Transform implementation with 4-Step 2D NTT
*	with a look-up table (LUT) and log Q value of 59 bit with Barrett and Montgomery reduction
*	Designed to run with 16 Tasklets up to N=65536
*/
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef BUILD_AS_LIBRARY
#include <string.h>
#include <stddef.h>
// Provide minimal host-side stubs so the DPU NTT source can be built and linked
// into a host executable for testing. These are not functional replacements
// for the DPU runtime; they only allow compilation and basic linking.
#define __mram_ptr

static inline unsigned int me(void) { return 0; }

static inline void *mem_alloc(size_t s) { return malloc(s); }

static inline void mem_reset(void) { /* no-op */ }

static inline void mram_read(const void *src, void *dst, size_t n) { memcpy(dst, src, n); }

static inline void mram_write(const void *src, void *dst, size_t n) { memcpy((void *)dst, src, n); }

static inline void barrier_wait(void *b) { (void)b; }

#define BARRIER_INIT(a, b) static int a = 0
#define DPU_MRAM_HEAP_POINTER 0
#else
#include <defs.h>
#include <mram.h>
#include <alloc.h>
#include <perfcounter.h>
#include <barrier.h>
#endif
#include "seal/upmem/support/ntt_context.h"
#include "seal/upmem/support/cuintarithsmallmod.h"

__host ntt_context NTT_CONTEXT;

BARRIER_INIT(my_barrier, NR_TASKLETS);

uint64_t find_log(uint64_t num)
{
    uint64_t cnt = 0;
    while (num > 1)
    {
        cnt++;
        num = num >> 1;
    }
    return cnt;
}

uint64_t modmul(uint64_t a, uint64_t b, uint64_t *ab, uint64_t Q, uint64_t *barrett_const_ratio)
{
    multiply_uint64(a, b, ab);
    return barrett_128_core(ab, Q, barrett_const_ratio);
}

/*
# Merged NTT with pre-processing (optimized) (iterative)
# A: input polynomial (standard order)
# Psi: 2n-th root of unity
# q: modulus
# B: output polynomial (bit-reversed order)
*/
void ct_merged_ntt(uint64_t B[], uint64_t q, uint64_t N, uint64_t CT_PSI, uint64_t *barrett_const_ratio)
{
    uint64_t t, m, j1, j2, S, U, V, i, j; //num, Psi_pow ,l
    uint64_t *tw = (uint64_t *)mem_alloc(8);
    t = N;
    m = 1;
    uint64_t ab[2] = { 0, 0 };

    while (m < N)
    {
        t = t >> 1;
        for (i = 0; i < m; i++)
        {
            j1 = 2 * i * t;
            j2 = j1 + t;

            mram_read((__mram_ptr void const *)(CT_PSI + (m + i) * sizeof(uint64_t)), tw, 8);

            S = *(tw);
            for (j = j1; j < j2; j++)
            {
                U = B[j];
                V = modmul(B[j + t], S, ab, q, barrett_const_ratio);

                B[j] = add_uint_mod(U, V, q);
                B[j + t] = add_uint_mod(U - V, q, q);
            }
        }
        m = m << 1;
    }
}

/*
# Merged INTT with post-processing (optimized) (iterative)
# A: input polynomial (Bit-reversed order)
# Psi: 2n-th root of unity
# q: modulus
# B: output polynomial (standard order)
*/
void gs_merged_intt(uint64_t B[], uint64_t q, uint64_t N, uint64_t GS_PSI, uint64_t *barrett_const_ratio)
{
    uint64_t t, m, j1, j2, S, U, V, N_inv, out, carry; //,Psi_pow,l

    uint64_t *tw = (uint64_t *)mem_alloc(8);

    t = 1;
    m = N;
    uint64_t ab[2] = { 0, 0 };

    while (m > 1)
    {
        j1 = 0;
        m = m >> 1;

        for (int i = 0; i < m; i++)
        {
            j2 = j1 + t;

            mram_read((__mram_ptr void const *)(GS_PSI + (m + i) * sizeof(uint64_t)), tw, 8);
            S = (*tw);

            for (int j = j1; j < j2; j++)
            {
                U = B[j];
                V = B[j + t];

                B[j] = add_uint_mod(U, V, q);
                carry = add_uint64(U - V, q, &out);
                B[j + t] = modmul(out, S, ab, q, barrett_const_ratio);
            }
            j1 = j1 + (t << 1);
        }
        t = t << 1;
    }

    mram_read((__mram_ptr void const *)(GS_PSI), tw, 8);

    N_inv = *(tw);

    for (int i = 0; i < N; i++)
        B[i] = modmul(B[i], N_inv, ab, q, barrett_const_ratio);
}

extern int ntt(void);

#ifndef BUILD_AS_LIBRARY
int main(void) { return ntt(); }
#endif

int ntt()
{
    unsigned int tasklet_id = me();
    if (tasklet_id == 0)
    {
        printf("tasklet_id = %u\n", tasklet_id);
        mem_reset(); // Reset the heap
    }

    uint64_t col_no, row_no;
    uint64_t i, j, byte_index; // flag = 1, k, tw
    uint64_t ab[2] = { 0, 0 };
    uint64_t MODULUS_VALUE, CONST_RATIO[3] = { 0, 0, 0 };

    // Barrier
    barrier_wait(&my_barrier);

    uint64_t base_modulus_addr = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.modulus_offset);
    uint64_t base_const_ratio_addr = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.const_ratio_offset);

    if (tasklet_id == 0)
    {
        printf("NTT Type: %s\n", NTT_CONTEXT.ntt_type == forward ? "Forward NTT" : "Inverse NTT");
        printf("Limb count: %lu\n", NTT_CONTEXT.limb_count);
        printf("N: %u\n", NTT_CONTEXT.N);
        printf("R: %u\n", NTT_CONTEXT.R);
        printf("C: %u\n", NTT_CONTEXT.C);
        printf("Size per DPU: %u\n", NTT_CONTEXT.size_in_bytes);
        printf("Limb size in bytes: %lu\n", NTT_CONTEXT.limb_size_in_bytes);
        printf("twf size in bytes for rows: %lu\n", NTT_CONTEXT.twf_size_in_bytes_FOR_rows);
        printf("twf size in bytes for cols: %lu\n", NTT_CONTEXT.twf_size_in_bytes_FOR_cols);
        printf("twf size in bytes per row: %lu\n", NTT_CONTEXT.twf_size_in_bytes_PER_row);
        printf("twf size in bytes per col: %lu\n", NTT_CONTEXT.twf_size_in_bytes_PER_col);
        for (uint8_t limb_id = 0; limb_id < NTT_CONTEXT.limb_count; limb_id++)
        {
            mram_read(
                (__mram_ptr void const *)(base_modulus_addr + limb_id * sizeof(uint64_t)), &MODULUS_VALUE,
                sizeof(uint64_t));
            printf("Modulus value for limb %u: %lu\n", limb_id, MODULUS_VALUE);
            mram_read(
                (__mram_ptr void const *)(base_const_ratio_addr + 3 * limb_id * sizeof(uint64_t)), &CONST_RATIO,
                3 * sizeof(uint64_t));
            printf("Const ratio for limb %uu: %lu %lu %lu\n", limb_id, CONST_RATIO[0], CONST_RATIO[1], CONST_RATIO[2]);
        }
    }
    // Barrier
    barrier_wait(&my_barrier);

    // Address of the current processing block in MRAM
    uint64_t B_mram;
    uint64_t *B_wram = (uint64_t *)mem_alloc(NTT_CONTEXT.wram_alloc_size);
    uint64_t *psi = (uint64_t *)mem_alloc(8);

    if (NTT_CONTEXT.ntt_type == forward)
    {
        uint64_t base_ct_mram = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.outer_twf_offset);
        uint64_t base_ct_psi_row = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.inner_row_twf_offset);
        uint64_t base_ct_psi_col = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.inner_col_twf_offset);

        //1st Step of NTT
        uint64_t base_tasklet = tasklet_id
                                << ((find_log(NTT_CONTEXT.col_dist) + 3)); //log base 2 of coefficent size is 3

        for (uint8_t limb_id = 0; limb_id < NTT_CONTEXT.limb_count; limb_id++)
        {
            B_mram = (uint64_t)(DPU_MRAM_HEAP_POINTER) + limb_id * NTT_CONTEXT.limb_size_in_bytes;
            uint64_t ct_mram = (uint64_t)(base_ct_mram + limb_id * NTT_CONTEXT.limb_size_in_bytes);
            uint64_t ct_psi_row = (uint64_t)(base_ct_psi_row + limb_id * NTT_CONTEXT.twf_size_in_bytes_FOR_rows);
            uint64_t ct_psi_col = (uint64_t)(base_ct_psi_col + limb_id * NTT_CONTEXT.twf_size_in_bytes_FOR_cols);

            mram_read(
                (__mram_ptr void const *)(base_modulus_addr + limb_id * sizeof(uint64_t)), &MODULUS_VALUE,
                sizeof(uint64_t));
            mram_read(
                (__mram_ptr void const *)(base_const_ratio_addr + 3 * limb_id * sizeof(uint64_t)), &CONST_RATIO,
                3 * sizeof(uint64_t));

            // Barrier
            barrier_wait(&my_barrier);

            for (byte_index = base_tasklet, col_no = 0; col_no < NTT_CONTEXT.col_dist; byte_index += 8, col_no++)
            {
                for (i = 0; i < NTT_CONTEXT.R; i++)
                {
                    mram_read(
                        (__mram_ptr void const *)(B_mram + byte_index + (i * NTT_CONTEXT.col_size)), &B_wram[i], 8);
                }
                ct_merged_ntt(B_wram, MODULUS_VALUE, NTT_CONTEXT.R, ct_psi_row, CONST_RATIO);

                for (i = 0; i < NTT_CONTEXT.R; i++)
                {
                    mram_write(&B_wram[i], (__mram_ptr void *)(B_mram + byte_index + (i * NTT_CONTEXT.col_size)), 8);
                }
            }

            // Barrier
            barrier_wait(&my_barrier);

            //2nd Step and 3rd step of NTT
            base_tasklet = tasklet_id << (find_log(NTT_CONTEXT.row_dist) + find_log(NTT_CONTEXT.col_size));

            // Barrier
            barrier_wait(&my_barrier);

            for (byte_index = base_tasklet, row_no = 0; row_no < NTT_CONTEXT.row_dist;
                 byte_index += NTT_CONTEXT.col_size, row_no++) //i++
            {
                // Barrier
                barrier_wait(&my_barrier);

                // Read buffer to current MRAM block
                mram_read((__mram_ptr void const *)(B_mram + byte_index), B_wram, NTT_CONTEXT.col_size);

                for (j = 0; j < NTT_CONTEXT.C; j++)
                {
                    mram_read((__mram_ptr void const *)(ct_mram + byte_index + j * 8), psi, 8);
                    B_wram[j] = modmul(B_wram[j], (*psi), ab, MODULUS_VALUE, CONST_RATIO);
                }

                ct_merged_ntt(B_wram, MODULUS_VALUE, NTT_CONTEXT.C, ct_psi_col, CONST_RATIO);

                // Write buffer to current MRAM block
                mram_write(B_wram, (__mram_ptr void *)(B_mram + byte_index), NTT_CONTEXT.col_size);
            }
        }
    }
    else if (NTT_CONTEXT.ntt_type == inverse)
    {
        uint64_t base_gs_mram = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.outer_twf_offset);
        uint64_t base_gs_psi_row = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.inner_row_twf_offset);
        uint64_t base_gs_psi_col = (uint64_t)(DPU_MRAM_HEAP_POINTER + NTT_CONTEXT.inner_col_twf_offset);

        //1st Step and 2nd step of INTT
        uint64_t base_tasklet = tasklet_id << (find_log(NTT_CONTEXT.row_dist) + find_log(NTT_CONTEXT.col_size));

        for (uint8_t limb_id = 0; limb_id < NTT_CONTEXT.limb_count; limb_id++)
        {
            B_mram = (uint64_t)(DPU_MRAM_HEAP_POINTER) + limb_id * NTT_CONTEXT.limb_size_in_bytes;
            uint64_t gs_mram = (uint64_t)(base_gs_mram + limb_id * NTT_CONTEXT.limb_size_in_bytes);
            uint64_t gs_psi_row = (uint64_t)(base_gs_psi_row + limb_id * NTT_CONTEXT.twf_size_in_bytes_FOR_rows);
            uint64_t gs_psi_col = (uint64_t)(base_gs_psi_col + limb_id * NTT_CONTEXT.twf_size_in_bytes_FOR_cols);

            mram_read(
                (__mram_ptr void const *)(base_modulus_addr + limb_id * sizeof(uint64_t)), &MODULUS_VALUE,
                sizeof(uint64_t));
            mram_read(
                (__mram_ptr void const *)(base_const_ratio_addr + 3 * limb_id * sizeof(uint64_t)), &CONST_RATIO,
                3 * sizeof(uint64_t));

            // Barrier
            barrier_wait(&my_barrier);

            for (byte_index = base_tasklet, row_no = 0; row_no < NTT_CONTEXT.row_dist;
                 byte_index += NTT_CONTEXT.col_size, row_no++) //,i++)
            {
                // Barrier
                barrier_wait(&my_barrier);

                // Read buffer to current MRAM block
                mram_read((__mram_ptr void const *)(B_mram + byte_index), B_wram, NTT_CONTEXT.col_size);

                gs_merged_intt(B_wram, MODULUS_VALUE, NTT_CONTEXT.C, gs_psi_col, CONST_RATIO);

                for (j = 0; j < NTT_CONTEXT.C; j++)
                {
                    mram_read((__mram_ptr void const *)(gs_mram + byte_index + j * 8), psi, 8);
                    B_wram[j] = modmul(B_wram[j], (*psi), ab, MODULUS_VALUE, CONST_RATIO);
                }

                // Write buffer to current MRAM block
                mram_write(B_wram, (__mram_ptr void *)(B_mram + byte_index), NTT_CONTEXT.col_size);
            }

            //3rd Step of INTT
            // Barrier
            barrier_wait(&my_barrier);

            base_tasklet = tasklet_id << ((find_log(NTT_CONTEXT.col_dist) + 3));

            for (byte_index = base_tasklet, col_no = 0; col_no < NTT_CONTEXT.col_dist; byte_index += 8, col_no++)
            {
                for (i = 0; i < NTT_CONTEXT.R; i++)
                {
                    mram_read(
                        (__mram_ptr void const *)(B_mram + byte_index + (i * NTT_CONTEXT.col_size)), &B_wram[i], 8);
                }

                gs_merged_intt(B_wram, MODULUS_VALUE, NTT_CONTEXT.R, gs_psi_row, CONST_RATIO);

                for (i = 0; i < NTT_CONTEXT.R; i++)
                {
                    mram_write(&B_wram[i], (__mram_ptr void *)(B_mram + byte_index + (i * NTT_CONTEXT.col_size)), 8);
                }
            }
        }
    }
    else
    {
        printf("Invalid NTT Direction.Only 2 directions allowed: `forward` and `inverse`");
        return 1;
    }

    return 0;
}
