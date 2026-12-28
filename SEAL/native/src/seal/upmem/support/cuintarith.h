/* C version of native/src/seal/util/uintarith.h, for the DPU kernels.
   Derived from Microsoft SEAL. Copyright (c) Microsoft Corporation. MIT license (see SEAL/LICENSE). */
#ifndef C_UINTARITH_H
#define C_UINTARITH_H

#include <stdint.h>

#ifdef __cplusplus
#define CONSTEXPR constexpr
#else
#define CONSTEXPR static const
#endif

CONSTEXPR int bytes_per_uint64 = 8;

CONSTEXPR int bits_per_byte = 8;

CONSTEXPR int bits_per_uint64 = bytes_per_uint64 * bits_per_byte;

/** Return the sum of two operands (with carry).
 *  The sum is stored in result.
 *  Return value is the carry.
 */
static inline unsigned char add_uint64_generic(
    uint64_t operand1, uint64_t operand2, unsigned char carry, uint64_t *result)
{
    operand1 += operand2;
    *result = operand1 + carry;
    return (operand1 < operand2) || (~operand1 < carry);
}

/** Add two 64-bit unsigned integers with carry. */
static inline unsigned char add_uint64_with_carry(
    uint64_t operand1, uint64_t operand2, unsigned char carry, uint64_t *result)
{
    operand1 += operand2;
    *result = operand1 + carry;
    return (operand1 < operand2) || (~operand1 < carry);
}

/** Add two 64-bit unsigned integers without carry. */
static inline unsigned char add_uint64(uint64_t operand1, uint64_t operand2, uint64_t *result)
{
    *result = operand1 + operand2;
    return (unsigned char)(*result < operand1);
}

/** Add two 128-bit unsigned integers (represented as arrays of two 64-bit integers). */
static inline unsigned char add_uint128(const uint64_t *operand1, const uint64_t *operand2, uint64_t *result)
{
    unsigned char carry = add_uint64(operand1[0], operand2[0], &result[0]);
    return add_uint64_with_carry(operand1[1], operand2[1], carry, &result[1]);
}

/** Add two arbitrary-precision unsigned integers. */
static inline unsigned char add_uint(
    const uint64_t *operand1, size_t operand1_uint64_count, const uint64_t *operand2, size_t operand2_uint64_count,
    unsigned char carry, size_t result_uint64_count, uint64_t *result)
{
    for (size_t i = 0; i < result_uint64_count; i++)
    {
        uint64_t temp_result;
        carry = add_uint64_with_carry(
            (i < operand1_uint64_count) ? operand1[i] : 0, (i < operand2_uint64_count) ? operand2[i] : 0, carry,
            &temp_result);
        result[i] = temp_result;
    }
    return carry;
}

/** Add two equal-length arbitrary-precision unsigned integers. */
static inline unsigned char add_uint_fixed(
    const uint64_t *operand1, const uint64_t *operand2, size_t uint64_count, uint64_t *result)
{
    // Unroll first iteration of the loop. We assume uint64_count > 0.
    unsigned char carry = add_uint64(operand1[0], operand2[0], &result[0]);

    // Process the rest
    for (size_t i = 1; i < uint64_count; i++)
    {
        uint64_t temp_result;
        carry = add_uint64_with_carry(operand1[i], operand2[i], carry, &temp_result);
        result[i] = temp_result;
    }
    return carry;
}

/** Add an arbitrary-precision unsigned integer and a single 64-bit unsigned integer. */
static inline unsigned char add_uint_single(
    const uint64_t *operand1, size_t uint64_count, uint64_t operand2, uint64_t *result)
{
    // Unroll first iteration of the loop. We assume uint64_count > 0.
    unsigned char carry = add_uint64(operand1[0], operand2, &result[0]);

    // Process the rest
    for (size_t i = 1; i < uint64_count; i++)
    {
        uint64_t temp_result;
        carry = add_uint64_with_carry(operand1[i], 0, carry, &temp_result);
        result[i] = temp_result;
    }
    return carry;
}

/** Subtract two 64-bit unsigned integers with borrow. Generic implementation. */
static inline unsigned char sub_uint64_generic(
    uint64_t operand1, uint64_t operand2, unsigned char borrow, uint64_t *result)
{
    uint64_t diff = operand1 - operand2;
    *result = diff - (borrow != 0);
    return (diff > operand1) || (diff < borrow);
}

/** Subtract two 64-bit unsigned integers with borrow. */
static inline unsigned char sub_uint64_with_borrow(
    uint64_t operand1, uint64_t operand2, unsigned char borrow, uint64_t *result)
{
    return sub_uint64_generic(operand1, operand2, borrow, result);
}

/** Subtract two 64-bit unsigned integers without borrow. */
static inline unsigned char sub_uint64(uint64_t operand1, uint64_t operand2, uint64_t *result)
{
    *result = operand1 - operand2;
    return (unsigned char)(operand2 > operand1);
}

/** Subtract two arbitrary-precision unsigned integers. */
static inline unsigned char sub_uint(
    const uint64_t *operand1, size_t operand1_uint64_count, const uint64_t *operand2, size_t operand2_uint64_count,
    unsigned char borrow, size_t result_uint64_count, uint64_t *result)
{
    for (size_t i = 0; i < result_uint64_count; i++)
    {
        uint64_t temp_result;
        borrow = sub_uint64_with_borrow(
            (i < operand1_uint64_count) ? operand1[i] : 0, (i < operand2_uint64_count) ? operand2[i] : 0, borrow,
            &temp_result);
        result[i] = temp_result;
    }
    return borrow;
}

/** Subtract two equal-length arbitrary-precision unsigned integers. */
static inline unsigned char sub_uint_fixed(
    const uint64_t *operand1, const uint64_t *operand2, size_t uint64_count, uint64_t *result)
{
    // Unroll the first iteration of the loop. We assume uint64_count > 0.
    unsigned char borrow = sub_uint64(operand1[0], operand2[0], &result[0]);

    // Process the rest
    for (size_t i = 1; i < uint64_count; i++)
    {
        uint64_t temp_result;
        borrow = sub_uint64_with_borrow(operand1[i], operand2[i], borrow, &temp_result);
        result[i] = temp_result;
    }
    return borrow;
}

/** Subtract an arbitrary-precision unsigned integer and a single 64-bit unsigned integer. */
static inline unsigned char sub_uint_single(
    const uint64_t *operand1, size_t uint64_count, uint64_t operand2, uint64_t *result)
{
    // Unroll the first iteration of the loop. We assume uint64_count > 0.
    unsigned char borrow = sub_uint64(operand1[0], operand2, &result[0]);

    // Process the rest
    for (size_t i = 1; i < uint64_count; i++)
    {
        uint64_t temp_result;
        borrow = sub_uint64_with_borrow(operand1[i], 0, borrow, &temp_result);
        result[i] = temp_result;
    }
    return borrow;
}

unsigned char increment_uint(const uint64_t *operand, size_t uint64_count, uint64_t *result)
{
    return add_uint_single(operand, uint64_count, 1, result);
}

unsigned char decrement_uint(const uint64_t *operand, size_t uint64_count, uint64_t *result)
{
    return sub_uint_single(operand, uint64_count, 1, result);
}

void negate_uint(const uint64_t *operand, size_t uint64_count, uint64_t *result)
{
    // Negation is equivalent to inverting bits and adding 1.
    unsigned char carry = add_uint64(~*operand++, (uint64_t)(1), result++);
    for (; --uint64_count; operand++, result++)
    {
        uint64_t temp_result;
        carry = add_uint64_with_carry(~*operand, (uint64_t)(0), carry, &temp_result);
        *result = temp_result;
    }
}

void left_shift_uint(const uint64_t *operand, int shift_amount, size_t uint64_count, uint64_t *result)
{
    const size_t bits_per_uint64_sz = (size_t)(bits_per_uint64);
    // How many words to shift
    size_t uint64_shift_amount = (size_t)(shift_amount) / bits_per_uint64_sz;

    // Shift words
    for (size_t i = 0; i < uint64_count - uint64_shift_amount; i++)
    {
        result[uint64_count - i - 1] = operand[uint64_count - i - 1 - uint64_shift_amount];
    }
    for (size_t i = uint64_count - uint64_shift_amount; i < uint64_count; i++)
    {
        result[uint64_count - i - 1] = 0;
    }

    // How many bits to shift in addition
    size_t bit_shift_amount = (size_t)(shift_amount) - (uint64_shift_amount * bits_per_uint64_sz);

    if (bit_shift_amount)
    {
        size_t neg_bit_shift_amount = bits_per_uint64_sz - bit_shift_amount;

        for (size_t i = uint64_count - 1; i > 0; i--)
        {
            result[i] = (result[i] << bit_shift_amount) | (result[i - 1] >> neg_bit_shift_amount);
        }
        result[0] = result[0] << bit_shift_amount;
    }
}

void right_shift_uint(const uint64_t *operand, int shift_amount, size_t uint64_count, uint64_t *result)
{
    const size_t bits_per_uint64_sz = (size_t)(bits_per_uint64);
    // How many words to shift
    size_t uint64_shift_amount = (size_t)(shift_amount) / bits_per_uint64_sz;

    // Shift words
    for (size_t i = 0; i < uint64_count - uint64_shift_amount; i++)
    {
        result[i] = operand[i + uint64_shift_amount];
    }
    for (size_t i = uint64_count - uint64_shift_amount; i < uint64_count; i++)
    {
        result[i] = 0;
    }

    // How many bits to shift in addition
    size_t bit_shift_amount = (size_t)(shift_amount) - (uint64_shift_amount * bits_per_uint64_sz);

    if (bit_shift_amount)
    {
        size_t neg_bit_shift_amount = bits_per_uint64_sz - bit_shift_amount;

        for (size_t i = 0; i < uint64_count - 1; i++)
        {
            result[i] = (result[i] >> bit_shift_amount) | (result[i + 1] << neg_bit_shift_amount);
        }
        result[uint64_count - 1] = result[uint64_count - 1] >> bit_shift_amount;
    }
}

void left_shift_uint128(const uint64_t *operand, int shift_amount, uint64_t *result)
{
    const size_t bits_per_uint64_sz = (size_t)(bits_per_uint64);
    const size_t shift_amount_sz = (size_t)(shift_amount);

    // Early return
    if (shift_amount_sz & bits_per_uint64_sz)
    {
        result[1] = operand[0];
        result[0] = 0;
    }
    else
    {
        result[1] = operand[1];
        result[0] = operand[0];
    }

    // How many bits to shift in addition to word shift
    size_t bit_shift_amount = shift_amount_sz & (bits_per_uint64_sz - 1);

    // Do we have a word shift
    if (bit_shift_amount)
    {
        size_t neg_bit_shift_amount = bits_per_uint64_sz - bit_shift_amount;

        // Warning: if bit_shift_amount == 0 this is incorrect
        result[1] = (result[1] << bit_shift_amount) | (result[0] >> neg_bit_shift_amount);
        result[0] = result[0] << bit_shift_amount;
    }
}

void right_shift_uint128(const uint64_t *operand, int shift_amount, uint64_t *result)
{
    const size_t bits_per_uint64_sz = (size_t)(bits_per_uint64);

    const size_t shift_amount_sz = (size_t)(shift_amount);

    if (shift_amount_sz & bits_per_uint64_sz)
    {
        result[0] = operand[1];
        result[1] = 0;
    }
    else
    {
        result[1] = operand[1];
        result[0] = operand[0];
    }

    // How many bits to shift in addition to word shift
    size_t bit_shift_amount = shift_amount_sz & (bits_per_uint64_sz - 1);

    if (bit_shift_amount)
    {
        size_t neg_bit_shift_amount = bits_per_uint64_sz - bit_shift_amount;

        // Warning: if bit_shift_amount == 0 this is incorrect
        result[0] = (result[0] >> bit_shift_amount) | (result[1] << neg_bit_shift_amount);
        result[1] = result[1] >> bit_shift_amount;
    }
}

void left_shift_uint192(const uint64_t *operand, int shift_amount, uint64_t *result)
{
    const size_t bits_per_uint64_sz = (size_t)(bits_per_uint64);

    const size_t shift_amount_sz = (size_t)(shift_amount);

    if (shift_amount_sz & (bits_per_uint64_sz << 1))
    {
        result[2] = operand[0];
        result[1] = 0;
        result[0] = 0;
    }
    else if (shift_amount_sz & bits_per_uint64_sz)
    {
        result[2] = operand[1];
        result[1] = operand[0];
        result[0] = 0;
    }
    else
    {
        result[2] = operand[2];
        result[1] = operand[1];
        result[0] = operand[0];
    }

    // How many bits to shift in addition to word shift
    size_t bit_shift_amount = shift_amount_sz & (bits_per_uint64_sz - 1);

    if (bit_shift_amount)
    {
        size_t neg_bit_shift_amount = bits_per_uint64_sz - bit_shift_amount;

        // Warning: if bit_shift_amount == 0 this is incorrect
        result[2] = (result[2] << bit_shift_amount) | (result[1] >> neg_bit_shift_amount);
        result[1] = (result[1] << bit_shift_amount) | (result[0] >> neg_bit_shift_amount);
        result[0] = result[0] << bit_shift_amount;
    }
}

void left_shift_uint192_inplace(uint64_t *operand, size_t shift_amount)
{
    // How many bits to shift in addition to word shift
    size_t bit_shift_amount = shift_amount & (bits_per_uint64 - 1);

    if (bit_shift_amount)
    {
        size_t neg_bit_shift_amount = bits_per_uint64 - bit_shift_amount;

        // Warning: if bit_shift_amount == 0 this is incorrect
        operand[2] = (operand[2] << bit_shift_amount) | (operand[1] >> neg_bit_shift_amount);
        operand[1] = (operand[1] << bit_shift_amount) | (operand[0] >> neg_bit_shift_amount);
        operand[0] = operand[0] << bit_shift_amount;
    }
}

void right_shift_uint192(const uint64_t *operand, int shift_amount, uint64_t *result)
{
    const size_t bits_per_uint64_sz = (size_t)(bits_per_uint64);

    const size_t shift_amount_sz = (size_t)(shift_amount);

    if (shift_amount_sz & (bits_per_uint64_sz << 1))
    {
        result[0] = operand[2];
        result[1] = 0;
        result[2] = 0;
    }
    else if (shift_amount_sz & bits_per_uint64_sz)
    {
        result[0] = operand[1];
        result[1] = operand[2];
        result[2] = 0;
    }
    else
    {
        result[2] = operand[2];
        result[1] = operand[1];
        result[0] = operand[0];
    }

    // How many bits to shift in addition to word shift
    size_t bit_shift_amount = shift_amount_sz & (bits_per_uint64_sz - 1);

    if (bit_shift_amount)
    {
        size_t neg_bit_shift_amount = bits_per_uint64_sz - bit_shift_amount;

        // Warning: if bit_shift_amount == 0 this is incorrect
        result[0] = (result[0] >> bit_shift_amount) | (result[1] << neg_bit_shift_amount);
        result[1] = (result[1] >> bit_shift_amount) | (result[2] << neg_bit_shift_amount);
        result[2] = result[2] >> bit_shift_amount;
    }
}

void half_round_up_uint(const uint64_t *operand, size_t uint64_count, uint64_t *result)
{
    if (!uint64_count)
    {
        return;
    }
    // Set result to (operand + 1) / 2. To prevent overflowing operand, right shift
    // and then increment result if low-bit of operand was set.
    bool low_bit_set = operand[0] & 1;

    for (size_t i = 0; i < uint64_count - 1; i++)
    {
        result[i] = (operand[i] >> 1) | (operand[i + 1] << (bits_per_uint64 - 1));
    }
    result[uint64_count - 1] = operand[uint64_count - 1] >> 1;

    if (low_bit_set)
    {
        increment_uint(result, uint64_count, result);
    }
}

void not_uint(const uint64_t *operand, size_t uint64_count, uint64_t *result)
{
    for (; uint64_count--; result++, operand++)
    {
        *result = ~*operand;
    }
}

void and_uint(const uint64_t *operand1, const uint64_t *operand2, size_t uint64_count, uint64_t *result)
{
    for (; uint64_count--; result++, operand1++, operand2++)
    {
        *result = *operand1 & *operand2;
    }
}

void or_uint(const uint64_t *operand1, const uint64_t *operand2, size_t uint64_count, uint64_t *result)
{
    for (; uint64_count--; result++, operand1++, operand2++)
    {
        *result = *operand1 | *operand2;
    }
}

void xor_uint(const uint64_t *operand1, const uint64_t *operand2, size_t uint64_count, uint64_t *result)
{
    for (; uint64_count--; result++, operand1++, operand2++)
    {
        *result = *operand1 ^ *operand2;
    }
}

void multiply_uint64_generic(uint64_t operand1, uint64_t operand2, unsigned long long *result128)
{
    uint64_t operand1_coeff_right = operand1 & 0x00000000FFFFFFFF;
    uint64_t operand2_coeff_right = operand2 & 0x00000000FFFFFFFF;
    operand1 >>= 32;
    operand2 >>= 32;

    uint64_t middle1 = operand1 * operand2_coeff_right;
    uint64_t middle;
    uint64_t left =
        operand1 * operand2 + ((uint64_t)(add_uint64(middle1, operand2 * operand1_coeff_right, &middle)) << 32);
    uint64_t right = operand1_coeff_right * operand2_coeff_right;
    uint64_t temp_sum = (right >> 32) + (middle & 0x00000000FFFFFFFF);

    result128[1] = (unsigned long long)(left + (middle >> 32) + (temp_sum >> 32));
    result128[0] = (unsigned long long)((temp_sum << 32) | (right & 0x00000000FFFFFFFF));
}

void multiply_uint64(uint64_t operand1, uint64_t operand2, uint64_t *result128)
{
    uint64_t operand1_coeff_right = operand1 & 0x00000000FFFFFFFF;
    uint64_t operand2_coeff_right = operand2 & 0x00000000FFFFFFFF;
    operand1 >>= 32;
    operand2 >>= 32;

    uint64_t middle1 = operand1 * operand2_coeff_right;
    uint64_t middle;
    uint64_t left =
        operand1 * operand2 + ((uint64_t)(add_uint64(middle1, operand2 * operand1_coeff_right, &middle)) << 32);
    uint64_t right = operand1_coeff_right * operand2_coeff_right;
    uint64_t temp_sum = (right >> 32) + (middle & 0x00000000FFFFFFFF);

    result128[1] = (uint64_t)(left + (middle >> 32) + (temp_sum >> 32));
    result128[0] = (uint64_t)((temp_sum << 32) | (right & 0x00000000FFFFFFFF));
}

void multiply_uint64_hw64_generic(uint64_t operand1, uint64_t operand2, uint64_t *hw64)
{
    uint64_t operand1_coeff_right = operand1 & 0x00000000FFFFFFFF;
    uint64_t operand2_coeff_right = operand2 & 0x00000000FFFFFFFF;
    operand1 >>= 32;
    operand2 >>= 32;

    uint64_t middle1 = operand1 * operand2_coeff_right;
    uint64_t middle;
    uint64_t left =
        operand1 * operand2 + ((uint64_t)(add_uint64(middle1, operand2 * operand1_coeff_right, &middle)) << 32);
    uint64_t right = operand1_coeff_right * operand2_coeff_right;
    uint64_t temp_sum = (right >> 32) + (middle & 0x00000000FFFFFFFF);

    *hw64 = (uint64_t)(left + (middle >> 32) + (temp_sum >> 32));
}

void multiply_uint64_hw64(uint64_t operand1, uint64_t operand2, uint64_t *hw64)
{
    multiply_uint64_hw64_generic(operand1, operand2, hw64);
}

#endif
