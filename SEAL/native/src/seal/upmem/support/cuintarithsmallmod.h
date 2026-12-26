#ifndef C_UINTARITH_SMALLMOD_H
#define C_UINTARITH_SMALLMOD_H

#include "cuintarith.h"
#include <stdint.h>
#include "cnumth.h"

/**
Returns (operand++) mod modulus.
Correctness: operand must be at most (2 * modulus -2) for correctness.
*/
uint64_t increment_uint_mod(uint64_t operand, const uint64_t modulus)
{
    operand++;
    return operand - (modulus & (uint64_t)(-(int64_t)(operand >= modulus)));
}

/**
Returns (operand--) mod modulus.
@param[in] operand Must be at most (modulus - 1).
*/
uint64_t decrement_uint_mod(uint64_t operand, const uint64_t modulus)
{
    int64_t carry;
    carry = (int64_t)(operand == 0);
    return operand - 1 + (modulus & (uint64_t)(-carry));
}

/**
Returns (-operand) mod modulus.
Correctness: operand must be at most modulus for correctness.
*/
uint64_t negate_uint_mod(uint64_t operand, const uint64_t modulus)
{
    int64_t non_zero = (int64_t)(operand != 0);
    return (modulus - operand) & (uint64_t)(-non_zero);
}

uint64_t add_uint_mod(uint64_t operand1, uint64_t operand2, const uint64_t modulus)
{
    // Sum of operands modulo Modulus can never wrap around 2^64
    operand1 += operand2;
    return operand1 - (operand1 >= modulus) * modulus;
}

/**
Returns (operand1 - operand2) mod modulus.
Correctness: (operand1 - operand2) must be at most (modulus - 1) and at least (-modulus).
@param[in] operand1 Should be at most (modulus - 1).
@param[in] operand2 Should be at most (modulus - 1).
*/
uint64_t sub_uint_mod(uint64_t operand1, uint64_t operand2, const uint64_t modulus)
{
    uint64_t temp;
    int64_t borrow = (int64_t)(sub_uint64_with_borrow(operand1, operand2, 0, &temp));
    return (uint64_t)(temp) + (modulus & (uint64_t)(-borrow));
}

/**
Returns (operand * inv(2)) mod modulus.
Correctness: operand must be even and at most (2 * modulus - 2) or odd and at most (modulus - 2).
@param[in] operand Should be at most (modulus - 1).
*/
uint64_t div2_uint_mod(uint64_t operand, const uint64_t modulus)
{
    if (operand & 1)
    {
        uint64_t temp;
        unsigned char carry = add_uint64_with_carry(operand, modulus, 0, &temp);
        operand = temp >> 1;
        if (carry)
        {
            return operand | ((uint64_t)(1) << (bits_per_uint64 - 1));
        }
        return operand;
    }
    return operand >> 1;
}

/**
Returns input mod modulus. This is not standard Barrett reduction.
Correctness: modulus must be at most 63-bit.
@param[in] input Should be at most 128-bit.
*/

uint64_t barrett_128_core(const uint64_t *input, const uint64_t modulus, const uint64_t *const_ratio)
{
    // Reduces input using base 2^64 Barrett reduction
    // input allocation size must be 128 bits

    //            uint64_t tmp1, tmp2[2], tmp3, carry;
    uint64_t tmp1, tmp3, carry;
    uint64_t tmp2[2];

    // Multiply input and const_ratio
    // Round 1
    multiply_uint64_hw64(input[0], const_ratio[0], &carry);

    multiply_uint64(input[0], const_ratio[1], &tmp2[0]);

    tmp3 = tmp2[1] + add_uint64(tmp2[0], carry, &tmp1);

    // Round 2
    multiply_uint64(input[1], const_ratio[0], &tmp2[0]);

    carry = tmp2[1] + add_uint64(tmp1, tmp2[0], &tmp1);

    // This is all we care about
    tmp1 = input[1] * const_ratio[1] + tmp3 + carry;

    // Barrett subtraction
    tmp3 = input[0] - tmp1 * modulus;

    // One more subtraction is enough
    return tmp3 - ((tmp3 >= modulus) * modulus);
}

/**
Returns input mod modulus. This is not standard Barrett reduction.
Correctness: modulus must be at most 63-bit.
*/

uint64_t barrett_64_core(const uint64_t input, const uint64_t modulus, const uint64_t *const_ratio)
{
    // Reduces input using base 2^64 Barrett reduction
    // floor(2^64 / mod) == floor( floor(2^128 / mod) )
    uint64_t tmp[2];
    multiply_uint64_hw64(input, const_ratio[1], tmp + 1);

    // Barrett subtraction
    tmp[0] = input - tmp[1] * modulus;

    // One more subtraction is enough
    return tmp[0] - ((tmp[0] >= modulus) * modulus);
}

uint64_t montgomery_128_core(
    const uint64_t *ab, const uint64_t q, const uint64_t q_inv, const uint64_t r_mask, const int k)
{
    uint64_t y[2] = { 0, 0 };
    uint64_t u[2] = { 0, 0 };
    uint64_t shifted_u[2] = { 0, 0 };

    uint64_t m = (ab[0] * q_inv) & r_mask; // we only want the lower word of `ab[0] * q_inv`
    // as we are performing modulo with power of 2.

    multiply_uint64(m, q, &y[0]);

    unsigned char carry = add_uint128(&ab[0], &y[0], &u[0]);

    u[1] += carry;

    right_shift_uint(&u[0], k, 2, &shifted_u[0]);

    shifted_u[0] -= (shifted_u[0] >= q) * q;
    shifted_u[0] -= (shifted_u[0] >= q) * q;

    // while(shifted_u[0] >= q){ shifted_u[0] -= q; };

    return shifted_u[0];
}

uint64_t montgomery_128_transform(
    const uint64_t a, const uint64_t b, const uint64_t q, const uint64_t q_inv, const uint64_t r_mask, const int k)
{
    uint64_t ab[2] = { 0, 0 };
    multiply_uint64(a, b, &ab[0]);
    return montgomery_128_core(&ab[0], q, q_inv, r_mask, k);
}

uint64_t montgomery_reduce_128_with_transformation(
    const uint64_t input1, const uint64_t input2, const uint64_t modulus, const uint64_t r_square,
    const uint64_t mod_inv, const uint64_t r_mask, const uint64_t bit_count)
{
    uint64_t am, bm, cm, c;
    uint64_t ab[2] = { 0, 0 };

    am = montgomery_128_transform(input1, r_square, modulus, mod_inv, r_mask, bit_count);

    bm = montgomery_128_transform(input2, r_square, modulus, mod_inv, r_mask, bit_count);

    multiply_uint64(am, bm, &ab[0]);

    cm = montgomery_128_core(&ab[0], modulus, mod_inv, r_mask, bit_count);

    c = montgomery_128_transform(cm, (uint64_t)(1), modulus, mod_inv, r_mask, bit_count);

    return c;
}

uint64_t montgomery_reduce_128(
    const uint64_t input1, const uint64_t input2, const uint64_t modulus, const uint64_t mod_inv, const uint64_t r_mask,
    const uint64_t bit_count)
{
    uint64_t cm;
    uint64_t ab[2] = { 0, 0 };

    multiply_uint64(input1, input2, &ab[0]);

    cm = montgomery_128_core(&ab[0], modulus, mod_inv, r_mask, bit_count);

    return cm;
}

/**
Returns (operand1 * operand2) mod modulus.
Correctness: Follows the condition of barrett_reduce_128.
*/
uint64_t multiply_uint_mod(uint64_t operand1, uint64_t operand2, const uint64_t modulus, const uint64_t *const_ratio)
{
    uint64_t z[2];
    multiply_uint64(operand1, operand2, z);
    return barrett_128_core(z, modulus, const_ratio);
}

/**
Returns x * y mod modulus.
This is a highly-optimized variant of Barrett reduction.
Correctness: modulus should be at most 63-bit, and y must be less than modulus.
*/
uint64_t multiply_uint_mod_shoup(const uint64_t x, const uint64_t y, const uint64_t y_shoup, const uint64_t modulus)
{
    uint64_t tmp1;
    multiply_uint64_hw64(x, y_shoup, &tmp1);
    const uint64_t tmp2 = y * x - tmp1 * modulus;
    return tmp2 - ((tmp2 >= modulus) * modulus);
}

/**
Returns x * y mod modulus or x * y mod modulus + modulus.
This is a highly-optimized variant of Barrett reduction and reduce to [0, 2 * modulus - 1].
Correctness: modulus should be at most 63-bit, and y must be less than modulus.
*/
uint64_t multiply_uint_mod_lazy(const uint64_t x, const uint64_t y, const uint64_t y_shoup, const uint64_t modulus)
{
    uint64_t tmp1;
    multiply_uint64_hw64(x, y_shoup, &tmp1);
    return y * x - tmp1 * modulus;
}

/**
Returns value[0] = value mod modulus.
Correctness: Follows the condition of barrett_reduce_128.
*/
void modulo_uint_inplace(
    uint64_t *value, const size_t value_uint64_count, const uint64_t modulus, const uint64_t *const_ratio)
{
    if (value_uint64_count == 1)
    {
        if (*value < modulus)
        {
            return;
        }
        else
        {
            *value = barrett_64_core(*value, modulus, const_ratio);
        }
    }

    // Starting from the top, reduce always 128-bit blocks
    for (size_t i = value_uint64_count - 1; i--;)
    {
        value[i] = barrett_128_core(value + i, modulus, const_ratio);
        value[i + 1] = 0;
    }
}

/**
Returns value mod modulus.
Correctness: Follows the condition of barrett_reduce_128.
*/
uint64_t modulo_uint(
    const uint64_t *value, const size_t value_uint64_count, const uint64_t modulus, const uint64_t *const_ratio)
{
    if (value_uint64_count == 1)
    {
        // If value < modulus no operation is needed
        if (*value < modulus)
            return *value;
        else
            return barrett_64_core(*value, modulus, const_ratio);
    }

    // Temporary space for 128-bit reductions
    uint64_t temp[2] = { 0, value[value_uint64_count - 1] };
    for (size_t k = value_uint64_count - 1; k--;)
    {
        temp[0] = value[k];
        temp[1] = barrett_128_core(temp, modulus, const_ratio);
    }

    // Save the result modulo i-th prime
    return temp[1];
}

/**
Returns (operand1 * operand2) + operand3 mod modulus.
Correctness: Follows the condition of barrett_reduce_128.
*/
uint64_t multiply_add_uint_mod(
    uint64_t operand1, uint64_t operand2, uint64_t operand3, const uint64_t modulus, const uint64_t *const_ratio)
{
    // Lazy reduction
    uint64_t temp[2];
    multiply_uint64(operand1, operand2, temp);
    temp[1] += add_uint64(temp[0], operand3, temp);
    return barrett_128_core(temp, modulus, const_ratio);
}

/**
Returns (operand1 * operand2) + operand3 mod modulus.
Correctness: Follows the condition of multiply_uint_mod.
*/
uint64_t multiply_add_uint_mod_shoup(
    uint64_t operand1, uint64_t operand2, uint64_t operand2_shoup, uint64_t operand3, const uint64_t modulus,
    const uint64_t *const_ratio)
{
    return add_uint_mod(
        multiply_uint_mod_shoup(operand1, operand2, operand2_shoup, modulus),
        barrett_64_core(operand3, modulus, const_ratio), modulus);
}

/**
Returns x * y mod modulus.
This is a highly-optimized variant of Barrett reduction.
Correctness: modulus should be at most 63-bit, and y must be less than modulus.
*/
uint64_t multiply_uint_mod_optimized(uint64_t x, uint64_t y_quotient, uint64_t y_operand, const uint64_t modulus)
{
    unsigned long tmp1, tmp2;
    multiply_uint64_hw64(x, y_quotient, &tmp1);
    tmp2 = y_operand * x - tmp1 * modulus;
    return (tmp2 >= modulus ? tmp2 - modulus : tmp2);
}

/**
Returns x * y mod modulus or x * y mod modulus + modulus.
This is a highly-optimized variant of Barrett reduction and reduce to [0, 2 * modulus - 1].
Correctness: modulus should be at most 63-bit, and y must be less than modulus.
*/
uint64_t multiply_uint_mod_lazy_optimized(uint64_t x, uint64_t y_quotient, uint64_t y_operand, const uint64_t modulus)
{
    unsigned long tmp1;
    multiply_uint64_hw64(x, y_quotient, &tmp1);
    return y_operand * x - tmp1 * modulus;
}

/**
Returns (operand1 * operand2) + operand3 mod modulus.
Correctness: Follows the condition of multiply_uint_mod.
*/
uint64_t multiply_add_uint_mod_optimized(
    uint64_t operand1, uint64_t operand2_quotient, uint64_t operand2_operand, uint64_t operand3, const uint64_t modulus,
    const uint64_t *const_ratio)
{
    return add_uint_mod(
        multiply_uint_mod_optimized(operand1, operand2_quotient, operand2_operand, modulus),
        barrett_64_core(operand3, modulus, const_ratio), modulus);
}

#endif // AXL_UINTARITH_H
