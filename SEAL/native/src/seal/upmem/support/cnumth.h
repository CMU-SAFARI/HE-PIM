/* C version of native/src/seal/util/numth.h, for the DPU kernels.
   Derived from Microsoft SEAL. Copyright (c) Microsoft Corporation. MIT license (see SEAL/LICENSE). */
#ifndef C_NUMTH_H
#define C_NUMTH_H

#include <stddef.h>
#include <stdint.h>

uint64_t gcd(uint64_t x, uint64_t y)
{
    if (x < y)
    {
        return gcd(y, x);
    }
    else if (y == 0)
    {
        return x;
    }
    else
    {
        uint64_t f = x % y;
        if (f == 0)
        {
            return y;
        }
        else
        {
            return gcd(y, f);
        }
    }
}

void xgcd(uint64_t x, uint64_t y, uint64_t *gcd, int64_t *x_out, int64_t *y_out)
{
    /* Extended GCD:
    Returns (gcd, x, y) where gcd is the greatest common divisor of a and b.
    The numbers x, y are such that gcd = ax + by.
    */
    int64_t prev_a = 1;
    int64_t a = 0;
    int64_t prev_b = 0;
    int64_t b = 1;

    while (y != 0)
    {
        int64_t q = (int64_t)(x / y);
        int64_t temp = (int64_t)(x % y);
        x = y;
        y = (uint64_t)(temp);

        temp = a;
        a = prev_a - (q * a);
        prev_a = temp;

        temp = b;
        b = prev_b - (q * b);
        prev_b = temp;
    }

    *gcd = x;
    *x_out = prev_a;
    *y_out = prev_b;
}

bool try_invert_uint_mod(uint64_t value, uint64_t modulus, uint64_t *result)
{
    if (value == 0)
    {
        return false;
    }

    uint64_t gcd;
    int64_t x, y;

    // Use the C version of xgcd
    xgcd(value, modulus, &gcd, &x, &y);

    if (gcd != 1)
    {
        return false;
    }
    else if (x < 0)
    {
        *result = (uint64_t)(x + modulus);
        return true;
    }
    else
    {
        *result = (uint64_t)x;
        return true;
    }
}

#endif
