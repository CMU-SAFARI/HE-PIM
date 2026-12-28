/* The LoLA-x^2 network for one MNIST-size image, shared by run_lola.cpp and baselines/cpu/cpu_lola.cpp:
     conv 5x5, 5 maps, stride 2, padding 1    28x28 -> 5 maps of 13x13
     x^2, dense 845 -> 100, x^2, dense 100 -> 10
   Every linear layer is a list of rotation steps and the diagonals of its matrix.
     conv     The padded image fills a 32x32 grid of slots. A 5x5 kernel has 25 nonzero diagonals, at
              the steps 32 r + c. Output (i, j) of a map is at slot 64 i + 2 j.
     dense    The hybrid diagonal method. A matrix with R rows, padded to a power of two B, takes B
              diagonals (128 and 16) with baby and giant steps. Three rotations then add the 8 blocks
              of B slots.
   The weights are synthetic. evaluate() computes the network directly on the cleartext image. */
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace lola
{
    constexpr int IMAGE = 28, GRID = 32, PAD = 1, KERNEL = 5, STRIDE = 2, MAPS = 5, SIDE = 13, HIDDEN = 100, CLASSES = 10;

    /* a synthetic value in [-1, 1) */
    inline double value(std::uint64_t layer, std::uint64_t a, std::uint64_t b)
    {
        std::uint64_t z = (layer << 48) + (a << 24) + b + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return (double)((z ^ (z >> 31)) >> 11) / 4503599627370496.0 - 1.0;
    }
    inline double pixel(int r, int c)
    {
        return 0.5 + 0.5 * value(0, r, c);
    }
    inline double conv_weight(int map, int r, int c)
    {
        return 0.2 * value(1, map, r * KERNEL + c);
    }
    inline double dense1_weight(int out, int map, int i, int j)
    {
        return 0.4 * value(2, out, (map * SIDE + i) * SIDE + j);
    }
    inline double dense2_weight(int out, int in)
    {
        return 0.2 * value(3, out, in);
    }

    struct Layer
    {
        std::vector<int> baby, giant; /* rotation steps. Diagonal g + b belongs to giant step g and baby step b. */
        std::vector<int> sum;         /* rotate-and-add steps after the rescale */
        std::function<bool(int)> nonzero;            /* is this diagonal nonzero? */
        std::function<double(int, int, int)> matrix; /* map, diagonal, slot -> matrix entry */
    };

    /* map m of the image, or slot -> position (i, j) in a map. False if the slot holds no value. */
    inline bool map_position(int slot, int &i, int &j)
    {
        const int r = slot / GRID, c = slot % GRID;
        i = r / STRIDE;
        j = c / STRIDE;
        return slot >= 0 && r % STRIDE == 0 && c % STRIDE == 0 && i < SIDE && j < SIDE;
    }

    inline Layer conv()
    {
        Layer l;
        for (int r = 0; r < KERNEL; r++)
            for (int c = 0; c < KERNEL; c++)
                l.baby.push_back(GRID * r + c);
        l.giant = { 0 };
        l.nonzero = [](int) { return true; };
        l.matrix = [](int map, int d, int slot) {
            int i, j;
            return map_position(slot, i, j) ? conv_weight(map, d / GRID, d % GRID) : 0.0;
        };
        return l;
    }

    /* B diagonals, from -(t2 - 1) t1 to B - 1 - (t2 - 1) t1. The rows that wrap around are padding. */
    inline Layer dense(int B, int t1, std::function<double(int, int, int)> entry)
    {
        const int t2 = (B + t1 - 1) / t1, first = -(t2 - 1) * t1;
        Layer l;
        for (int i = 0; i < t1; i++)
            l.baby.push_back(i);
        for (int j = 0; j < t2; j++)
            l.giant.push_back(first + j * t1);
        l.sum = { B, 2 * B, 4 * B };
        l.nonzero = [=](int d) { return d < first + B; };
        l.matrix = [=](int map, int d, int slot) { return entry(map, slot % B, slot + d); };
        return l;
    }
    inline Layer dense1()
    {
        return dense(128, 12, [](int map, int row, int slot) {
            int i, j;
            return row < HIDDEN && map_position(slot, i, j) ? dense1_weight(row, map, i, j) : 0.0;
        });
    }
    inline Layer dense2()
    {
        return dense(16, 4, [](int, int row, int slot) {
            return row < CLASSES && slot >= 0 && slot < HIDDEN ? dense2_weight(row, slot) : 0.0;
        });
    }

    /* slots of the plaintext for giant step g and baby step b: diagonal g + b, rotated by -g */
    inline std::vector<double> diagonal(const Layer &l, int map, int g, int b, std::size_t slots)
    {
        std::vector<double> v(slots, 0.0);
        for (int s = 0; s < GRID * GRID; s++)
            v[(std::size_t)(s + g + (long)slots) % slots] = l.matrix(map, g + b, s);
        return v;
    }

    /* the padded image in the slots of the input ciphertext */
    inline std::vector<double> input(std::size_t slots)
    {
        std::vector<double> x(slots, 0.0);
        for (int r = 0; r < IMAGE; r++)
            for (int c = 0; c < IMAGE; c++)
                x[(r + PAD) * GRID + c + PAD] = pixel(r, c);
        return x;
    }

    /* the ten outputs, computed directly on the cleartext image */
    inline std::vector<double> evaluate()
    {
        std::vector<double> hidden(HIDDEN, 0.0), out(CLASSES, 0.0);
        for (int m = 0; m < MAPS; m++)
            for (int i = 0; i < SIDE; i++)
                for (int j = 0; j < SIDE; j++)
                {
                    double y = 0;
                    for (int r = 0; r < KERNEL; r++)
                        for (int c = 0; c < KERNEL; c++)
                        {
                            const int a = i * STRIDE + r - PAD, b = j * STRIDE + c - PAD;
                            if (a >= 0 && a < IMAGE && b >= 0 && b < IMAGE)
                                y += conv_weight(m, r, c) * pixel(a, b);
                        }
                    for (int o = 0; o < HIDDEN; o++)
                        hidden[o] += dense1_weight(o, m, i, j) * y * y;
                }
        for (int k = 0; k < CLASSES; k++)
            for (int o = 0; o < HIDDEN; o++)
                out[k] += dense2_weight(k, o) * hidden[o] * hidden[o];
        return out;
    }

    /* all steps of the linear layers, or of the rotate-and-add rotations */
    inline std::vector<int> steps(bool sums)
    {
        std::vector<int> s;
        for (const Layer &l : { conv(), dense1(), dense2() })
        {
            if (sums)
                s.insert(s.end(), l.sum.begin(), l.sum.end());
            else
                for (const std::vector<int> *v : { &l.baby, &l.giant })
                    for (int x : *v)
                        if (x)
                            s.push_back(x);
        }
        return s;
    }
} // namespace lola
