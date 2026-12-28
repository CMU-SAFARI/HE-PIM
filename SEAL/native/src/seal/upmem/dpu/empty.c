/*
 * Empty kernel: measures the fixed cost of one launch (boot of NR_TASKLETS
 * tasklets on every DPU of the set and the host-side wait for completion),
 * which Section VII subtracts from the measured kernel time.
 */
#include <defs.h>

int main(void)
{
    return 0;
}
