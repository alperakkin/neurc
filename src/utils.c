#include <stdlib.h>
#include <time.h>
#include "utils.h"
#include <cblas.h>

void seed(uint32_t value)
{
    unsigned int seed_val = (unsigned int)time(NULL);
    if (value) seed_val = (unsigned int) value;
    srand(seed_val); 
    
    for (int i = 0; i < 10; i++) {
        rand();
    } // skipping initialization correlation
    
}

double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}


void set_num_threads(int n)
{
    if (n <= 0) return;
    openblas_set_num_threads(n);
}

uint32_t get_num_threads(void)
{
    return (uint32_t)openblas_get_num_threads();

}