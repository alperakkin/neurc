#include <stdlib.h>
#include <time.h>
#include "utils.h"

void seed(uint32_t value)
{
    unsigned int seed_val = (unsigned int)time(NULL);
    if (value) seed_val = (unsigned int) value;
    srand(seed_val); 
       
    for (int i = 0; i < 10; i++) {
        rand();
    } // skipping initialization correlation

}

#ifdef _OPENMP
#include <omp.h>
#endif

void set_num_threads(int n)
{
#ifdef _OPENMP
    if (n > 0)
        omp_set_num_threads(n);
#else
    (void)n;
#endif
}

uint32_t get_num_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}