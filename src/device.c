#include "device.h"



void gpu_init_device()
{
#ifndef NEURC_CUDA_IMPLEMENTATION
    panic("GPU could not be initialized", NEURC_CUDA_ERROR);
#endif

    if (cuda_init() != 0) {
        panic("GPU could not be initialized", NEURC_CUDA_ERROR);
    }
}


void gpu_free_device()
{
#ifndef NEURC_CUDA_IMPLEMENTATION
    panic("GPU device could not be found", NEURC_CUDA_ERROR);
#endif

    if (cuda_reset() != 0) {
        panic("Failed to reset CUDA device", NEURC_CUDA_ERROR);
    }
}