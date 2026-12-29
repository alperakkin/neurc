#include <stdio.h>
#include "cuda_runtime.h"
#include "errors.h"

extern "C" {

int cuda_init(void)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA INIT (device count): %s\n", cudaGetErrorString(err));
        return NEURC_CUDA_ERROR;
    }

    if (count <= 0) {
        fprintf(stderr, "CUDA INIT: no CUDA-capable device found\n");
        return NEURC_CUDA_ERROR;
    }

    err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA INIT (set device): %s\n", cudaGetErrorString(err));
        return NEURC_CUDA_ERROR;
    }

    return 0;
}

    int cuda_reset(void)
    {
        cudaError_t err = cudaDeviceReset();
        return (err == cudaSuccess) ? 0 : -1;
    }

}