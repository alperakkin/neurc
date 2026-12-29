#ifndef NEURC_DEVICE_H
#define NEURC_DEVICE_H
#include "errors.h"

typedef enum {
    CPU,
    GPU
} DeviceType;

extern int cuda_init(void);
extern void cuda_reset(void);

void gpu_init_device();
void gpu_free_device()
;
#endif