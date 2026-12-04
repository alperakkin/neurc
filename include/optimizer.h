#ifndef NEURC_OPTIMIZER_H
#define NEURC_OPTIMIZER_H

#include "matrix.h"
#include "layer.h"

typedef enum { OPT_SGD, OPT_MOMENTUM, OPT_ADAM } OptimizerType;

typedef struct {
    OptimizerType type;
    m_float learning_rate;
    m_float beta;      
    m_float beta2;     
} Optimizer;

void optimizer_step(const Optimizer *opt, Layer *layer);

#endif