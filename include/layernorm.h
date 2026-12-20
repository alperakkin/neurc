#ifndef NEURC_LAYERNORM_H
#define NEURC_LAYERNORM_H

#include <string.h>
#include "matrix.h"
#include "optimizer.h"

typedef struct {
    u_int32_t dim;
    m_float epsilon;
    Matrix *gamma;
    Matrix *beta;

    Matrix *dGamma;
    Matrix *dBeta;
    Matrix *mGamma;
    Matrix *vGamma;
    Matrix *mBeta;
    Matrix *vBeta;

    Matrix *norm_out;
    Matrix *inv_std;

    Matrix *output;
    Matrix *dX;



} LayerNorm;


LayerNorm *create_layernorm(uint32_t dim, m_float epsilon);
void destroy_layernorm(LayerNorm *layer_norm);
void layernorm_forward(LayerNorm *layer_norm, const Matrix *input);
void layernorm_backward(LayerNorm *layer_norm, Matrix *dOut);
void layernorm_step(LayerNorm *layer_norm, const Optimizer *opt, uint32_t batch_size);

#endif