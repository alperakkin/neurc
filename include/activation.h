#ifndef NEURC_ACTIVATION_H
#define NEURC_ACTIVATION_H
#include "matrix.h"

m_float sigmoid_func(m_float val);
m_float relu_func(m_float val);
m_float tanh_func(m_float val);
void softmax_func(Matrix *m);
void softmax_rows_backward(const Matrix *P, const Matrix *dP, Matrix *dS);
m_float derive_sigmoid_func(m_float val);
m_float derive_tanh_func(m_float val);
m_float derive_relu_func(m_float val);
m_float linear_func(m_float val);
m_float derive_linear(m_float val);
m_float gelu_func(m_float val);
m_float derive_gelu_func(m_float val);

typedef enum {
    SIGMOID,
    RELU,
    TANH,
    SOFTMAX,
    LINEAR,
    GELU

} Activations;
#endif