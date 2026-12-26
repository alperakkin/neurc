#ifndef NEURC_LOSS_H
#define NEURC_LOSS_H

#include "layer.h"

m_float mean_square_error(Matrix *output, Matrix *target);
void print_loss(m_float loss);
void gradient_loss(Matrix *output, Matrix *target, Matrix *gradient);
m_float softmax_cross_entropy(const Matrix *logit,  Matrix *gradient, const uint32_t *labels);
typedef enum {
    MSE,
    SOFTMAX_CROSS_ENTROPY

} Losses;

#endif