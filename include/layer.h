#ifndef NEURC_LAYER_H
#define NEURC_LAYER_H

#define FORWARD_TRANING 0
#define FORWARD_PREDICT 1

#include "matrix.h"
#include "activation.h"
#include <stdbool.h>
#include <stdint.h>


typedef struct {
    uint32_t input_count;
    uint32_t output_count;
    uint32_t batch_size;
    Matrix *weights;
    Matrix *bias;
    Matrix *stored_input;
    Matrix *pre_activation;
    Matrix *post_activation;
    Matrix *delta;
    Matrix *dW;
    Matrix *dB;
    Matrix *dX;
    Matrix *vW;
    Matrix *vB;
    Matrix *mW;
    Matrix *mB;
    Activations activation_type;
    m_float (*activation_function)(m_float);
    m_float (*derivative_function)(m_float);
} DenseLayer;








void layer_resize_batch(DenseLayer *layer, uint32_t new_batch_size);
void assign_activation(DenseLayer *layer);
DenseLayer *create_dense_layer(uint32_t input_count, uint32_t output_count, Activations activation_type);
void destroy_dense_layer(DenseLayer *layer);


void forward(DenseLayer *layer, const Matrix *input, bool prediction);
void backward(DenseLayer *layer, Matrix *gradient, bool skip_input_grad);



#endif