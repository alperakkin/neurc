#include "layer.h"
#include "errors.h"
#include "matrix.h"
#include "activation.h"
#include "loss.h"
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>

DenseLayer *create_dense_layer(uint32_t input_count, uint32_t output_count, Activations activation)
{
   


    DenseLayer *layer = calloc(1, sizeof(DenseLayer));
    layer->input_count = input_count;
    layer->output_count = output_count;
    layer->batch_size = 0;
    layer->weights = mat_create(input_count, output_count, NULL);
    layer->bias = mat_create(1, output_count, NULL);

    layer->dW = mat_create(input_count, output_count, NULL);
    layer->dB = mat_create(1, output_count, NULL);

    layer->vW = mat_create(input_count, output_count, NULL);
    layer->vB = mat_create(1, output_count, NULL);
    layer->mW = mat_create(input_count, output_count, NULL);
    layer->mB = mat_create(1, output_count, NULL);


    layer->activation = activation;
   
    m_float a = sqrtf(6.0f / input_count);
    if(activation == LINEAR) a *= 0.1f;

    random_fill(layer->weights, -a, a);
    assign_activation(layer);

    return layer;
}





void layer_resize_batch(DenseLayer *layer, uint32_t new_batch_size)
{
    if (layer == NULL || new_batch_size == 0) panic("Resize Batch", NEURC_INCORRECT_ARGS);
    if (layer->batch_size == new_batch_size) return;

    
    mat_destroy(layer->stored_input);
    mat_destroy(layer->pre_activation);
    mat_destroy(layer->post_activation);
    mat_destroy(layer->delta);
    mat_destroy(layer->dX);

    
    layer->batch_size = new_batch_size;
    layer->stored_input = mat_create(new_batch_size, layer->input_count, NULL);
    layer->pre_activation = mat_create(new_batch_size, layer->output_count, NULL);
    layer->post_activation = mat_create(new_batch_size, layer->output_count, NULL);
    layer->delta = mat_create(new_batch_size, layer->output_count, NULL);
    layer->dX = mat_create(new_batch_size, layer->input_count, NULL);

}

void assign_activation(DenseLayer *layer)
{
    switch (layer->activation)
    {

        case RELU:
            layer->activation_function = relu_func;
            layer->derivative_function = derive_relu_func;
            break;
        case TANH:
            layer->activation_function = tanh_func;
            layer->derivative_function = derive_tanh_func;
            break;
        case SIGMOID:
            layer->activation_function = sigmoid_func;
            layer->derivative_function = derive_sigmoid_func;
            break;
        case LINEAR:
            layer->activation_function = linear_func;
            layer->derivative_function = derive_linear;
            break;
        case GELU:
            layer->activation_function = gelu_func;
            layer->derivative_function = derive_gelu_func;
            break;
        default:
            break;
    }

}



void destroy_dense_layer(DenseLayer *layer)
{
    if(layer == NULL) return;
    if(layer->weights) mat_destroy(layer->weights);
    if(layer->bias) mat_destroy(layer->bias);
    if(layer->stored_input) mat_destroy(layer->stored_input);
    if(layer->pre_activation) mat_destroy(layer->pre_activation);
    if(layer->post_activation) mat_destroy(layer->post_activation);
    if(layer->delta) mat_destroy(layer->delta);
    if(layer->dW) mat_destroy(layer->dW);
    if(layer->dB) mat_destroy(layer->dB);
    if(layer->dX) mat_destroy(layer->dX);
    if(layer->vW) mat_destroy(layer->vW);
    if(layer->vB) mat_destroy(layer->vB);
    if(layer->mW) mat_destroy(layer->mW);
    if(layer->mB) mat_destroy(layer->mB);

    free(layer);
}



void compute_weights_gradient(const DenseLayer *layer)
{

    const uint32_t n_in  = layer->input_count;
    const uint32_t n_out = layer->output_count;
    const uint32_t batch = layer->batch_size;

    const m_float *X  = layer->stored_input->data;
    const m_float *D  = layer->delta->data;

    if (layer->is_tied) {
        // tied_dW: [vocab_size, dim] => dTable[o, in] += sum_b delta[b, o] * X[b, in]
        #pragma omp parallel for schedule(static)
        for (uint32_t o = 0; o < n_out; o++) {
            m_float *de_row = layer->tied_dW->data + (uint32_t)o * n_in;
            for (uint32_t b = 0; b < batch; b++) {
                const m_float d = D[(uint32_t)b * n_out + o];
                const m_float *x_row = X + (uint32_t)b * n_in;
                for (uint32_t in = 0; in < n_in; in++)
                    de_row[in] += d * x_row[in];
            }
        }
        return;
    }
    assert_matrix_is_allocated(layer->stored_input);
    assert_matrix_is_allocated(layer->delta);
    assert_matrix_is_allocated(layer->dW);
    m_float *dW = layer->dW->data;

    #pragma omp parallel for schedule(dynamic, 16)
    for (uint32_t in = 0; in < n_in; in++) {
        m_float *dw_row = dW + (uint32_t)in * n_out;

        for (uint32_t o = 0; o < n_out; o++) dw_row[o] = 0;

        for (uint32_t b = 0; b < batch; b++) {
            const m_float x = X[(uint32_t)b * n_in + in];
            const m_float *d_row = D + (uint32_t)b * n_out;
            for (uint32_t o = 0; o < n_out; o++)
                dw_row[o] += x * d_row[o];
        }
    }
}

void compute_input_gradient(const DenseLayer *layer)
{


    const uint32_t n_in = layer->input_count;
    const uint32_t n_out = layer->output_count;


    if (layer->is_tied) {
        // dX[b, in] = sum_o delta[b, o] * E[o, in]
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < layer->batch_size; b++) {
            const m_float *d_row = layer->delta->data + (uint32_t)b * n_out;
            m_float *dx_row = layer->dX->data + (uint32_t)b * n_in;
            for (uint32_t in = 0; in < n_in; in++) dx_row[in] = 0.0f;
            for (uint32_t o = 0; o < n_out; o++) {
                const m_float d = d_row[o];
                const m_float *e_row = layer->tied_weights->data + (uint32_t)o * n_in;
                for (uint32_t in = 0; in < n_in; in++)
                    dx_row[in] += d * e_row[in];
            }
        }
        return;
    }

    assert_matrix_is_allocated(layer->delta);
    assert_matrix_is_allocated(layer->weights);
    assert_matrix_is_allocated(layer->dX);
    assert_matrix_size(layer->weights, layer->input_count, layer->output_count);
    assert_matrix_size(layer->dX, layer->batch_size, layer->input_count);

    #pragma omp parallel for schedule(static)
    for (uint32_t b = 0; b < layer->batch_size; b++) {
        const m_float *d_row = layer->delta->data + (uint32_t)b * n_out;
        for (uint32_t in = 0; in < n_in; in++) {
            const m_float *w_row = layer->weights->data + (uint32_t)in * n_out;
            m_float sum = 0.0;
            for (uint32_t out = 0; out < n_out; out++)
                sum += d_row[out] * w_row[out];
            layer->dX->data[(uint32_t)b * n_in + in] = sum;
        }
    }
}

void compute_bias_gradient(const DenseLayer *layer)
{
    assert_matrix_is_allocated(layer->delta);
    assert_matrix_is_allocated(layer->dB);
    assert_matrix_size(layer->dB, 1, layer->delta->col_size);

    #pragma omp parallel for schedule(static)
    for (uint32_t col = 0; col < layer->delta->col_size; col++) {
        m_float sum = 0.0;
        
        for (uint32_t row = 0; row < layer->delta->row_size; row++) {
            sum += get_element(layer->delta,row, col);
        }
        
        set_element(sum, layer->dB, 0, col);
    }

    
}

void forward(DenseLayer *layer, const Matrix *input, bool prediction)
{
    if (layer == NULL || input == NULL) panic("Forward Pass", NEURC_ALLOC_ERROR);
    assert_matrix_size(input, input->row_size, layer->input_count);

    
    if (prediction && input->row_size != layer->batch_size) {
        layer_resize_batch(layer, input->row_size);
    }

    if (!prediction && input->row_size != layer->batch_size) {
        panic("Input row size not matched with batch size", NEURC_INCORRECT_SHAPE);
    }

    mat_copy(input, layer->stored_input);

    if (layer->is_tied) {
        // stored_input: [batch, dim], tied_weights: [vocab_size, dim]
        //output pre_activation: [batch, vocab_size]  =>  X @ E^T
        const uint32_t batch = layer->batch_size;
        const uint32_t n_in  = layer->input_count;
        const uint32_t n_out = layer->output_count;
        #pragma omp parallel for schedule(static)
        for (uint32_t b = 0; b < batch; b++) {
            const m_float *x_row = layer->stored_input->data + (uint32_t)b * n_in;
            m_float *out_row = layer->pre_activation->data + (uint32_t)b * n_out;
            for (uint32_t o = 0; o < n_out; o++) {
                const m_float *e_row = layer->tied_weights->data + (uint32_t)o * n_in;
                m_float sum = 0.0f;
                for (uint32_t in = 0; in < n_in; in++)
                    sum += x_row[in] * e_row[in];
                out_row[o] = sum;
            }
        }
    } else {
        matmul(layer->stored_input, layer->weights, layer->pre_activation);
    }
    add_bias(layer->pre_activation, layer->bias);
    mat_copy(layer->pre_activation, layer->post_activation);

    if (layer->activation == SOFTMAX) softmax_func(layer->post_activation);
    else map(layer->post_activation, layer->activation_function);
}


void backward(DenseLayer *layer, Matrix *gradient, bool skip_input_grad)
{   
    
    assert_matrix_is_allocated(gradient);
    assert_matrix_size(gradient, layer->batch_size, layer->output_count);
   
    if (layer->activation == SOFTMAX)
    {
        
        mat_copy(gradient, layer->delta);
    }
    else
    {
        mat_copy(layer->pre_activation, layer->delta);
        map(layer->delta, layer->derivative_function);
        hadamard(layer->delta, gradient);
    }

    compute_weights_gradient(layer);
    compute_bias_gradient(layer);
    if (!skip_input_grad) compute_input_gradient(layer);
 
}

void tie_dense_weights(DenseLayer *layer, Matrix *embed_table, Matrix *embed_dTable)
{
    if (!layer || !embed_table || !embed_dTable) panic("Tie Weights", NEURC_INCORRECT_ARGS);
    // Dense: input_count = dim, output_count = vocab_size
    // Embed: row_size = vocab_size, col_size = dim
    if (embed_table->row_size != layer->output_count || embed_table->col_size != layer->input_count) {
        panic("Tie Weights shape mismatch", NEURC_INCORRECT_SHAPE);
    }

    if (layer->weights) { mat_destroy(layer->weights); layer->weights = NULL; }
    if (layer->dW)      { mat_destroy(layer->dW);      layer->dW = NULL; }
    if (layer->mW)      { mat_destroy(layer->mW);      layer->mW = NULL; }
    if (layer->vW)      { mat_destroy(layer->vW);      layer->vW = NULL; }

    layer->is_tied = true;
    layer->tied_weights = embed_table;
    layer->tied_dW = embed_dTable;
}