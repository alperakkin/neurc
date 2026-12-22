#include "layer.h"
#include "errors.h"
#include "matrix.h"
#include "activation.h"
#include "loss.h"
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <cblas.h>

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


    if (layer->is_tied) {
        const int M = (int)layer->output_count; // n_out
        const int N = (int)layer->input_count;  // n_in
        const int K = (int)layer->batch_size;   // batch
        
        // tied_dW (M x N) += delta^T (M x K) * stored_input (K x N)
        cblas_sgemm(
            CblasRowMajor, CblasTrans, CblasNoTrans,
            M, N, K,
            1.0f,
            layer->delta->data, M,         
            layer->stored_input->data, N,  
            1.0f,                          
            layer->tied_dW->data, N
        );
        return;
    }
    assert_matrix_is_allocated(layer->stored_input);
    assert_matrix_is_allocated(layer->delta);
    assert_matrix_is_allocated(layer->dW);
    assert_matrix_is_allocated(layer->dW);
    // dW (n_in x n_out) = stored_input^T (n_in x batch) * delta (batch x n_out)
    matmul_at_b(layer->stored_input, layer->delta, layer->dW);
}

void compute_input_gradient(const DenseLayer *layer)
{

    if (layer->is_tied) {
            assert_matrix_is_allocated(layer->tied_weights);
            // dX (batch x n_in) = delta (batch x n_out) * tied_weights (n_out x n_in)
            matmul(layer->delta, layer->tied_weights, layer->dX);
            return;
        }

        assert_matrix_is_allocated(layer->weights);
        assert_matrix_size(layer->weights, layer->input_count, layer->output_count);
        // dX (batch x n_in) = delta (batch x n_out) * weights^T (n_out x n_in)
        matmul_a_bt(layer->delta, layer->weights, layer->dX);
}


void compute_bias_gradient(const DenseLayer *layer)
{
    assert_matrix_is_allocated(layer->delta);
    assert_matrix_is_allocated(layer->dB);
    assert_matrix_size(layer->dB, 1, layer->delta->col_size);

    const uint32_t rows = layer->delta->row_size;
    const uint32_t cols = layer->delta->col_size;
    m_float *dB = layer->dB->data;
    const m_float *D = layer->delta->data;

    memset(dB, 0, cols * sizeof(m_float));

    for (uint32_t row = 0; row < rows; row++) {
        const m_float *d_row = D + (uint32_t)row * cols;
        for (uint32_t col = 0; col < cols; col++) {
            dB[col] += d_row[col];
        }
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
   

    if (layer->activation == SOFTMAX || layer->activation == LINEAR)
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