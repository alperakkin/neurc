#include "feedforward.h"
#include "layer.h"
#include "errors.h"
#include <stdlib.h>
#include <string.h>



FFNLayer *create_ffn_layer(uint32_t embed_dim, uint32_t hidden_dim, uint32_t seq_len, Activations activation)
{
    FFNLayer *layer = calloc(1, sizeof(FFNLayer));
    if (!layer) panic("FFN Layer could not be initialized", NEURC_ALLOC_ERROR);
    layer->embed_dim = embed_dim;
    layer->hidden_dim = hidden_dim;
    layer->seq_len = seq_len;
    layer->batch_size = 0;
    layer->activation = activation;

    layer->layer_norm = create_layernorm(embed_dim, 1e-5f);
    layer->fc1 = create_dense_layer(embed_dim, hidden_dim, activation);
    layer->fc2 = create_dense_layer(hidden_dim, embed_dim, LINEAR);
    layer->dX = NULL;

    return layer;
}

void ffn_resize_batch(FFNLayer *layer, uint32_t new_batch_size)
{
    if(new_batch_size == layer->batch_size) return;

    uint32_t total_tokens = new_batch_size * layer->seq_len;
    layer_resize_batch(layer->fc1, total_tokens);
    layer_resize_batch(layer->fc2, total_tokens);

    if(layer->dX) mat_destroy(layer->dX);
    
    layer->dX = mat_create(total_tokens, layer->embed_dim, NULL);
    layer->batch_size = new_batch_size;

}

void ffn_forward(FFNLayer *layer, const Matrix *input, bool prediction)
{
    layernorm_forward(layer->layer_norm, input);
    forward(layer->fc1,layer->layer_norm->output, prediction);
    forward(layer->fc2,layer->fc1->post_activation, prediction);

    mat_add(layer->fc2->post_activation, input);
    

}

void ffn_backward(FFNLayer *layer, Matrix *grad, bool skip_input_grad)
{
    backward(layer->fc2,grad, false);
    backward(layer->fc1, layer->fc2->dX, skip_input_grad);

    if (!skip_input_grad)
    {
        layernorm_backward(layer->layer_norm, layer->fc1->dX);
        memcpy(layer->dX->data, layer->layer_norm->dX->data, layer->dX->col_size * layer->dX->row_size * sizeof(m_float));
        mat_add(layer->dX, grad);
    }


}


void destroy_ffn_layer(FFNLayer *layer)
{
    if (!layer) return;
    destroy_layernorm(layer->layer_norm);
    destroy_dense_layer(layer->fc1);
    destroy_dense_layer(layer->fc2);
    mat_destroy(layer->dX);
    free(layer);
}