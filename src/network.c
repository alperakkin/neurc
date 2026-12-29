#include <stdlib.h>
#include <stdio.h>
#include <stdbool.h>
#include "network.h"
#include "layer.h"
#include "attention.h"
#include "loss.h"
#include "dashboard.h"
#include "errors.h"
#include "optimizer.h"
#include "feedforward.h"


#define _POSIX_C_SOURCE 199309L
#include <time.h>

static Matrix *node_output(LayerNode *node)
{
    if (node->type == LAYER_DENSE)
        return node->dense->post_activation;
    else if(node->type == LAYER_ATTENTION)
        return node->attention->o_proj->post_activation;
    else if(node->type == LAYER_FFN)
        return node->ffn->fc2->post_activation;
    return NULL;
}

static Matrix *node_dx(LayerNode *node)
{
    if (node->type == LAYER_DENSE)
        return node->dense->dX;
    else if(node->type == LAYER_ATTENTION)
        return node->attention->dX;
    else if(node->type == LAYER_FFN)
        return node->ffn->dX;
    else return node->dense->dX;
}

static uint32_t node_output_dim(LayerNode *node)
{
    if (node->type == LAYER_DENSE)
        return node->dense->output_count;
    else if(node->type == LAYER_ATTENTION)
        return node->attention->embed_dim;
    else if(node->type == LAYER_FFN)
        return node->ffn->embed_dim;
    else return 0;
}

static uint32_t node_batch_size(LayerNode *node)
{
    if (node->type == LAYER_DENSE)
        return node->dense->batch_size;
        else if(node->type == LAYER_ATTENTION)
        return node->attention->batch_size * node->attention->seq_len;
    else if(node->type == LAYER_FFN)
        return node->ffn->batch_size * node->ffn->seq_len;
    else return 0;
}

static void node_resize_batch(LayerNode *node, uint32_t batch_size)
{
    if (node->type == LAYER_DENSE)
        layer_resize_batch(node->dense, batch_size);
    else if (node->type == LAYER_ATTENTION)
        attention_resize_batch(node->attention, batch_size / node->attention->seq_len);
    else if (node->type == LAYER_FFN)
        ffn_resize_batch(node->ffn, batch_size / node->ffn->seq_len);

}

static void node_forward(LayerNode *node, const Matrix *input, bool prediction)
{
    if (node->type == LAYER_DENSE)
        forward(node->dense, input, prediction);
    else if (node->type == LAYER_ATTENTION)
        attention_forward(node->attention, input, prediction);
    else if (node->type == LAYER_FFN)
        ffn_forward(node->ffn, input, prediction);
}

static void node_backward(LayerNode *node, Matrix *gradient, bool skip_input_grad)
{
    if (node->type == LAYER_DENSE)
    {
        backward(node->dense, gradient, skip_input_grad);
        
    }

    else if (node->type == LAYER_ATTENTION)
    {
        attention_backward(node->attention, gradient, skip_input_grad);
        

    }
    else if(node->type == LAYER_FFN)
    {
        ffn_backward(node->ffn, gradient, skip_input_grad);
        
    }
}

static void node_step(LayerNode *node, Optimizer *opt)
{
   
  if (node->type == LAYER_DENSE) {   
        optimizer_step(opt, node->dense);
    
    } else if (node->type == LAYER_ATTENTION) {
        optimizer_step(opt, node->attention->q_proj);
        optimizer_step(opt, node->attention->k_proj);
        optimizer_step(opt, node->attention->v_proj);
        optimizer_step(opt, node->attention->o_proj);
        layernorm_step(node->attention->layer_norm, opt, node->attention->batch_size * node->attention->seq_len);
    } else if (node->type == LAYER_FFN) {
        optimizer_step(opt, node->ffn->fc1);
        optimizer_step(opt, node->ffn->fc2);
        layernorm_step(node->ffn->layer_norm, opt, node->ffn->batch_size * node->ffn->seq_len);
        
    }
}

static void node_destroy(LayerNode *node)
{
    if (!node) return;
    if (node->type == LAYER_DENSE)
        destroy_dense_layer(node->dense);
    else if (node->type == LAYER_ATTENTION)
        destroy_attention_layer(node->attention);
    else if (node->type == LAYER_FFN)
        destroy_ffn_layer(node->ffn);
    free(node);
}



Network *create_network(DeviceType device_type)
{
    Network *network = calloc(1, sizeof(Network));
    if (!network) return NULL;

    network->batch_size = 0;
    network->length = 0;
    network->epoch_size = 0;
    network->layers = NULL;
    network->optimizer = NULL;
    network->needs_input_grad = false;
    network->embedding = NULL;
    if (device_type == GPU) gpu_init_device();
    network->device_type = device_type;

    return network;
}

void set_embedding(Network *network, Embedding* embedding)
{
    network->embedding = embedding;
}

void set_batch_size(Network *network, uint32_t batch_size)
{
    if (network->length == 0) panic("Add layers before setting batch size", NEURC_ALLOC_ERROR);

    network->batch_size = batch_size;
    for (uint32_t index = 0; index < network->length; index++)
    {
        node_resize_batch(network->layers[index], batch_size);
    }
}

void add_layer(Network *network, Shape shape, Activations activation, LayerType layer_type)
{
    if (!network) return;

    uint32_t expected_in = (layer_type == LAYER_DENSE) ? shape.input : shape.embed_dim;
    if (network->length > 0 && node_output_dim(network->layers[network->length - 1]) != expected_in)
        panic("Current Layer Input does not match with Previous Layer Output", NEURC_INCORRECT_SHAPE);

    LayerNode **tmp = realloc(network->layers, (network->length + 1) * sizeof(LayerNode *));
    if (!tmp) return;

    network->layers = tmp;

    LayerNode *node = calloc(1, sizeof(LayerNode));
    if (!node) panic("Create LayerNode", NEURC_ALLOC_ERROR);

    node->type = layer_type;
    if (layer_type == LAYER_DENSE)
    {
        node->dense = create_dense_layer(shape.input, shape.output, activation);
    }
    else if (layer_type == LAYER_ATTENTION)
    {
        node->attention = create_attention_layer(shape.embed_dim, shape.seq_len, shape.num_heads, activation);
    }
    else if (layer_type == LAYER_FFN)
    {
        node->ffn = create_ffn_layer(shape.embed_dim, shape.hidden_dim ,shape.seq_len, activation);
    }


    network->layers[network->length] = node;
    network->length++;
}

void set_learning_rate(Network *network, m_float lr)
{
    if (!network || !network->optimizer) return;
    network->optimizer->learning_rate = lr;
    
}

void destroy_network(Network *network)
{
    if (!network) return;

    for (uint32_t i = 0; i < network->length; i++) {
        node_destroy(network->layers[i]);
    }

    if (network->layers) free(network->layers);
    if (network->optimizer) free(network->optimizer);
    if(network->embedding) destroy_embedding(network->embedding);

    if(network->device_type == GPU) gpu_free_device();


    free(network);
}

void network_forward(Network *network, Matrix *input)
{
    if (node_batch_size(network->layers[0]) != input->row_size) {
        for (uint32_t index = 0; index < network->length; index++) {
            node_resize_batch(network->layers[index], input->row_size);
        }
    }

    const Matrix *prev = input;
    for (uint32_t index = 0; index < network->length; index++)
    {
        node_forward(network->layers[index], prev, FORWARD_TRANING);
        prev = node_output(network->layers[index]);
    }
}

void network_backward(Network *network, Matrix *gradient)
{
    Matrix *grad = gradient;
    for (uint32_t index = network->length; index-- > 0; )
    {
        bool skip_input_grad = (index == 0 && !network->needs_input_grad);
        node_backward(network->layers[index], grad, skip_input_grad);
        grad = node_dx(network->layers[index]);
    }
}

void network_step(Network *network)
{
    if (network->optimizer->type == OPT_ADAM) {
        network->optimizer->t++;
    }

    for (uint32_t index = network->length; index-- > 0; )
        node_step(network->layers[index], network->optimizer);
    
  
}

Matrix *network_output(Network *network)
{
    if (!network || network->length == 0) panic("network_output", NEURC_ALLOC_ERROR);
    return node_output(network->layers[network->length - 1]);
}



Matrix *predict(Network *network, const Matrix *input)
{
    if (network == NULL || network->length == 0)
        panic("Predict: network has no layers", NEURC_ALLOC_ERROR);
    assert_matrix_is_allocated(input);

    const Matrix *prev = input;
    for (uint32_t index = 0; index < network->length; index++)
    {
        node_forward(network->layers[index], prev, FORWARD_PREDICT);
        prev = node_output(network->layers[index]);
    }

    Matrix *output = node_output(network->layers[network->length - 1]);

    if (output->row_size != input->row_size)
        panic("Predict: output rows do not match input rows", NEURC_INCORRECT_SHAPE);

    return output;
}

m_float evaluate_mse(Network *network, const Matrix *x, const Matrix *y)
{
    Matrix *pred = predict(network, x);
    assert_matrixes_have_identical_shape(pred, y);
    m_float sum_of = 0;
    for (uint32_t i = 0; i < pred->row_size; i++)
    {
        for (uint32_t j = 0; j < pred->col_size; j++)
        {
            m_float diff = get_element(pred, i, j) - get_element(y, i, j);
            sum_of += diff * diff;
        }
    }
    return sum_of / get_size(y);
}

m_float evaluate_accuracy(Network *network, const Matrix *x, const Matrix *y, m_float threshold)
{
    Matrix *pred = predict(network, x);
    assert_matrixes_have_identical_shape(pred, y);
    uint32_t correct = 0;

    for (uint32_t i = 0; i < pred->row_size; i++)
    {
        m_float p = get_element(pred, i, 0);
        m_float t = get_element(y, i, 0);

        uint32_t pred_class = (p >= threshold) ? 1 : 0;
        uint32_t true_class = (t >= threshold) ? 1 : 0;

        if (pred_class == true_class)
            correct++;
    }

    return (m_float)correct / (m_float)pred->row_size;
}

uint32_t argmax_row(const Matrix *m, uint32_t row)
{
    uint32_t best = 0;
    m_float best_val = get_element(m, row, 0);
    for (uint32_t c = 1; c < m->col_size; c++)
    {
        m_float v = get_element(m, row, c);
        if (v > best_val) { best_val = v; best = c; }
    }
    return best;
}

m_float evaluate_accuracy_argmax(Network *network, const Matrix *x, const Matrix *y)
{
    Matrix *pred = predict(network, x);
    assert_matrixes_have_identical_shape(pred, y);

    uint32_t correct = 0;
    for (uint32_t i = 0; i < pred->row_size; i++)
    {
        if (argmax_row(pred, i) == argmax_row(y, i))
            correct++;
    }
    return (m_float)correct / (m_float)pred->row_size;
}

void set_optimizer(Network *network, Optimizer *opt)
{
    if (!network->optimizer) network->optimizer = malloc(sizeof(Optimizer));
    *network->optimizer = *opt;
}

void network_tie_weights(Network *network, Embedding *embed)
{
    if (!network || network->length == 0 || !embed) panic("network_tie_weights", NEURC_INCORRECT_ARGS);
    LayerNode *last = network->layers[network->length - 1];
    if (last->type != LAYER_DENSE) panic("Last layer must be DENSE for weight tying", NEURC_INCORRECT_ARGS);
    tie_dense_weights(last->dense, embed->table, embed->dTable);
}