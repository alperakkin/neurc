#ifndef NEURC_NETWORK_H
#define NEURC_NETWORK_H

#include "layer.h"
#include "attention.h"
#include "feedforward.h"
#include "optimizer.h"
#include "embedding.h"
#include "device.h"

typedef struct {
    uint32_t input;
    uint32_t output;
    uint32_t embed_dim;
    uint32_t seq_len;
    uint32_t hidden_dim;
    uint32_t num_heads;
} Shape;



typedef enum {
    LAYER_DENSE,
    LAYER_ATTENTION,
    LAYER_FFN
} LayerType;

typedef struct {
    LayerType type;
    union {
        DenseLayer *dense;
        AttentionLayer *attention;
        FFNLayer *ffn;
    };
} LayerNode;

typedef struct {
    uint32_t length;
    uint32_t batch_size;
    uint32_t epoch_size;
    m_float loss;
    LayerNode **layers;
    Optimizer *optimizer;
    bool needs_input_grad;
    Embedding *embedding;
    DeviceType device_type;
    
} Network;

Network *create_network(DeviceType device_type);
void destroy_network(Network *network);
void set_batch_size(Network *network, uint32_t batch_size);
void add_layer(Network *network, Shape shape, Activations activation, LayerType layer_type);
void network_forward(Network *network, Matrix *input);
void network_backward(Network *network, Matrix *gradient);
void network_step(Network *network);
Matrix *network_output(Network *network);
Matrix *predict(Network *network, const Matrix *input);
m_float evaluate_mse(Network *network, const Matrix *x, const Matrix *y);
m_float evaluate_accuracy(Network *network, const Matrix *x, const Matrix *y, m_float threshold);
uint32_t argmax_row(const Matrix *m, uint32_t row);
m_float evaluate_accuracy_argmax(Network *network, const Matrix *x, const Matrix *y);
void set_optimizer(Network *network, Optimizer *opt);
void destroy_layer(LayerNode *layer);
void set_learning_rate(Network *network, m_float lr);
void network_tie_weights(Network *network, Embedding *embed);
void set_embedding(Network *network, Embedding* embedding);
#endif