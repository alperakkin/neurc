#ifndef NEURC_ATTENTION_H
#define NEURC_ATTENTION_H
#include <stdint.h>
#include "layer.h"
#include "layernorm.h"



typedef struct 
{
    uint32_t embed_dim;
    uint32_t batch_size;
    uint32_t seq_len;
    m_float scale;

    // Layer Normalization

    LayerNorm *layer_norm;

    // Projection sub-layers (D -> D, LINEAR)
    DenseLayer *q_proj;
    DenseLayer *k_proj;
    DenseLayer *v_proj;
    DenseLayer *o_proj;

    // Batch-level buffers [B*T, ...]
    Matrix *P_all;        // [B*T, T] Attention weights
    Matrix *O_all;        // [B*T, D] Attention outputs
    Matrix *dQ_all;       // [B*T, D] Query gradients
    Matrix *dK_all;       // [B*T, D] Key gradients
    Matrix *dV_all;       // [B*T, D] Value gradients
    Matrix *dX;           // [B*T, D] Input gradient

    // Per-sequence scratch buffers
    Matrix *Q_b;          // [T, D]
    Matrix *K_b;          // [T, D]
    Matrix *V_b;          // [T, D]
    Matrix *O_b;          // [T, D]
    Matrix *dO_b;         // [T, D]
    Matrix *dQ_b;         // [T, D]
    Matrix *dK_b;         // [T, D]
    Matrix *dV_b;         // [T, D]
    Matrix *P_b;          // [T, T]

    Matrix *S_b;          // [T, T]
    Matrix *dP_b;         // [T, T]
    Matrix *dS_b;         // [T, T]
    Matrix *K_b_T;        // [D, T]
    Matrix *V_b_T;        // [D, T]
    Matrix *P_b_T;        // [T, T]
    Matrix *dS_b_T;       // [T, T]

} AttentionLayer;


AttentionLayer *create_attention_layer(uint32_t embed_dim, uint32_t seq_len);

void attention_resize_batch(AttentionLayer *attn, uint32_t new_batch_size);

void attention_forward(AttentionLayer *attn, const Matrix *input, bool prediction);

void attention_backward(AttentionLayer *attn, Matrix *gradient, bool skip_input_grad);

void destroy_attention_layer(AttentionLayer *attn);

#endif