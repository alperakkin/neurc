#ifndef NEURC_ATTENTION_H
#define NEURC_ATTENTION_H
#include <stdint.h>
#include "layer.h"



typedef struct 
{
    // --- Dimensions & Hyperparameters ---
    uint32_t embed_dim;   // D: Size of each token embedding vector
    uint32_t batch_size;  // B: Number of independent sequences in a batch
    uint32_t seq_len;     // T: Context length (number of tokens per sequence)
    m_float scale;        // Scaling factor 1.0f / sqrt(D) to stabilize dot products

    // --- Learnable Projection Sub-layers (each D -> D, LINEAR) ---
    Layer *q_proj;        // Query projection (W_q): maps input X -> Q
    Layer *k_proj;        // Key projection   (W_k): maps input X -> K
    Layer *v_proj;        // Value projection (W_v): maps input X -> V
    Layer *o_proj;        // Output projection(W_o): maps concatenated attention output O -> Y

    // --- Batch-level Buffers (Shape: [B * T, ...] - resized per batch_size) ---
    Matrix *P_all;        // [B*T, T] Stored attention weights (softmax outputs) for all sequences; needed in backward
    Matrix *O_all;        // [B*T, D] Weighted sum outputs (P_b @ V_b) stacked across batch; input to o_proj
    Matrix *dQ_all;       // [B*T, D] Accumulated gradients w.r.t. Queries across batch; fed to q_proj backward
    Matrix *dK_all;       // [B*T, D] Accumulated gradients w.r.t. Keys across batch; fed to k_proj backward
    Matrix *dV_all;       // [B*T, D] Accumulated gradients w.r.t. Values across batch; fed to v_proj backward
    Matrix *dX;           // [B*T, D] Final input gradient (q_proj->dX + k_proj->dX + v_proj->dX) passed to previous layer

    // --- Per-Sequence Scratch Buffers (allocated once at creation to avoid loop mallocs) ---
    Matrix *S_b;          // [T, T]   Attention scores (Q_b @ K_b^T * scale), overwritten in-place by softmax to become P_b
    Matrix *dP_b;         // [T, T]   Gradient w.r.t. attention probabilities (dO_b @ V_b^T) during backward
    Matrix *dS_b;         // [T, T]   Gradient w.r.t. pre-softmax scores (from softmax_rows_backward) during backward
    Matrix *K_b_T;        // [D, T]   Transpose scratch buffer for K_b (used in forward Q_b @ K_b^T)
    Matrix *V_b_T;        // [D, T]   Transpose scratch buffer for V_b (used in backward dO_b @ V_b^T)
    Matrix *P_b_T;        // [T, T]   Transpose scratch buffer for P_b (used in backward P_b^T @ dO_b)
    Matrix *dS_b_T;       // [T, T]   Transpose scratch buffer for dS_b (used in backward dS_b^T @ Q_b)

} AttentionLayer;


AttentionLayer *create_attention_layer(uint32_t embed_dim, uint32_t seq_len);

void attention_resize_batch(AttentionLayer *attn, uint32_t new_batch_size);

void attention_forward(AttentionLayer *attn, const Matrix *input, bool prediction);

void attention_backward(AttentionLayer *attn, Matrix *gradient, bool skip_input_grad);

void destroy_attention_layer(AttentionLayer *attn);

#endif