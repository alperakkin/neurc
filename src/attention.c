#include "attention.h"
#include "errors.h"
#include "matrix.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>



AttentionLayer *create_attention_layer(uint32_t embed_dim, uint32_t seq_len)
{
       

    AttentionLayer *attention = calloc(1, sizeof(AttentionLayer));
    if(!attention) panic("Attention Layer could not be created", NEURC_ALLOC_ERROR);
    attention->embed_dim = embed_dim;
    attention->seq_len = seq_len;
    attention->batch_size = 0;
    attention->scale =  1.0f / sqrt(embed_dim);
    attention->q_proj = create_layer(embed_dim, embed_dim, LINEAR);
    attention->k_proj = create_layer(embed_dim, embed_dim, LINEAR);
    attention->v_proj = create_layer(embed_dim, embed_dim, LINEAR);
    attention->o_proj = create_layer(embed_dim, embed_dim, LINEAR);
    attention->S_b = mat_create(seq_len, seq_len, NULL);
    attention->dS_b = mat_create(seq_len, seq_len, NULL);
    attention->dP_b = mat_create(seq_len, seq_len, NULL);
    attention->P_b_T = mat_create(seq_len, seq_len, NULL);
    attention->dS_b_T = mat_create(seq_len, seq_len, NULL);
    attention->K_b_T = mat_create(embed_dim, seq_len, NULL);
    attention->V_b_T = mat_create(embed_dim, seq_len, NULL);

    return attention;
}

void attention_resize_batch(AttentionLayer *attn, uint32_t new_batch_size)
{
    if(!attn) panic("Attention not initialized", NEURC_ALLOC_ERROR);
    if (new_batch_size == 0) panic("Batch Size must be above zero", NEURC_INCORRECT_SIZE);

    if (attn->batch_size == new_batch_size) return;
    uint32_t total_tokens = new_batch_size * attn->seq_len;
    layer_resize_batch(attn->q_proj, total_tokens);
    layer_resize_batch(attn->k_proj, total_tokens);
    layer_resize_batch(attn->v_proj, total_tokens);
    layer_resize_batch(attn->o_proj, total_tokens);
    if (attn->P_all) mat_destroy(attn->P_all);
    if (attn->O_all) mat_destroy(attn->O_all);
    if (attn->dQ_all) mat_destroy(attn->dQ_all);
    if (attn->dK_all) mat_destroy(attn->dK_all);
    if (attn->dV_all) mat_destroy(attn->dV_all);
    if (attn->dX) mat_destroy(attn->dX);
    attn->P_all = mat_create(total_tokens, attn->seq_len, NULL);
    attn->O_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dQ_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dK_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dV_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dX = mat_create(total_tokens, attn->embed_dim, NULL);

    attn->batch_size = new_batch_size;

}

void attention_forward(AttentionLayer *attn, const Matrix *input, bool prediction);

void attention_backward(AttentionLayer *attn, Matrix *gradient, bool skip_input_grad);

void destroy_attention_layer(AttentionLayer *attn)
{
    if (!attn) return;
    destroy_layer(attn->q_proj);
    destroy_layer(attn->k_proj);
    destroy_layer(attn->v_proj);
    destroy_layer(attn->o_proj);
    mat_destroy(attn->dS_b);
    mat_destroy(attn->dP_b);
    mat_destroy(attn->S_b);
    mat_destroy(attn->P_b_T);
    mat_destroy(attn->dS_b_T);
    mat_destroy(attn->K_b_T);
    mat_destroy(attn->V_b_T);
    mat_destroy(attn->P_all);
    mat_destroy(attn->O_all);
    mat_destroy(attn->dQ_all);
    mat_destroy(attn->dK_all);
    mat_destroy(attn->dV_all);
    mat_destroy(attn->dX);
    free(attn);

}