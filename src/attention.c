#include "attention.h"
#include "errors.h"
#include "matrix.h"
#include "layer.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>




AttentionLayer *create_attention_layer(uint32_t embed_dim, uint32_t seq_len, u_int32_t num_heads, Activations activation)
{
       
    if(embed_dim % num_heads != 0) panic("Attention heads must be a factor of embedding dimension", NEURC_INCORRECT_ARGS);
    AttentionLayer *attention = calloc(1, sizeof(AttentionLayer));
    if(!attention) panic("Attention Layer could not be created", NEURC_ALLOC_ERROR);

    uint32_t head_dim = embed_dim / num_heads;
    attention->activation = activation;
    attention->num_heads = num_heads;
    attention->head_dim = head_dim;
    attention->embed_dim = embed_dim;
    attention->seq_len = seq_len;
    attention->batch_size = 0;
    attention->scale =  1.0f / sqrt(head_dim);
    attention->q_proj = create_dense_layer(embed_dim, embed_dim, LINEAR);
    attention->k_proj = create_dense_layer(embed_dim, embed_dim, LINEAR);
    attention->v_proj = create_dense_layer(embed_dim, embed_dim, LINEAR);
    attention->o_proj = create_dense_layer(embed_dim, embed_dim, LINEAR);
    attention->S_b = mat_create(seq_len, seq_len, NULL);
    attention->dS_b = mat_create(seq_len, seq_len, NULL);
    attention->dP_b = mat_create(seq_len, seq_len, NULL);
    attention->P_b_T = mat_create(seq_len, seq_len, NULL);
    attention->dS_b_T = mat_create(seq_len, seq_len, NULL);
    attention->K_b_T = mat_create(embed_dim, seq_len, NULL);
    attention->V_b_T = mat_create(embed_dim, seq_len, NULL);
    attention->Q_b = mat_create(seq_len, embed_dim, NULL);
    attention->K_b = mat_create(seq_len, embed_dim, NULL);
    attention->V_b = mat_create(seq_len, embed_dim, NULL);
    attention->O_b = mat_create(seq_len, embed_dim, NULL);
    attention->dO_b = mat_create(seq_len, embed_dim, NULL);
    attention->dQ_b = mat_create(seq_len, embed_dim, NULL);
    attention->dK_b = mat_create(seq_len, embed_dim, NULL);
    attention->dV_b = mat_create(seq_len, embed_dim, NULL);
    attention->P_b = mat_create(seq_len, seq_len, NULL);
    attention->Q_h = mat_create(seq_len, head_dim, NULL);
    attention->K_h = mat_create(seq_len, head_dim, NULL);
    attention->V_h = mat_create(seq_len, head_dim, NULL);
    attention->O_h = mat_create(seq_len, head_dim, NULL);
    attention->dO_h = mat_create(seq_len, head_dim, NULL);
    attention->dQ_h = mat_create(seq_len, head_dim, NULL);
    attention->dK_h = mat_create(seq_len, head_dim, NULL);
    attention->dV_h = mat_create(seq_len, head_dim, NULL);
    attention->K_h_T = mat_create(head_dim, seq_len, NULL);
    attention->V_h_T = mat_create(head_dim, seq_len, NULL);
    
    attention->layer_norm = create_layernorm(embed_dim, 1e-5f);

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
    attn->P_all = mat_create(new_batch_size * attn->num_heads * attn->seq_len, attn->seq_len, NULL);
    attn->O_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dQ_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dK_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dV_all = mat_create(total_tokens, attn->embed_dim, NULL);
    attn->dX = mat_create(total_tokens, attn->embed_dim, NULL);

    attn->batch_size = new_batch_size;

}

void attention_forward(AttentionLayer *attn, const Matrix *input, bool prediction)
{
    layernorm_forward(attn->layer_norm, input);

    forward(attn->q_proj, attn->layer_norm->output, prediction);
    forward(attn->k_proj, attn->layer_norm->output, prediction);
    forward(attn->v_proj, attn->layer_norm->output, prediction);


    for (uint32_t b = 0; b < attn->batch_size; b++)
    {
        uint32_t row_start = b * attn->seq_len;


        mat_slice_rows(attn->q_proj->post_activation,attn->Q_b,row_start, attn->seq_len);
        mat_slice_rows(attn->k_proj->post_activation,attn->K_b,row_start, attn->seq_len);
        mat_slice_rows(attn->v_proj->post_activation,attn->V_b,row_start, attn->seq_len);

        for (uint32_t h = 0; h < attn->num_heads; h++)
        {
            uint32_t col_start = h * attn->head_dim;
            for(uint32_t t=0; t<attn->seq_len; t++)
            {
                memcpy(attn->Q_h->data + t * attn->head_dim, attn->Q_b->data + (t * attn->embed_dim + col_start), attn->head_dim * sizeof(m_float));
                memcpy(attn->K_h->data + t * attn->head_dim, attn->K_b->data + (t * attn->embed_dim + col_start), attn->head_dim * sizeof(m_float));
                memcpy(attn->V_h->data + t * attn->head_dim, attn->V_b->data + (t * attn->embed_dim + col_start), attn->head_dim * sizeof(m_float));
            }
            transpose(attn->K_h, attn->K_h_T);
            matmul(attn->Q_h, attn->K_h_T, attn->S_b);
            mat_multiply_scalar(attn->S_b, attn->scale);
            mat_mask_causal(attn->S_b);
            softmax_func(attn->S_b);
            memcpy(attn->P_all->data + ((b * attn->num_heads + h) * attn->seq_len * attn->seq_len), attn->S_b->data, attn->S_b->row_size * attn->S_b->col_size * sizeof(m_float));
            matmul(attn->S_b, attn->V_h, attn->O_h);
            for(uint32_t t=0; t<attn->seq_len; t++)
            {
                memcpy(attn->O_b->data + (t * attn->embed_dim + col_start), attn->O_h->data + (t * attn->head_dim), attn->head_dim * sizeof(m_float));
            }
        }
        memcpy(attn->O_all->data + (row_start * attn->embed_dim), attn->O_b->data, attn->seq_len * attn->embed_dim * sizeof(m_float));



    }
    
    forward(attn->o_proj, attn->O_all, prediction);
    mat_add(attn->o_proj->post_activation, input);
 

}

void attention_backward(AttentionLayer *attn, Matrix *gradient, bool skip_input_grad)
{
    backward(attn->o_proj, gradient, false);


    for (uint32_t b = 0; b < attn->batch_size; b++)
    {
        uint32_t row_start = b * attn->seq_len;
        mat_slice_rows(attn->q_proj->post_activation, attn->Q_b,row_start, attn->seq_len);
        mat_slice_rows(attn->k_proj->post_activation, attn->K_b,row_start, attn->seq_len);
        mat_slice_rows(attn->v_proj->post_activation, attn->V_b,row_start, attn->seq_len);
        mat_slice_rows(attn->o_proj->dX, attn->dO_b,row_start, attn->seq_len);
       
        for (uint32_t h = 0; h < attn->num_heads; h++)
        {
            uint32_t col_start = h * attn->head_dim;
            for (uint32_t t = 0; t < attn->seq_len; t++)
            {
                memcpy(attn->Q_h->data + (t * attn->head_dim), attn->Q_b->data +(t * attn->embed_dim + col_start), attn->head_dim * sizeof(m_float));
                memcpy(attn->K_h->data + (t * attn->head_dim), attn->K_b->data +(t * attn->embed_dim + col_start), attn->head_dim * sizeof(m_float));
                memcpy(attn->V_h->data + (t * attn->head_dim), attn->V_b->data +(t * attn->embed_dim + col_start), attn->head_dim * sizeof(m_float));
                memcpy(attn->dO_h->data + (t * attn->head_dim), attn->dO_b->data +(t * attn->embed_dim + col_start), attn->head_dim * sizeof(m_float));
            }
            mat_slice_rows(attn->P_all, attn->P_b, (b * attn->num_heads + h) * attn->seq_len, attn->seq_len);


            transpose(attn->V_h, attn->V_h_T);
            matmul(attn->dO_h, attn->V_h_T, attn->dP_b);
            transpose(attn->P_b, attn->P_b_T);
            matmul(attn->P_b_T, attn->dO_h, attn->dV_h);
            softmax_rows_backward(attn->P_b, attn->dP_b, attn->dS_b);
            mat_multiply_scalar(attn->dS_b, attn->scale);
            matmul(attn->dS_b, attn->K_h, attn->dQ_h);
            transpose(attn->dS_b, attn->dS_b_T);
            matmul(attn->dS_b_T, attn->Q_h, attn->dK_h);

            for (uint32_t t = 0; t < attn->seq_len; t++)
            {       
                memcpy(attn->dQ_b->data + (t * attn->embed_dim + col_start), attn->dQ_h->data + (t * attn->head_dim), attn->head_dim * sizeof(m_float));
                memcpy(attn->dK_b->data + (t * attn->embed_dim + col_start), attn->dK_h->data + (t * attn->head_dim), attn->head_dim * sizeof(m_float));
                memcpy(attn->dV_b->data + (t * attn->embed_dim + col_start), attn->dV_h->data + (t * attn->head_dim), attn->head_dim * sizeof(m_float));
                
            }
            
        }
        memcpy(attn->dQ_all->data + (row_start * attn->embed_dim), attn->dQ_b->data, attn->seq_len * attn->embed_dim * sizeof(m_float));
        memcpy(attn->dK_all->data + (row_start * attn->embed_dim), attn->dK_b->data, attn->seq_len * attn->embed_dim * sizeof(m_float));
        memcpy(attn->dV_all->data + (row_start * attn->embed_dim), attn->dV_b->data, attn->seq_len * attn->embed_dim * sizeof(m_float));

    }

    backward(attn->q_proj, attn->dQ_all, skip_input_grad);
    backward(attn->k_proj, attn->dK_all, skip_input_grad);
    backward(attn->v_proj, attn->dV_all, skip_input_grad);
    if(!skip_input_grad)
    {
        memset(attn->dX->data, 0, attn->dX->row_size*attn->dX->col_size*sizeof(m_float));
        mat_add(attn->dX, attn->q_proj->dX);
        mat_add(attn->dX, attn->k_proj->dX);
        mat_add(attn->dX, attn->v_proj->dX);
        layernorm_backward(attn->layer_norm, attn->dX);
        memcpy(attn->dX->data, attn->layer_norm->dX->data, attn->dX->row_size * attn->dX->col_size * sizeof(m_float));
        mat_add(attn->dX, gradient);
    }

}

void destroy_attention_layer(AttentionLayer *attn)
{
    if (!attn) return;
    destroy_dense_layer(attn->q_proj);
    destroy_dense_layer(attn->k_proj);
    destroy_dense_layer(attn->v_proj);
    destroy_dense_layer(attn->o_proj);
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
    mat_destroy(attn->Q_b);
    mat_destroy(attn->K_b);
    mat_destroy(attn->V_b);
    mat_destroy(attn->O_b);
    mat_destroy(attn->dO_b);
    mat_destroy(attn->dQ_b);
    mat_destroy(attn->dK_b);
    mat_destroy(attn->dV_b);
    mat_destroy(attn->P_b);
    mat_destroy(attn->Q_h);
    mat_destroy(attn->K_h);
    mat_destroy(attn->V_h);
    mat_destroy(attn->O_h);
    mat_destroy(attn->dO_h);
    mat_destroy(attn->dQ_h);
    mat_destroy(attn->dK_h);
    mat_destroy(attn->dV_h);
    mat_destroy(attn->K_h_T);
    mat_destroy(attn->V_h_T);
    destroy_layernorm(attn->layer_norm);
    free(attn);

}