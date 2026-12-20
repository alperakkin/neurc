#include "layernorm.h"
#include <stdlib.h>
#include <math.h>
#include "errors.h"


LayerNorm *create_layernorm(uint32_t dim, m_float epsilon)
{
    LayerNorm *layer_norm = calloc(1, sizeof(LayerNorm));
    layer_norm->dim = dim;
    layer_norm->epsilon = epsilon;
    layer_norm->gamma = mat_create(1, dim, NULL);
    layer_norm->beta = mat_create(1, dim, NULL);

    fill(layer_norm->gamma, 1.0f);
    fill(layer_norm->beta, 0.0f);

    layer_norm->dGamma = mat_create(1, dim, NULL);
    layer_norm->dBeta = mat_create(1, dim, NULL);
    layer_norm->vGamma = mat_create(1, dim, NULL);
    layer_norm->vBeta = mat_create(1, dim, NULL);
    layer_norm->mGamma = mat_create(1, dim, NULL);
    layer_norm->mBeta = mat_create(1, dim, NULL);

    layer_norm->dX = NULL;
    layer_norm->inv_std = NULL;
    layer_norm->norm_out = NULL;
    layer_norm->output = NULL;

    return layer_norm;
}


void destroy_layernorm(LayerNorm *layer_norm)
{
    if(!layer_norm) return;
    mat_destroy(layer_norm->gamma);
    mat_destroy(layer_norm->beta);
    mat_destroy(layer_norm->dGamma);
    mat_destroy(layer_norm->dBeta);
    mat_destroy(layer_norm->vGamma);
    mat_destroy(layer_norm->vBeta);
    mat_destroy(layer_norm->mGamma);
    mat_destroy(layer_norm->mBeta);
    mat_destroy(layer_norm->dX);
    mat_destroy(layer_norm->inv_std);
    mat_destroy(layer_norm->norm_out);
    mat_destroy(layer_norm->output);

}




void layernorm_forward(LayerNorm *layer_norm, const Matrix *input)
{
    if (input->col_size != layer_norm->dim) panic("Input layer colons and dimensions must be equal", NEURC_INCORRECT_SIZE);
    if(layer_norm->output == NULL || layer_norm->output->row_size != input->row_size)
    {
        mat_destroy(layer_norm->inv_std);
        mat_destroy(layer_norm->norm_out);
        mat_destroy(layer_norm->output);
        mat_destroy(layer_norm->dX);
        layer_norm->inv_std = mat_create(input->row_size, 1, NULL);
        layer_norm->output = mat_create(input->row_size, layer_norm->dim,NULL);
        layer_norm->norm_out = mat_create(input->row_size, layer_norm->dim, NULL);
        layer_norm->dX = mat_create(input->row_size, layer_norm->dim, NULL);

    }


    for (uint32_t row=0; row<input->row_size; row++)
    {
        m_float avg = 0.0f;
        for(uint32_t d=0; d<layer_norm->dim; d++) 
        {
            avg += input->data[row * layer_norm->dim + d];
        }
        avg = avg / (m_float) layer_norm->dim;
        
        m_float avg_var = 0.0f;
        for(uint32_t d=0; d<layer_norm->dim; d++) 
        {
            m_float var = powf(input->data[row * layer_norm->dim + d] - avg, 2);
            avg_var += var;
        }

        avg_var = avg_var / (m_float) layer_norm->dim;

        m_float inv_std =  1 / (m_float) sqrtf(avg_var + layer_norm->epsilon);
        layer_norm->inv_std->data[row] = inv_std;
    
        for(uint32_t d=0; d<layer_norm->dim; d++) 
        {
            m_float norm_out = (input->data[row * layer_norm->dim + d] - avg) * inv_std;
            layer_norm->norm_out->data[row * layer_norm->dim + d] = norm_out;
            layer_norm->output->data[row*layer_norm->dim +d] = layer_norm->gamma->data[d] * norm_out + layer_norm->beta->data[d];
        }

  
   
    }
}

void layernorm_backward(LayerNorm *layer_norm, Matrix *dOut)
{
    if(dOut->row_size != layer_norm->output->row_size || dOut->col_size != layer_norm->dim) panic("Layer normalization backward fails", NEURC_INCORRECT_SIZE);

    for (uint32_t row=0; row<dOut->row_size; row++)
    {
        m_float sum_dx_hat = 0.0f;
        m_float sum_dx_hat_xhat = 0.0f;
        for(uint32_t d=0; d<layer_norm->dim; d++) 
        {
            layer_norm->dBeta->data[d] += dOut->data[row*layer_norm->dim + d];
            layer_norm->dGamma->data[d] += dOut->data[row*layer_norm->dim + d] * layer_norm->norm_out->data[row*layer_norm->dim + d];
            m_float dx_hat = dOut->data[row*layer_norm->dim + d] * layer_norm->gamma->data[d];
            sum_dx_hat += dx_hat;
            sum_dx_hat_xhat += dx_hat * layer_norm->norm_out->data[row*layer_norm->dim + d];
        }
        for(uint32_t d=0; d<layer_norm->dim; d++) 
        {
            m_float dx_hat = dOut->data[row*layer_norm->dim + d] * layer_norm->gamma->data[d];
            
            layer_norm->dX->data[row*layer_norm->dim + d] =\
            (layer_norm->inv_std->data[row] / (m_float)layer_norm->dim) *\ 
            (layer_norm->dim * dx_hat - sum_dx_hat - layer_norm->norm_out->data[row*layer_norm->dim + d]*sum_dx_hat_xhat);

        }
    }
}


void layernorm_step(LayerNorm *layer_norm, const Optimizer *opt, uint32_t batch_size)
{
    if(!layer_norm) panic("Layer normalization could not be initialized", NEURC_ALLOC_ERROR);
    m_float beta1_corr, beta2_corr;
    adam_corrections(opt, &beta1_corr, &beta2_corr);
    update_matrix_adam(layer_norm->gamma, layer_norm->dGamma, layer_norm->mGamma, layer_norm->vGamma, opt, batch_size, beta1_corr, beta2_corr);  
    update_matrix_adam(layer_norm->beta, layer_norm->dBeta, layer_norm->mBeta, layer_norm->vBeta, opt, batch_size, beta1_corr, beta2_corr);  
    
    
    memset(layer_norm->dGamma->data, 0, layer_norm->dGamma->col_size * layer_norm->dGamma->row_size * sizeof(m_float)); 
    memset(layer_norm->dBeta->data, 0, layer_norm->dBeta->col_size * layer_norm->dBeta->row_size * sizeof(m_float)); 
}
