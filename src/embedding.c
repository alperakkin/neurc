#include "embedding.h"
#include "optimizer.h"
#include "errors.h"
#include <string.h>



Embedding *create_embedding(uint32_t vocab_size, uint32_t dim, uint32_t context_len)
{
    if (vocab_size==0 || dim == 0) panic("Vocabulary Size and Dim should be above zero", NEURC_INCORRECT_ARGS);

    Embedding *embed = calloc(1, sizeof(Embedding));
    if(!embed) panic("Embedding could not be created", NEURC_ALLOC_ERROR);
    if(context_len == 0) panic("Context length parameter not defined!", NEURC_INCORRECT_ARGS);
    embed->dim = dim;
    embed->vocab_size = vocab_size;
    embed->context_len = context_len;

    embed->table = mat_create(vocab_size, dim, NULL);
    embed->dTable = mat_create(vocab_size, dim, NULL);
    embed->mTable = mat_create(vocab_size, dim, NULL);
    embed->vTable = mat_create(vocab_size, dim, NULL);

    embed->pos_table = mat_create(context_len, dim, NULL);
    embed->dPos_table = mat_create(context_len, dim, NULL);
    embed->mPos_table = mat_create(context_len, dim, NULL);
    embed->vPos_table = mat_create(context_len, dim, NULL);
    embed->output = NULL;

    random_fill(embed->table,-0.1f, 0.1f);
    random_fill(embed->pos_table,-0.1f, 0.1f);


    embed->ids = NULL;
    embed->id_count=0;
    embed->id_capacity=0;

    return embed;
}


void destroy_embedding(Embedding *embed)
{

   if(!embed) return;
   mat_destroy(embed->table);
   mat_destroy(embed->mTable);
   mat_destroy(embed->vTable);
   mat_destroy(embed->dTable);
   mat_destroy(embed->output);
   if(embed->ids) free(embed->ids);
   mat_destroy(embed->pos_table);
   mat_destroy(embed->dPos_table);
   mat_destroy(embed->mPos_table);
   mat_destroy(embed->vPos_table);
   free(embed);
}


Matrix *embedding_forward(Embedding *embed, const uint32_t *ids, uint32_t batch_size, uint32_t context_len)
{
    if(!embed) panic("Embedding could not be initialized", NEURC_ALLOC_ERROR);
    if(!ids) panic("ID's not set", NEURC_ALLOC_ERROR);
    if(context_len > embed->context_len) panic("Context length can not be higher than embedding context length", NEURC_INCORRECT_ARGS);
    uint32_t count  = batch_size * context_len;

    if(count == 0) panic("Count should be greater than 0", NEURC_INCORRECT_ARGS);

    for(uint32_t i=0; i<count; i++)
        if(ids[i] >= embed->vocab_size) panic("ID's must be matched with vocabulary size", NEURC_INCORRECT_SIZE);
    
    if (count > embed->id_capacity)
    {
        embed->ids = realloc(embed->ids, count * sizeof(uint32_t));

        embed->id_capacity = count;
    }
    memcpy(embed->ids, ids, count * sizeof(uint32_t));
    embed->id_count = count;
    uint32_t out_cols = context_len * embed->dim;
    
    if(embed->output == NULL || (embed->output->row_size != count || embed->output->col_size != embed->dim))
    {
        if(embed->output) mat_destroy(embed->output);

        embed->output = mat_create(count, embed->dim, NULL);
    }
    mat_gather_embed(embed->table, embed->output, ids, count);

    for(uint32_t row=0; row<count; row++)
    {
        uint32_t pos = row % context_len;
        for(uint32_t d = 0; d<embed->dim; d++)
            embed->output->data[row * embed->dim + d] += embed->pos_table->data[pos * embed->dim + d];
        
    }
    
    return embed->output;
}
void embedding_backward(Embedding *embed, const Matrix *dOut)
{
    if(!embed) panic("Embedding could not be initialized", NEURC_ALLOC_ERROR);
    if(!dOut) panic("dOut not initialized", NEURC_ALLOC_ERROR);
    if(dOut->row_size * dOut->col_size != embed->id_count * embed->dim)panic("Incorrect embedding shape", NEURC_INCORRECT_SHAPE);
   for (uint32_t i=0; i<embed->id_count;i++)
   {
        uint32_t token_id = embed->ids[i];
        uint32_t pos = i % embed->context_len;

        for (uint32_t d=0; d<embed->dim; d++)
        {
            embed->dTable->data[token_id * embed->dim + d] +=  dOut->data[i * embed->dim + d];
            embed->dPos_table->data[pos * embed->dim + d] +=  dOut->data[i * embed->dim + d];
        }
    }
    

}
void embedding_step(Embedding *embed, const Optimizer *opt, uint32_t batch_size)
{
    if(!embed) panic("Embedding could not be initialized", NEURC_ALLOC_ERROR);
    m_float beta1_corr, beta2_corr;
    adam_corrections(opt, &beta1_corr, &beta2_corr);
    update_matrix_adam(embed->table, embed->dTable, embed->mTable, embed->vTable, opt, batch_size, beta1_corr, beta2_corr);  
    update_matrix_adam(embed->pos_table, embed->dPos_table, embed->mPos_table, embed->vPos_table, opt, batch_size, beta1_corr, beta2_corr);  
    
    memset(embed->dTable->data, 0, embed->vocab_size * embed->dim * sizeof(m_float)); 
    memset(embed->dPos_table->data, 0, embed->context_len * embed->dim * sizeof(m_float)); 
}
