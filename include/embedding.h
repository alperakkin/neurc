#ifndef NEURC_EMBEDDING_H

#define NEURC_EMBEDDING_H


#include <stdlib.h>
#include "matrix.h"
#include "optimizer.h"



typedef struct 
{
   uint32_t vocab_size;
   uint32_t dim;
   Matrix *table;
   Matrix *dTable;
   Matrix *mTable;
   Matrix *vTable;
   uint32_t *ids;
   uint32_t id_count;
   uint32_t id_capacity;
   // Positional embedding params
   uint32_t context_len;
   Matrix *pos_table;
   Matrix *dPos_table;
   Matrix *mPos_table;
   Matrix *vPos_table;

   // Output
   Matrix *output;

} Embedding;


Embedding *create_embedding(uint32_t vocab_size, uint32_t dim, uint32_t context_len);
void destroy_embedding(Embedding *embed);

Matrix *embedding_forward(Embedding *embed, const uint32_t *ids, uint32_t batch_size, uint32_t context_len);
void embedding_backward(Embedding *embed, const Matrix *dOut);
void embedding_step(Embedding *embed, const Optimizer *opt, uint32_t batch_size);

#endif