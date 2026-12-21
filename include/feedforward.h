#ifndef NEURC_FFN_U
#define NEURC_FFN_U
#include <string.h>
#include "layer.h"
#include "layernorm.h"
#include "matrix.h"

typedef struct 
{
  Activations activation;
  uint32_t embed_dim;
  uint32_t hidden_dim;
  uint32_t seq_len;
  uint32_t batch_size;
  LayerNorm *layer_norm;
  DenseLayer *fc1;
  DenseLayer *fc2;

  Matrix *dX;

} FFNLayer;



FFNLayer *create_ffn_layer(uint32_t embed_dim, uint32_t hidden_dim, uint32_t seq_len, Activations activation);
void ffn_resize_batch(FFNLayer *layer, uint32_t new_batch_size);
void ffn_forward(FFNLayer *layer, const Matrix *input, bool prediction);
void ffn_backward(FFNLayer *layer, Matrix *grad, bool skip_input_grad);
void destroy_ffn_layer(FFNLayer *layer);
#endif