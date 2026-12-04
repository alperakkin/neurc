#include "optimizer.h"
#include "errors.h"



void sgd_and_momentum_optimization(const Optimizer *opt, Layer *layer)
{

    m_float scaled_lr = opt->learning_rate / (m_float)layer->batch_size;

    mat_multiply_scalar(layer->vW, opt->beta);
    mat_add(layer->vW, layer->dW);
    const uint32_t wsize = get_size(layer->vW);
    for (uint32_t i=0; i< wsize; i++) layer->weights->data[i] -= scaled_lr * layer->vW->data[i];
    
    
    mat_multiply_scalar(layer->vB, opt->beta);
    mat_add(layer->vB, layer->dB);
    const uint32_t bsize = get_size(layer->vB);
    
    for (uint32_t i=0; i< bsize; i++) layer->bias->data[i] -= scaled_lr * layer->vB->data[i];

}


void optimizer_step(const Optimizer *opt, Layer *layer)
{
    switch (opt->type)
    {
    case OPT_SGD:
    case OPT_MOMENTUM:
        sgd_and_momentum_optimization(opt, layer);
        break;
    
    default:
        panic("Undefined Optimizer", NEURC_INCORRECT_ARGS);
    }

}