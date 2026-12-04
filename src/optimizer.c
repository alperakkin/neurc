#include <math.h>
#include <strings.h>
#include "optimizer.h"
#include "errors.h"

OptimizerType parse_optimizer(const char* str)
{
    if (!str || str[0] == '\0') {
        panic("Error: Empty optimizer string", NEURC_INCORRECT_ARGS);
    }

    if (strcasecmp(str, "sgd") == 0) {
        return OPT_SGD;
    } 
    else if (strcasecmp(str, "momentum") == 0) {
        return OPT_MOMENTUM;
    } 
    else if (strcasecmp(str, "adam") == 0) {
        return OPT_ADAM;
    }
    panic("Undefined Optimizer Type", NEURC_ALLOC_ERROR);
    return OPT_ADAM; // unreachable
}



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


static void update_matrix_adam(Matrix *param, const Matrix *grad, Matrix *m, Matrix *v,
                               const Optimizer *opt, uint32_t batch_size,
                               m_float beta1_corr, m_float beta2_corr) {
    uint32_t total = param->row_size * param->col_size;
    m_float inv_batch = 1.0 / (m_float)batch_size;

    for (uint32_t i = 0; i < total; i++) {
        
        m_float g = grad->data[i] * inv_batch;

        m->data[i] = opt->beta * m->data[i] + (1.0 - opt->beta) * g;
        v->data[i] = opt->beta2 * v->data[i] + (1.0 - opt->beta2) * (g * g);

        m_float m_hat = m->data[i] / beta1_corr;
        m_float v_hat = v->data[i] / beta2_corr;

        param->data[i] -= opt->learning_rate * m_hat / (sqrt(v_hat) + opt->epsilon);
    }
}

void adam_optimization(const Optimizer *opt, Layer *layer) {
    m_float beta1_corr = 1.0 - pow(opt->beta, (m_float)opt->t);
    m_float beta2_corr = 1.0 - pow(opt->beta2, (m_float)opt->t);

    update_matrix_adam(layer->weights, layer->dW, layer->mW, layer->vW,
                       opt, layer->batch_size, beta1_corr, beta2_corr);
    update_matrix_adam(layer->bias, layer->dB, layer->mB, layer->vB,
                       opt, layer->batch_size, beta1_corr, beta2_corr);
}

void optimizer_step(const Optimizer *opt, Layer *layer)
{
    switch (opt->type)
    {
    case OPT_SGD:
    case OPT_MOMENTUM:
        sgd_and_momentum_optimization(opt, layer);
        break;
    case OPT_ADAM:
        adam_optimization(opt, layer); 
        break;
    default:
        panic("Undefined Optimizer", NEURC_INCORRECT_ARGS);
    }
}