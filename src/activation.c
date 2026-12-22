#include <math.h>
#include <stddef.h>
#include "activation.h"


m_float sigmoid_func(m_float val)
{
    // 1 / (1 + e pow(-x))
    return (m_float) 1/(1 + expf(-val));
}
m_float relu_func(m_float val)
{
    if (val<0) return 0;
    return val;
}



m_float tanh_func(m_float val)
{
    // (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    return (m_float)tanhf(val);

}

m_float gelu_func(m_float val)
{
    // u        = sqrt(2.0 / PI) * (x + 0.044715 * x * x * x)
    // GELU(x)  = 0.5 * x * (1.0 + tanh(u))
    static const m_float SQRT_2_OVER_PI = 0.7978845608028654f;
    m_float x2 = val * val;
    m_float u = SQRT_2_OVER_PI * (val + 0.044715f * x2 * val);
    return (0.5f * val * (1.0f + tanh_func(u)));
}

m_float linear_func(m_float val)
{
    return val;
}

m_float derive_linear(m_float val)
{
    (void)val;
    return 1.0;
}

m_float derive_sigmoid_func(m_float val)
{
    m_float s = sigmoid_func(val); 
    return s * (1.0f - s);

}
m_float derive_tanh_func(m_float val)
{
    m_float t = tanh_func(val);
    return 1.0f - (t * t);
}

m_float derive_relu_func(m_float val)
{
    if (val<0) return 0;
    return 1;
}

m_float derive_gelu_func(m_float val)
{
    // u        = sqrt(2.0 / PI) * (x + 0.044715 * x * x * x)
    // u'(x)    = sqrt(2.0 / PI) * (1.0 + 0.134145 * x * x)
    // GELU'(x) = 0.5 * (1.0 + tanh(u)) + 0.5 * x * (1.0 - tanh(u) * tanh(u)) * u'(x)
    static const m_float SQRT_2_OVER_PI = 0.7978845608028654f;
    m_float x2 = val * val;
    m_float u = SQRT_2_OVER_PI * (val + 0.044715f * x2 * val);
    m_float t = tanh_func(u);
    m_float dU = SQRT_2_OVER_PI * (1.0f + 0.134145f * x2);
    return 0.5f * (1.0f + t) + 0.5f * val * (1.0f - t * t) * dU;

}

void softmax_func(Matrix *m)
{
    
    for (uint32_t row=0; row< m->row_size; row++)
    {
        m_float sum_of_row = 0.0;
        uint32_t base  = row * m->col_size;
        m_float max_row = m->data[base];
        for (uint32_t col=0; col< m->col_size; col++)
        {
            m_float element = m->data[base+col];
            if (element > max_row) max_row = element;
        }   

        for (uint32_t col=0; col< m->col_size; col++)
        {
            m_float element = m->data[base+col];
            m_float e = expf(element - max_row);
            m->data[base+col] = e;
            sum_of_row += m->data[base+col];
        }  
        
        m_float inv = 1.0f / sum_of_row;
        for (uint32_t col=0; col< m->col_size; col++)
        {
            m_float element = m->data[base+col];
            m->data[base+col] = element * inv;
        } 
    }
}

void softmax_rows_backward(const Matrix *P, const Matrix *dP, Matrix *dS)
{
    assert_matrix_is_allocated(P);
    assert_matrix_is_allocated(dP);
    assert_matrix_is_allocated(dS);

    const uint32_t rows = P->row_size;
    const uint32_t cols = P->col_size;

    for (uint32_t row = 0; row < rows; row++)
    {
        const uint32_t base = row * cols;
        const m_float *p_row  = P->data  + base;
        const m_float *dp_row = dP->data + base;
        m_float *ds_row       = dS->data + base;

        m_float sum_of_dot = 0.0f;
        for (uint32_t col = 0; col < cols; col++)
        {
            sum_of_dot += dp_row[col] * p_row[col];
        }

        for (uint32_t col = 0; col < cols; col++)
        {
            ds_row[col] = p_row[col] * (dp_row[col] - sum_of_dot);
        }
    }
}