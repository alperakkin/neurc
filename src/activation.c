#include <math.h>
#include <stddef.h>
#include "activation.h"


m_float sigmoid_func(m_float val)
{
    // 1 / (1 + e pow(-x))
    return (m_float) 1/(1 + exp(-val));
}
m_float relu_func(m_float val)
{
    if (val<0) return 0;
    return val;
}

m_float tanh_func(m_float val)
{
    // (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    return (m_float)tanh(val);

}

m_float linear_func(m_float val)
{
    return val;
}

m_float derive_linear(m_float val)
{
    return 1.0;
}

m_float derive_sigmoid_func(m_float val)
{
    return (m_float) sigmoid_func(val) * (1-sigmoid_func(val));
}
m_float derive_tanh_func(m_float val)
{
 return (m_float) 1 - (tanh_func(val) * tanh_func(val));
}

m_float derive_relu_func(m_float val)
{
    if (val<0) return 0;
    return 1;
}

void softmax_func(Matrix *m)
{
    for (uint32_t row=0; row< m->row_size; row++)
    {
        m_float sum_of_row = 0.0;
        m_float max_row = get_element(m,row,0);
        for (uint32_t col=0; col< m->col_size; col++)
        {
            m_float element = get_element(m, row, col);
            if (element > max_row) max_row = element;
        }   

        for (uint32_t col=0; col< m->col_size; col++)
        {
            m_float element = get_element(m, row, col);
            set_element(exp(element - max_row), m, row, col);
            sum_of_row += get_element(m, row, col);
        }  
        
        for (uint32_t col=0; col< m->col_size; col++)
        {
            m_float element = get_element(m, row, col);
            set_element(element/sum_of_row, m, row, col);
            
        } 
    }
}