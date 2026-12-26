#include "loss.h"
#include <math.h>
#include <stdio.h>


m_float mean_square_error(Matrix *output, Matrix *target)
{
    assert_matrix_is_allocated(output);
    assert_matrix_is_allocated(target);


    m_float total_loss=0.0;
    for(uint32_t index=0; index < get_size(output);index++)
    {
        m_float dist = target->data[index] - output->data[index];
        total_loss +=(m_float) dist * dist;
    }
    return (m_float)total_loss/get_size(output);
}



void gradient_loss(Matrix *output, Matrix *target, Matrix *gradient)
{

    assert_matrix_is_allocated(output);
    assert_matrix_is_allocated(target);
    assert_matrix_is_allocated(gradient);
    assert_matrix_size(gradient, target->row_size, target->col_size);
    assert_matrix_size(output, target->row_size, target->col_size);
    m_float N = (m_float) get_size(target);
    for(uint32_t index=0; index < get_size(output);index++)
    {
        m_float dist =  output->data[index] - target->data[index];
        gradient->data[index] = (m_float) (2 / N) *dist;
    }

}


m_float softmax_cross_entropy(const Matrix *logit,  Matrix *gradient, const uint32_t *labels)
{
    m_float total_loss = 0;
    for (uint32_t row=0; row < logit->row_size; row++)
    {
        uint32_t base = row * logit->col_size;
        m_float max_row = 0;
        m_float sum = 0;
        for (uint32_t col=0; col<logit->col_size; col++)
        {
            m_float current = logit->data[base + col];
            if(col==0) max_row = current;

            if (current>max_row) max_row = current;
        }

        for (uint32_t col=0; col<logit->col_size; col++)
        {
            m_float exp = expf(logit->data[base + col] - max_row);
            gradient->data[base + col] = exp;
            sum += exp;
        }
        m_float inv = 1.0f / sum;
        uint32_t y = labels[row];

        for (uint32_t col=0; col<logit->col_size; col++)
        {
            gradient->data[base + col] *= inv;
        }

        gradient->data[base + y] -= 1.0f;
        total_loss += -(logit->data[base + y] - max_row) + logf(sum);
  
    }

    m_float inv_n = 1.0f / (m_float) logit->row_size;
    total_loss = total_loss *  inv_n;

    for (uint32_t i=0; i<get_size(gradient); i++)
    gradient->data[i] *= inv_n;

    return total_loss;

}