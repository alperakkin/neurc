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

void print_loss(m_float loss)
{
    printf("------------------------------------------------------------\n");
    printf("\nLoss: %f\n", loss);
    printf("------------------------------------------------------------\n");
}