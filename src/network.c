#include <stdlib.h>
#include <stdio.h>
#include <stdbool.h>
#include "network.h"
#include "layer.h"
#include "loss.h"
#include "dashboard.h"
#include "errors.h"
#include "optimizer.h"
#define _POSIX_C_SOURCE 199309L
#include <time.h>

Network *create_network()
{
    Network *network = calloc(1, sizeof(Network));
    if (!network) return NULL;

    network->batch_size = 0;
    network->length = 0;
    network->epoch_size = 0;
    network->layers = NULL;
    network->optimizer = NULL;
    network->needs_input_grad = false;

    return network;
}

void set_batch_size(Network *network, uint32_t batch_size)
{   
    if (network->length == 0) panic("Add layers before setting batch size", NEURC_ALLOC_ERROR);
    
    network->batch_size = batch_size; 
    for (uint32_t index = 0; index < network->length; index++)
    {
        layer_resize_batch(network->layers[index], batch_size);
    }
}

void add_layer(Network *network, Shape shape, Activations activation)
{
    if (!network) return;

    if (network->length > 0 && network->layers[network->length - 1]->output_count != shape.input)
        panic("Current Layer Input does not match with Previous Layer Output", NEURC_INCORRECT_SHAPE);
  
    Layer **tmp = realloc(network->layers, (network->length + 1) * sizeof(Layer *));
    if (!tmp) return; 

    network->layers = tmp;

    network->layers[network->length] = create_layer(
        shape.input,
        shape.output,
        activation
    );

    assert_created_layer(network->layers[network->length]);
    network->length++;
}

void destroy_network(Network *network)
{
    if (!network) return;

    for (uint32_t i = 0; i < network->length; i++) {
        destroy_layer(network->layers[i]);
    }

    if(network->layers) free(network->layers);
    if(network->optimizer) free(network->optimizer);
    free(network);
}



void network_forward(Network *network, Matrix *input)
{
    if (network->layers[0]->batch_size != input->row_size) {
        for (uint32_t index = 0; index < network->length; index++) {
            layer_resize_batch(network->layers[index], input->row_size);
        }
    }

    for (uint32_t index = 0; index < network->length; index++)
    {
        if (index == 0) 
            forward(network->layers[index], input, FORWARD_TRANING);
        else
            forward(network->layers[index], network->layers[index - 1]->post_activation, FORWARD_TRANING);
    }

}

void network_backward(Network *network, Matrix *gradient)
{
    for (uint32_t index = network->length; index-- > 0; )
    {
        bool skip_input_grad = (index == 0 && !network->needs_input_grad);
        if (index == network->length - 1) 
            backward(network->layers[index], gradient, skip_input_grad);
        else
            backward(network->layers[index], network->layers[index + 1]->dX, skip_input_grad);


    }

}

void network_step(Network *network)
{
    if (network->optimizer->type == OPT_ADAM) {
        network->optimizer->t++;
    }

    for (uint32_t index = network->length; index-- > 0; )
        optimizer_step(network->optimizer, network->layers[index]);

}
Matrix *network_output(Network *network)
{
    if (!network || network->length == 0) panic("network_output", NEURC_ALLOC_ERROR);
    return network->layers[network->length - 1]->post_activation;
}

void train(Network *network, Matrix *input, Matrix *target, uint32_t epoch_size)
{
    if (!network || !input || !target) panic("Train", NEURC_ALLOC_ERROR);
    if (input->row_size != target->row_size) panic("Train Input/Target Row Mismatch", NEURC_INCORRECT_SHAPE);

    uint32_t total_samples = input->row_size;
    
    uint32_t configured_batch = network->batch_size;
    if (configured_batch == 0 || configured_batch > total_samples) {
        configured_batch = total_samples;
        set_batch_size(network, configured_batch);
    }

    network->epoch_size = epoch_size;

    
    Matrix *full_batch_x  = mat_create(configured_batch, input->col_size, NULL);
    Matrix *full_batch_y  = mat_create(configured_batch, target->col_size, NULL);
    Matrix *full_gradient = mat_create(configured_batch, target->col_size, NULL);

    struct timespec start_time, current_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    for (uint32_t epoch = 0; epoch < epoch_size; epoch++)
    {
        m_float epoch_loss = 0.0;
        uint32_t batch_count = 0;

        for (uint32_t start = 0; start < total_samples; start += configured_batch)
        {
            uint32_t current_batch = (start + configured_batch <= total_samples)
                                     ? configured_batch
                                     : (total_samples - start);

            bool is_partial_batch = (current_batch != configured_batch);

            
  
            Matrix *batch_x  = is_partial_batch ? mat_create(current_batch, input->col_size, NULL)  : full_batch_x;
            Matrix *batch_y  = is_partial_batch ? mat_create(current_batch, target->col_size, NULL) : full_batch_y;
            Matrix *gradient = is_partial_batch ? mat_create(current_batch, target->col_size, NULL) : full_gradient;

            mat_slice_rows(input, batch_x, start, current_batch);
            mat_slice_rows(target, batch_y, start, current_batch);

            
            network_forward(network, batch_x);

            gradient_loss(network->layers[network->length - 1]->post_activation, batch_y, gradient);
            m_float batch_loss = mean_square_error(network->layers[network->length - 1]->post_activation, batch_y);
            epoch_loss += batch_loss;
            batch_count++;

            network_backward(network, gradient);
            network_step(network);

            
            if (is_partial_batch) {
                mat_destroy(gradient);
                mat_destroy(batch_x);
                mat_destroy(batch_y);
            }
        }

        network->batch_size = configured_batch;
        network->loss = epoch_loss / (m_float)batch_count;
        clock_gettime(CLOCK_MONOTONIC, &current_time);
        double elapsed_seconds = (current_time.tv_sec - start_time.tv_sec) +
                                 (current_time.tv_nsec - start_time.tv_nsec) / 1e9;
        
        print_layer(network->layers[network->length - 1], network->optimizer, epoch, epoch_size, network->loss, elapsed_seconds, false);
    }

    
    mat_destroy(full_gradient);
    mat_destroy(full_batch_x);
    mat_destroy(full_batch_y);

    printf("\033[?25h");
}
Matrix *predict(Network *network, const Matrix *input)
{
    if (network == NULL || network->length == 0)
        panic("Predict: network has no layers", NEURC_ALLOC_ERROR);
    assert_matrix_is_allocated(input);

    for (uint32_t index = 0; index < network->length; index++)
    {
        if (index == 0)
            forward(network->layers[index], input, FORWARD_PREDICT);
        else
            forward(network->layers[index], network->layers[index - 1]->post_activation, FORWARD_PREDICT);
    }

    Matrix *output = network->layers[network->length - 1]->post_activation;

    if (output->row_size != input->row_size)
        panic("Predict: output rows do not match input rows", NEURC_INCORRECT_SHAPE);

    return output;
}

m_float evaluate_mse(Network *network, const Matrix *x, const Matrix *y)
{


    Matrix *pred = predict(network, x);
    assert_matrixes_have_identical_shape(pred, y);
    m_float sum_of = 0;
    for(uint32_t i=0; i< pred->row_size; i++)
    {
        for(uint32_t j=0; j< pred->col_size; j++)
        {
            m_float diff = get_element(pred, i, j) - get_element(y, i, j);
            sum_of += diff * diff;
        }
    }
    return sum_of / get_size(y);

}

m_float evaluate_accuracy(Network *network, const Matrix *x, const Matrix *y,m_float threshold)
{
    Matrix *pred = predict(network, x);
    assert_matrixes_have_identical_shape(pred, y);
    uint32_t correct = 0;

    for (uint32_t i = 0; i < pred->row_size; i++)
    {
        m_float p = get_element(pred, i, 0);
        m_float t = get_element(y, i, 0);

        uint32_t pred_class = (p >= threshold) ? 1 : 0;
        uint32_t true_class = (t >= threshold) ? 1 : 0;

        if (pred_class == true_class)
            correct++;
    }

    return (m_float)correct / (m_float)pred->row_size;

}

uint32_t argmax_row(const Matrix *m, uint32_t row)
{
    uint32_t best = 0;
    m_float best_val = get_element(m, row, 0);
    for (uint32_t c = 1; c < m->col_size; c++)
    {
        m_float v = get_element(m, row, c);
        if (v > best_val) { best_val = v; best = c; }
    }
    return best;
}

m_float evaluate_accuracy_argmax(Network *network, const Matrix *x, const Matrix *y)
{
    Matrix *pred = predict(network, x);
    assert_matrixes_have_identical_shape(pred, y);

    uint32_t correct = 0;
    for (uint32_t i = 0; i < pred->row_size; i++)
    {
        if (argmax_row(pred, i) == argmax_row(y, i))
            correct++;
    }
    return (m_float)correct / (m_float)pred->row_size;
}

void set_optimizer(Network *network, Optimizer *opt)
{
    if (!network->optimizer) network->optimizer = malloc(sizeof(Optimizer));
    *network->optimizer = *opt;   
}