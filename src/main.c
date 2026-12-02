
#include "errors.h"
#include "utils.h"
#include "network.h"
#include "filesystem.h"
#include "dataloader.h"
#include "dashboard.h"
#include "normalization.h"


#define EPOCHS  5
#define LR 0.1




int main()
{

    seed(0);

    /* Train mnist model*/

    // Network *network = create_network();
    // add_layer(network,(Shape){.input=784,  .output=64}, SIGMOID);
    // add_layer(network,(Shape){.input=64,  .output=16}, SIGMOID);
    // add_layer(network,(Shape){.input=16, .output=10}, SOFTMAX);
    // set_batch_size(network, 32);

    // m_double x_scale = 1.0 / 255.0;
    
    // bool onehot = true;
    // uint32_t number_of_classes = 10; // mnist result range
    // DataLoader *dl = create_dataloader("examples/mnist/mnist_train.csv", 1, onehot, number_of_classes, x_scale);

    // train(network, dl->train_x, dl->train_y, EPOCHS, LR);


  
    //Matrix * pred = predict(network, dl->test_x);
    //mat_print_limit(pred, 0);

    

    //m_double loss = evaluate_mse(network, dl->test_x, dl->test_y);
    //printf("Test Loss: %f\n", loss);
    //m_double acc = evaluate_accuracy(network, dl->test_x, dl->test_y, 0.5);
    //m_double acc_argmax = evaluate_accuracy_argmax(network, dl->test_x, dl->test_y);
    //printf("Test Accuracy -  Mean: %f  Arg Max: %f\n", acc, acc_argmax);
    //mat_print_limit(pred, 3);

    //save_model("data/mnist", network);
    //destroy_dataloader(dl);
    //destroy_network(network); 



    /* Load mnist model*/

    

    NormalizerFunc norm = {
        .normalization_type = M_DOUBLE,
        .func_str = string_to_double
    };
    Dataset *ds = load_from_csv("examples/mnist/test.csv", true, ',', norm);
    uint32_t x_col_size = ds->matrix->col_size - 1; // 784
    Matrix *single_x = mat_create(ds->matrix->row_size, x_col_size, NULL);
    mat_slice_cols(ds->matrix, single_x, 1, x_col_size);

   
    mat_multiply_scalar(single_x, 1.0 / 255.0);


    Network *network = load_model("data/xor");
    set_batch_size(network, 1); 
    
    
    
    printf("PreTrained\n");
    Matrix *pred = predict(network, single_x);
    mat_print_limit(pred, 0);

    
    
    destroy_network(network);
   
    


 
    return NEURC_OK;
}
