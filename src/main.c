
#include "errors.h"
#include "utils.h"
#include "network.h"
#include "filesystem.h"
#include "dataloader.h"


#define EPOCHS  250000
#define LR 0.3
#define HIDDEN_LAYERS 10



int main()
{

    seed(0);
    // m_double inp_arr[8] = {
    //     0.0, 0.0,
    //     0.0, 1.0,
    //     1.0, 0.0,
    //     1.0, 1.0
    // };
    // m_double target_arr[4] = {
    //     0.0,
    //     1.0,
    //     1.0,
    //     0.0

    // };

    // Matrix *input = mat_create(4, 2, inp_arr);
    // Matrix *target = mat_create(4, 1, target_arr);


    Network *network = create_network();
    add_layer(network,(Shape){.input=2,  .output=10}, SIGMOID);
    add_layer(network,(Shape){.input=10, .output=1}, SIGMOID);
    set_batch_size(network, 8);

    DataLoader *dl = create_dataloader("examples/xor.csv");

    train(network, dl->train_x, dl->train_y, EPOCHS, LR);


  
    predict(network, dl->test_x);
    //save_model("data/xor", network);
    destroy_network(network);



    
   
    
    // Network *loaded_net = load_model("data/xor");
    // set_batch_size(loaded_net, 4);
    
    // printf("PreTrained\n");
    // predict(loaded_net, q);
    // destroy_network(loaded_net);
   
    


 
    return NEURC_OK;
}
