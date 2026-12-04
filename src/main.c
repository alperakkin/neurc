#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "errors.h"
#include "utils.h"
#include "network.h"
#include "filesystem.h"
#include "dataloader.h"
#include "dashboard.h"
#include "normalization.h"
#include "optimizer.h"

#define DEFAULT_EPOCHS 1000
#define DEFAULT_LR 0.05


void print_usage(const char *prog_name) {
    printf("Usage:\n");
    printf("  %s --train <modarvel_save_path> <train_csv_file> [epochs] [learning_rate] [optimizer]\n", prog_name);
    printf("  %s --predict <model_path> <csv_file>\n", prog_name);
    printf("\nExamples:\n");
    printf("  %s --train data/mnist examples/mnist/mnist_train.csv\n", prog_name);
    printf("  %s --train data/mnist examples/mnist/mnist_train.csv 1000 0.05\n", prog_name);
    printf("  %s --train data/mnist examples/mnist/mnist_train.csv 1000 0.05 ADAM\n", prog_name);
    printf("  %s --predict data/mnist examples/mnist/test.csv\n", prog_name);
}

void run_train(const char *model_path, const char *train_csv_path, uint32_t epochs, m_float lr, OptimizerType opt_type) {
    printf("Training started (Dataset: %s, Epochs: %u, Learning Rate: %f)...\n", train_csv_path, epochs, lr);

    Network *network = create_network();
    add_layer(network, (Shape){.input = 784, .output = 64}, RELU);
    add_layer(network, (Shape){.input = 64, .output = 10}, SOFTMAX);
    set_batch_size(network, 64);
    Optimizer *opt = malloc(sizeof(Optimizer));
    opt->beta = .9;
    opt->beta2 = .999;
    opt->t = 0;
    opt->learning_rate = lr;
    opt->epsilon= 1e-8;
    opt->type = opt_type;

    set_optimizer(network, opt);

    m_float x_scale = 1.0 / 255.0;
    bool onehot = true;
    uint32_t number_of_classes = 10; // MNIST classes (0-9)

    DataLoader *dl = create_dataloader(train_csv_path, 0, onehot, number_of_classes, x_scale);
    if (!dl) {
        fprintf(stderr, "Error: Could not load training dataset: %s\n", train_csv_path);
        destroy_network(network);
        exit(1);
    }

    train(network, dl->train_x, dl->train_y, epochs);


    m_float loss = evaluate_mse(network, dl->test_x, dl->test_y);
    printf("Test Loss: %f\n", loss);

    m_float acc = evaluate_accuracy(network, dl->test_x, dl->test_y, 0.5);
    m_float acc_argmax = evaluate_accuracy_argmax(network, dl->test_x, dl->test_y);
    printf("Test Accuracy - Mean: %f  Arg Max: %f\n", acc, acc_argmax);

    save_model(model_path, network);
    printf("Model saved to: %s\n", model_path);

    destroy_dataloader(dl);
    destroy_network(network);
}

void run_predict(const char *model_path, const char *csv_path) {
    printf("Loading model from %s and predicting on %s...\n", model_path, csv_path);

    NormalizerFunc norm = {
        .normalization_type = M_FLOAT,
        .func_str = string_to_m_float
    };

    Dataset *ds = load_from_csv(csv_path, true, ',', norm);
    if (!ds) {
        fprintf(stderr, "Error: Could not load CSV file: %s\n", csv_path);
        exit(1);
    }

    uint32_t x_col_size = ds->matrix->col_size - 1; // 784
    Matrix *single_x = mat_create(ds->matrix->row_size, x_col_size, NULL);
    mat_slice_cols(ds->matrix, single_x, 1, x_col_size);
    mat_multiply_scalar(single_x, 1.0 / 255.0);

    Network *network = load_model(model_path);
    if (!network) {
        fprintf(stderr, "Error: Could not load model: %s\n", model_path);
        exit(1);
    }
    set_batch_size(network, 64);

    printf("PreTrained Predictions:\n");
    Matrix *pred = predict(network, single_x);
    mat_print_limit(pred, 0);

    m_float max = get_element(pred, 0, 0);
    int max_index = 0;
    for (uint32_t i = 1; i < pred->col_size; i++) {
        m_float curr = get_element(pred, 0, i);
        if (curr > max) {
            max_index = (int)i;
            max = curr;
        }
    }

    printf("The selected number is %d\n", max_index);

    mat_destroy(single_x);
    destroy_network(network);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        print_usage(argv[0]);
        return NEURC_INCORRECT_ARGS;
    }

    seed(0);

    if (strcmp(argv[1], "--train") == 0) {
        if (argc != 4 && argc != 7) {
            print_usage(argv[0]);
            return NEURC_INCORRECT_ARGS;
        }

        uint32_t epochs = DEFAULT_EPOCHS;
        m_float lr = DEFAULT_LR;
        OptimizerType opt_type = OPT_ADAM;

        if (argc == 7) {

            char *endptr_epoch = NULL;
            long parsed_epochs = strtol(argv[4], &endptr_epoch, 10);
            if (argv[4][0] == '\0' || *endptr_epoch != '\0' || parsed_epochs <= 0) 
                panic("Error: Invalid epochs value", NEURC_INCORRECT_ARGS);

            char *endptr_lr = NULL;
            double parsed_lr = strtod(argv[5], &endptr_lr);
            if (argv[5][0] == '\0' || *endptr_lr != '\0' || parsed_lr <= 0.0) 
                panic("Error: Invalid learning rate value", NEURC_INCORRECT_ARGS);

            

            epochs = (uint32_t)parsed_epochs;
            lr = (m_float)parsed_lr;
            opt_type = parse_optimizer(argv[6]);
           
        }

        run_train(argv[2], argv[3], epochs, lr, opt_type);
    } 
    else if (strcmp(argv[1], "--predict") == 0) {
        if (argc != 4) {
            print_usage(argv[0]);
            return NEURC_INCORRECT_ARGS;
        }
        run_predict(argv[2], argv[3]);
    } 
    else {
        fprintf(stderr, "Error: Unknown argument '%s'\n", argv[1]);
        print_usage(argv[0]);
        return NEURC_INCORRECT_ARGS;
    }

    return NEURC_OK;
}