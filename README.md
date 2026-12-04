# neurc

![C](https://img.shields.io/badge/language-C-blue.svg)
![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20%2B%20libm-brightgreen.svg)
![Status](https://img.shields.io/badge/status-active%20development-orange.svg)

A lightweight neural network library written from scratch in pure C.

> **Note: This project is for learning purposes.**  
> `neurc` is built from the ground up to understand how neural networks, tensor operations, and automatic differentiation work under the hood. It is not intended for production use and makes no guarantees about speed, stability, or API compatibility. For real-world projects, use mature frameworks such as PyTorch or TensorFlow.

---

## Preview

Live terminal dashboard tracking layer shapes, activation statistics, gradient health, and loss convergence while training:

![neurc live training dashboard](resources/training.png)

Inference and prediction output:

![neurc prediction output](resources/predict.png)

---

## Goals

- Implement forward pass, backpropagation, and gradient descent step by step without relying on external ML libraries
- Practice explicit manual memory management, cache-friendly data structures, and clean C API design
- Provide a high-level `Network` abstraction with mini-batching, serialization (`save_model` / `load_model`), and CSV data loading
- Eventually expose the library to Python via C-API / `ctypes` (`import neurc`)

---

## Roadmap & Status

The project is under active development. Core network abstractions, batch training, model serialization, and the MNIST benchmark are now implemented.

- [x] Project skeleton and build system (`Makefile`, static library)
- [x] Matrix data structure and basic linear algebra operations
- [x] Layer abstraction and multi-layer forward pass
- [x] Activation functions (`Sigmoid`, `ReLU`, `Tanh`, `Softmax`)
- [x] Loss functions (MSE) & loss gradients
- [x] Backpropagation (`backward`) and parameter updates (`update`)
- [x] Live ANSI terminal training dashboard & XOR example
- [x] `Network` container abstraction (automatic forward/backward pass chaining)
- [x] Mini-batch training, CSV `DataLoader`, and data normalization
- [x] Model serialization (`save_model` / `load_model`) & MNIST digit classification example
- [ ] Advanced optimizers (SGD with Momentum, Adam)
- [ ] Shared library (`.so` / `.dll`) and Python bindings

---

## Quick Example: MNIST Training & Inference

`neurc` supports building multi-layer networks, training in mini-batches, saving weights to disk, and running standalone inference via CLI:

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "errors.h"
#include "utils.h"
#include "network.h"
#include "filesystem.h"
#include "dataloader.h"
#include "normalization.h"

#define DEFAULT_EPOCHS 1000
#define DEFAULT_LR 0.05

void run_train(const char *model_path, const char *train_csv_path, uint32_t epochs, m_float lr) {
    Network *network = create_network();
    add_layer(network, (Shape){.input = 784, .output = 64}, SIGMOID);
    add_layer(network, (Shape){.input = 64, .output = 10}, SOFTMAX);
    set_batch_size(network, 64);

    DataLoader *dl = create_dataloader(train_csv_path, 0, true, 10, 1.0 / 255.0);
    train(network, dl->train_x, dl->train_y, epochs, lr);

    m_float acc = evaluate_accuracy_argmax(network, dl->test_x, dl->test_y);
    printf("Test Accuracy (ArgMax): %f\n", acc);

    save_model(model_path, network);

    destroy_dataloader(dl);
    destroy_network(network);
}

void run_predict(const char *model_path, const char *csv_path) {
    NormalizerFunc norm = {
        .normalization_type = M_FLOAT,
        .func_str = string_to_m_float
    };

    Dataset *ds = load_from_csv(csv_path, true, ',', norm);
    uint32_t x_col_size = ds->matrix->col_size - 1;
    Matrix *single_x = mat_create(ds->matrix->row_size, x_col_size, NULL);
    mat_slice_cols(ds->matrix, single_x, 1, x_col_size);
    mat_multiply_scalar(single_x, 1.0 / 255.0);

    Network *network = load_model(model_path);
    set_batch_size(network, 64);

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
    mat_destroy(pred);
    destroy_network(network);
}
```