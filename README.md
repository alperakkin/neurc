# neurc

![C](https://img.shields.io/badge/language-C-blue.svg)
![Python](https://img.shields.io/badge/bindings-Python%20(ctypes)-yellow.svg)
![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20%2B%20libm-brightgreen.svg)
![Status](https://img.shields.io/badge/status-active%20development-orange.svg)

A lightweight neural network library written from scratch in pure C with Python bindings.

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
- Expose the compiled shared library to Python via `ctypes` (`import neurc`)

---

## Roadmap & Status

The project is under active development. Core network abstractions, batch training, advanced optimizers, and Python `ctypes` bindings are now implemented.

- [x] Project skeleton and build system (`Makefile`, static & shared libraries)
- [x] Matrix data structure and basic linear algebra operations
- [x] Layer abstraction and multi-layer forward pass
- [x] Activation functions (`Sigmoid`, `ReLU`, `Tanh`, `Softmax`)
- [x] Loss functions (MSE) & loss gradients
- [x] Backpropagation (`backward`) and parameter updates (`update`)
- [x] Live ANSI terminal training dashboard & XOR example
- [x] `Network` container abstraction (automatic forward/backward pass chaining)
- [x] Mini-batch training, CSV `DataLoader`, and data normalization
- [x] Model serialization (`save_model` / `load_model`) & MNIST digit classification example
- [x] Advanced optimizers (`SGD`, `Momentum`, `Adam`)
- [x] Shared library (`.so` / `.dll`) and Python bindings (`neurc`)

---

## Quick Example: Python Usage

`neurc` exposes its C core to Python through a clean, NumPy-compatible API. You can create matrices, configure multi-layer architectures, train models with optimizers like `Adam`, and run inference directly from Python:

```python
import numpy as np
from neurc.matrix import Matrix
from neurc.network import Net, Optimizer, Optimizers, Activations

# 1. Matrix creation & NumPy interoperability
zeros = Matrix((2, 3))
print(zeros)

data = np.array([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])
m = Matrix((3, 3), data)
print(m)

# 2. Solving the XOR problem with a multi-layer network
x = Matrix((4, 2), [0, 0, 0, 1, 1, 0, 1, 1])
y = Matrix((4, 1), [0, 1, 1, 0])

net = Net([
    {'shape': (2, 8), 'activation': Activations.SIGMOID},
    {'shape': (8, 1), 'activation': Activations.SIGMOID}
])

net.batch_size = 4
net.optimizer = Optimizer(Optimizers.ADAM, 0.05)

# Train the model (launches the live C terminal dashboard)
net.train(x, y, 2000)

# Inference & evaluation
print(net.predict(x).to_numpy())
print(net.evaluate(x, y))```