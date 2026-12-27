# neurc

<p align="center"> <img src="resources/logo.png" alt="neurc logo" width="300"> </p>

![C](https://img.shields.io/badge/language-C-blue.svg)
![Python](https://img.shields.io/badge/bindings-Python%20(ctypes)-yellow.svg)
![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20%2B%20libm-brightgreen.svg)
![Status](https://img.shields.io/badge/status-active%20development-orange.svg)

A lightweight neural network library and Small Language Model (SLM) Transformer written from scratch in pure C with Python bindings.

> **Note: This project is for learning purposes.**  
> `neurc` is built from the ground up to understand how neural networks, tensor operations, automatic differentiation, and Transformer-based language models work under the hood. It is not intended for production use and makes no guarantees about speed, stability, or API compatibility. For real-world projects, use mature frameworks such as PyTorch or TensorFlow.

---

## Preview

Live terminal dashboard tracking layer shapes, activation statistics, gradient health, and loss convergence while training:

![neurc live training dashboard](resources/training.png)

Inference and prediction output:

![neurc prediction output](resources/prediction.png)

---

## Goals

- Implement forward pass, backpropagation, and gradient descent step by step without relying on external ML libraries
- Practice explicit manual memory management, cache-friendly data structures, and clean C API design
- Provide a high-level `Network` abstraction with mini-batching, serialization (`save_model` / `load_model`), and CSV data loading
- Build a compact Transformer / SLM stack (`neurc.slm`) with BPE tokenization, token caching (`tokens.bin`), and checkpoint management
- Expose the compiled shared library to Python via `ctypes` (`import neurc`)

---

## Roadmap & Status

The project is under active development. Core network abstractions, batch training, advanced optimizers, Python `ctypes` bindings, and an experimental SLM Transformer pipeline are now implemented.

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
- [x] SLM Transformer (`neurc.slm.transformer`) with BPE tokenizer, chunked training, and binary token cache (`tokens.bin`)
- [ ] Selective checkpoint saving (skipping redundant tokenizer writes across chunks) & stop-token (`</eng>`) generation controls
- [ ] CUDA GPU acceleration backend (kernels for matrix multiplication, attention, and optimizer steps)

---

## SLM Transformer Architecture (`neurc.slm`)

Alongside classic MLPs, `neurc` includes an experimental Small Language Model (SLM) Transformer workflow designed for bilingual/tagged sequence tasks (e.g., `<tur>...</tur><eng>...</eng>`) and CPU-constrained runs such as Kaggle:

- **Checkpoint Layout:** Each run stores `model/`, `tokenizer/` (`tokenizer.json`), and cached `tokens.bin` under a single root directory (e.g., `neurc-0.5M`).
- **Chunked Training & LR Decay:** Supports multi-chunk training (`CHUNK_STEPS`, `use_decay`) with periodic weight saves and archive exports (`neurc-0.5M-ckpt_<timestamp>.zip`).
- **Deterministic Evaluation:** Supports fixed seen/unseen prompt splits (`report.json`) for side-by-side checkpoint comparisons—helping catch cases where raw training loss alone does not reflect generation quality or stop-token behavior.
- **Known Caveats:**
  - Keep dataset/archive naming consistent (`0.5M` vs `0.5B`) and avoid nested subdirectories inside input checkpoints so `INPUT_CKPT` resolves cleanly.
  - Very small parameter regimes (e.g., ~0.62M parameters) can hit BPE fragmentation, repetition, or LR-decay plateaus (`LR` dropping to `~2e-6`) and require explicit stop conditions (`</eng>`).
  - Avoid re-saving `tokenizer.json` on every chunk if your `save()` path supports skipping unchanged tokenizer artifacts.

### SLM Checkpoint & Evaluation Example

```python
from pathlib import Path
from neurc.slm.transformer import Transformer

ckpt_dir = Path("data/neurc-0.5M")
model = Transformer.load_pretrained(str(ckpt_dir))

# Chunked training example (adapt flags/signatures to your local neurc.slm build)
# model.train(...)
# model.save(str(ckpt_dir))

prompt = "<tur>Herkese merhaba.</tur><eng>"
if hasattr(model, "generate"):
    print(model.generate(prompt))
```

---

## Quick Example: Python Usage

`neurc` exposes its C core to Python through a clean, NumPy-compatible API. You can create matrices, configure multi-layer architectures, train models with optimizers like `Adam`, and run inference directly from Python:

### XOR Problem with Neurc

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
print(net.evaluate(x, y))
```

### MNIST Number Classification from Image with Neurc

```python
import sys
from PIL import Image
import numpy as np
from scipy import ndimage
from neurc.matrix import Matrix
from neurc.network import Net

# Usage: uv run mnist.py data/mnist examples/mnist/1.png
PATH = sys.argv[1]
IMAGE_PATH = sys.argv[2]

# Open image as grayscale numpy array
img = Image.open(IMAGE_PATH).convert("L")
a = np.array(img).astype(np.float32)

# Resize image to MNIST 20x20 bounding box while preserving aspect ratio
h, w = a.shape
s = 20.0 / max(h, w)
img = Image.fromarray(a.astype(np.uint8)).resize(
    (max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS
)

# Paste onto 28x28 canvas
canvas = np.zeros((28, 28), dtype=np.float32)
r = (28 - img.size[1]) // 2
c = (28 - img.size[0]) // 2
canvas[r:r + img.size[1], c:c + img.size[0]] = np.array(img)

# Center the input image by center of mass for better recognition
cy, cx = ndimage.center_of_mass(canvas)
canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), order=1)

# Load pre-trained neurc network
network = Net.load_model(path=PATH)

# Normalize pixel values between 0.0 and 1.0
input_matrix = Matrix((1, 784), canvas.reshape(1, 784))
input_matrix *= (1.0 / 255.0)

# Run inference
prediction = np.argmax(network.predict(input_matrix).to_numpy())
print(f"Number in the image is: {prediction}")
```

---

## Contributing

Contributions are welcome! Since `neurc` is built as an educational project, clean, readable, and well-documented code is valued above clever micro-optimizations.

### Areas Where You Can Help

- **C Core & Math:** New loss functions (e.g., Cross-Entropy), activation functions (e.g., LeakyReLU, GELU), or weight initialization strategies (Xavier/He).
- **SLM & Tokenization:** Selective checkpoint saving (`save_tokenizer` flag), stop-token / EOS handling, cosine LR warmups, and deterministic eval harnesses.
- **Performance & Memory:** Valgrind/AddressSanitizer memory leak checks, cache-friendly matrix multiplication improvements, BLAS/pthread tuning, or optional OpenMP builds.
- **CUDA & GPU Backend:** Custom CUDA kernels, host-to-device memory transfers, and cuBLAS integration.
- **Python Bindings:** Expanding `ctypes` wrappers, adding type hints, improving error handling, or writing NumPy compatibility tests.
- **Examples & Docs:** Adding new classic ML examples (e.g., Iris, Spiral dataset, Autoencoders) or improving inline documentation.

### Building & Testing

The project uses a standard `Makefile` with `gcc` (`-Wall -Wextra -O3 -march=native`). Depending on your build configuration, BLAS (e.g., OpenBLAS) / pthreads or optional OpenMP flags may be used.

```bash
# Build static library (build/libneurc.a) and C binary (build/neurc)
make

# Build and run the C binary directly
make run

# Build the shared library (python/neurc/libneurc.so) for Python ctypes bindings
make shared

# Build with AddressSanitizer (-fsanitize=address) and debug symbols, then run
make debug-run

# Build without OpenMP support (if enabled in your Makefile)
make OMP=0

# Clean build artifacts
make clean
```

### Development Workflow

1. **Fork & Clone** the repository:
   ```bash
   git clone https://github.com/alperakkin/neurc.git
   cd neurc
   ```
2. **Create a Feature Branch:**
   ```bash
   git checkout -b feat/your-feature-name
   ```
3. **Build & Verify:**
   - Run `make debug-run` to ensure your C changes compile without warnings (`-Wall -Wextra`) and pass AddressSanitizer memory checks.
   - Run `make clean && make shared` to update `python/neurc/libneurc.so` and verify that existing Python examples (`XOR`, `MNIST`, and SLM checkpoint loading) run without regressions.
4. **Commit & Pull Request:**
   - Write clear, concise commit messages explaining *what* changed and *why*.
   - Open a Pull Request describing your changes and any relevant test results.