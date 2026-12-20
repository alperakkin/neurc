from . import _neurc
from .matrix import Matrix
from .optimizers import Optimizers, Optimizer, Activations
from .embedding import Embedding
from .loss import Loss
from .utils import get_rng, set_num_threads, seed
from enum import IntEnum
import numpy as np
from dataclasses import dataclass
import time
import math


class LayerType(IntEnum):
    DENSE = 0
    ATTENTION = 1
    FFN = 2


@dataclass
class HyperParameters:
    batch_size: int = 64
    vocab_size: int | None = None
    context_len: int | None = None
    embed_dim: int | None = None
    max_new_tokens: int = 200
    temperature: float = 0.55
    top_k: int | None = 8
    rep_penalty: float = 1.2
    number_of_threads: int = 1
    seed: int = 0
    attention_heads: int = 1


@dataclass
class Shape:
    inputs: int = 0
    outputs: int = 0
    embed_dim: int = 0
    seq_len: int = 0
    hidden_dim: int = 0
    num_heads: int = 0


class Net:
    def __init__(self, layers: list | None = None, embedding: Embedding | None = None, hyper_parameters: HyperParameters | None = None) -> None:
        self._ptr = _neurc.create_network()
        self._layers = []
        self._batch_size = 0
        self._optimizer = None
        self._embedding = embedding
        self.hyper_parameters = hyper_parameters or HyperParameters()
        set_num_threads(self.hyper_parameters.number_of_threads)
        seed(self.hyper_parameters.seed)
        self.__init__layers(layers)
        if embedding is not None:
            self.needs_input_grad = True

        if self._embedding is not None and self.hyper_parameters.context_len is not None:
            self.batch_size = self.hyper_parameters.batch_size * self.hyper_parameters.context_len
        else:
            self.batch_size = self.hyper_parameters.batch_size

    def __init__layers(self, layers: list | None) -> None:
        if isinstance(layers, list):
            for layer in layers:
                shape = layer.get('shape')
                activation = layer.get('activation')
                layer_type = layer.get('type', LayerType.DENSE)
                if not shape:
                    raise ValueError('Shape must be given')
                if activation is None:
                    raise ValueError('Activation must be given')
                self.add_layer(shape, activation, layer_type)

    def add_layer(self, shape: Shape, activation: Activations, layer_type: LayerType) -> None:
        c_shape = _neurc.CShape(input=shape.inputs, output=shape.outputs,
                                embed_dim=shape.embed_dim, seq_len=shape.seq_len, hidden_dim=shape.hidden_dim, num_heads=shape.num_heads)
        _neurc.add_layer(self._ptr, c_shape, activation, layer_type)
        self._layers.append({'shape': shape, 'activation': activation, 'type': layer_type})

    @property
    def input_grad(self) -> Matrix:
        node = self._ptr.contents.layers[0].contents
        if node.type == LayerType.DENSE:
            return Matrix._from_ptr(node.dense.contents.dX, owns=False)
        return Matrix._from_ptr(node.attention.contents.dX, owns=False)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        if value <= 0:
            raise ValueError("Batch size must be bigger than 0")

        _neurc.set_batch_size(self._ptr, value)
        self._batch_size = value

    @property
    def needs_input_grad(self) -> bool:
        return bool(self._ptr.contents.needs_input_grad)

    @needs_input_grad.setter
    def needs_input_grad(self, value: bool) -> None:
        self._ptr.contents.needs_input_grad = value

    @property
    def optimizer(self) -> Optimizer:
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer: Optimizer) -> None:
        _neurc.set_optimizer(self._ptr, optimizer._c)
        self._optimizer = optimizer

    @classmethod
    def load_model(cls, path: str) -> "Net":
        ptr = _neurc.load_model(path.encode())
        if not ptr:
            raise FileNotFoundError(path)

        net = cls.__new__(cls)
        net._ptr = ptr

        net._layers = []
        net._optimizer = None

        c_net = ptr.contents
        net._batch_size = c_net.batch_size

        for i in range(c_net.length):
            layer = c_net.layers[i].contents
            net._layers.append(
                {'shape': (layer.input_count, layer.output_count), 'activation': Activations(layer.activation_type), 'layer_type': LayerType(layer.layer_type)})
        return net

    def save_model(self, path: str) -> None:
        _neurc.save_model(path.encode(), self._ptr)

    def forward(self, inp: Matrix) -> Matrix:
        if self._embedding:
            inp = self._embedding.forward(inp)

        _neurc.network_forward(self._ptr, inp._ptr)
        return Matrix._from_ptr(_neurc.network_output(self._ptr), owns=False)

    def backward(self, grad: Matrix = None) -> None:
        _neurc.network_backward(self._ptr, grad._ptr)
        if self._embedding:
            self._embedding.backward(self.input_grad)

    def step(self) -> None:
        _neurc.network_step(self._ptr)
        if self._embedding is not None:
            self._embedding.step(self._ptr.contents.optimizer, self._batch_size)

    def _get_cosine_lr(self, step: int, total_steps: int, max_lr: float, min_lr: float) -> float:
        progress = step / max(total_steps, 1)
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    def tie_weights(self):
        _neurc.network_tie_weights(self._ptr, self._embedding._ptr)

    def train(
        self,
        train_x,
        train_y,
        steps: int,
        loss_fn=Loss.softmax_cross_entropy,
        log_every: int = 1,
        use_decay: bool = False,
        tie_weights: bool = False
    ) -> None:
        rng = get_rng()
        if isinstance(train_x, Matrix):
            train_x = train_x.to_numpy()
        if isinstance(train_y, Matrix):
            train_y = train_y.to_numpy()
        n_samples = len(train_x)

        if self._embedding is not None:
            seq_len = train_x.shape[1]
            rows_per_batch = self.batch_size // seq_len
            if tie_weights:
                self.tie_weights()
        else:
            rows_per_batch = self.batch_size

        grad = None
        start_time = time.perf_counter()
        if log_every:
            _neurc.training_ui_init()
        max_lr = self.optimizer.learning_rate
        try:
            for i in range(steps):
                idx = rng.integers(0, n_samples, size=rows_per_batch)
                x_batch = train_x[idx]
                y_batch = train_y[idx]
                x_in = x_batch if self._embedding is not None else Matrix(x_batch.shape, x_batch)
                logit = self.forward(x_in)

                if grad is None:
                    grad = Matrix(logit.shape)
                loss = loss_fn(logit, grad, y_batch.reshape(-1))
                self.backward(grad)

                if use_decay is True:
                    new_lr = self._get_cosine_lr(
                        i, steps, max_lr=max_lr, min_lr=float(max_lr/10))
                    _neurc.set_learning_rate(self._ptr, new_lr)

                if log_every and i % log_every == 0:

                    elapsed_time = time.perf_counter() - start_time
                    _neurc.print_network(self._ptr, i, steps, loss, elapsed_time)

                self.step()

        except KeyboardInterrupt:
            print(f"\nTraining stopped at step {i}.")
        finally:
            if log_every:
                _neurc.training_ui_finish()

    def evaluate(self, test_x: Matrix, test_y: Matrix, metric: str = None, threshold: float = 0.5) -> dict:
        is_multi_column = self._layers[-1]['shape'].outputs > 1
        activation = self._layers[-1].get('activation')
        loss = _neurc.evaluate_mse(self._ptr, test_x._ptr, test_y._ptr)
        acc = None

        if metric == 'argmax':
            acc = _neurc.evaluate_accuracy_argmax(
                self._ptr, test_x._ptr, test_y._ptr)
        elif metric == 'threshold':
            acc = _neurc.evaluate_accuracy(
                self._ptr, test_x._ptr, test_y._ptr, threshold)
        elif metric is None:
            if not is_multi_column:
                acc = _neurc.evaluate_accuracy(
                    self._ptr, test_x._ptr, test_y._ptr, threshold)
            elif activation == Activations.SOFTMAX:
                acc = _neurc.evaluate_accuracy_argmax(
                    self._ptr, test_x._ptr, test_y._ptr)
            else:
                raise ValueError("Ambiguous output, specify metric")

        return {
            'accuracy': acc,
            'loss': loss
        }

    def predict(self, input: Matrix) -> Matrix:
        ptr = _neurc.predict(self._ptr, input._ptr)
        return Matrix._from_ptr(ptr, owns=False)

    def __str__(self):
        return f"Network:\n{self._layers}"

    __repr__ = __str__

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _neurc.destroy_network(ptr)
            self._ptr = None
