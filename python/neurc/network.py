from . import _neurc
from .matrix import Matrix
from .optimizers import Optimizers, Optimizer, Activations
from .embedding import Embedding
from enum import IntEnum
import numpy as np


class Net:
    def __init__(self, layers: list | None = None, embedding: Embedding | None = None) -> None:
        self._ptr = _neurc.create_network()
        self._layers = []
        self._batch_size = 0
        self._optimizer = None
        self.__init__layers(layers)
        self.embedding = embedding
        if embedding is not None:
            self.needs_input_grad = True

    def __init__layers(self, layers: list | None) -> None:
        if isinstance(layers, list):
            for layer in layers:
                # {'shape': (2,3), 'activation': Activations.RELU}
                shape = layer.get('shape')
                activation = layer.get('activation')
                if not shape:
                    raise ValueError('Shape must be given')
                if activation is None:
                    raise ValueError('Activation must be given')
                self.add_layer(shape, activation)

    def add_layer(self, shape: tuple, activation: Activations) -> None:
        c_shape = _neurc.CShape(input=shape[0], output=shape[1])
        _neurc.add_layer(self._ptr, c_shape, activation)
        self._layers.append({'shape': shape, 'activation': activation})

    @property
    def input_grad(self) -> Matrix:
        return Matrix._from_ptr(self._ptr.contents.layers[0].contents.dX, owns=False)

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
                {'shape': (layer.input_count, layer.output_count), 'activation': Activations(layer.activation_type)})
        return net

    def save_model(self, path: str) -> None:
        _neurc.save_model(path.encode(), self._ptr)

    def forward(self, inp: Matrix) -> Matrix:
        if self.embedding:
            inp = self.embedding.forward(inp)
        _neurc.network_forward(self._ptr, inp._ptr)
        return Matrix._from_ptr(_neurc.network_output(self._ptr), owns=False)

    def backward(self, grad: Matrix = None) -> None:
        _neurc.network_backward(self._ptr, grad._ptr)
        if self.embedding:
            self.embedding.backward(self.input_grad)

    def step(self) -> None:
        _neurc.network_step(self._ptr)
        if self.embedding is not None:
            self.embedding.step(self._ptr.contents.optimizer, self._batch_size)

    def train(self, train_x: Matrix = None, train_y: Matrix = None, epoch_size: int = 10) -> None:
        _neurc.train(self._ptr, train_x._ptr, train_y._ptr, epoch_size)

    def evaluate(self, test_x: Matrix, test_y: Matrix, metric: str = None, threshold: float = 0.5) -> dict:
        is_multi_column = self._layers[-1]['shape'][1] > 1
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
