from . import _neurc
from .matrix import Matrix
from enum import IntEnum
import numpy as np

DEFAULT_EPSILON = 1e-8


class Activations(IntEnum):
    SIGMOID = 0
    RELU = 1
    TANH = 2
    SOFTMAX = 3


class Optimizers(IntEnum):
    SGD = 0
    MOMENTUM = 1
    ADAM = 2


class Optimizer:
    def __init__(self, opt_type: Optimizers = Optimizers.ADAM, lr: float = 0.001,
                 beta1: float = 0.9, beta2: float = 0.999,
                 epsilon: float = DEFAULT_EPSILON) -> None:
        self._c = _neurc.COptimizer(
            type=int(Optimizers(opt_type)),
            learning_rate=lr,
            beta=beta1,
            beta2=beta2,
            epsilon=epsilon,
            t=0,
        )

    @property
    def kind(self) -> Optimizers:
        return Optimizers(self._c.type)

    @property
    def learning_rate(self) -> float:
        return self._c.learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        self._c.learning_rate = value

    def __repr__(self) -> str:
        c = self._c
        return (f"Optimizer({self.kind.name}, lr={c.learning_rate:.6g}, "
                f"beta1={c.beta:.6g}, beta2={c.beta2:.6g}, "
                f"eps={c.epsilon:.3g}, t={c.t})")

    __str__ = __repr__


class Net:
    def __init__(self, layers: list | None = None) -> None:
        self._ptr = _neurc.create_network()
        self._layers = []
        self._batch_size = 0
        self._optimizer = None
        self.__init__layers(layers)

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
    def batch_size(self) -> int:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        if value <= 0:
            raise ValueError("Batch size must be bigger than 0")

        _neurc.set_batch_size(self._ptr, value)
        self._batch_size = value

    # # void set_optimizer(Network *network, Optimizer *opt);
    @property
    def optimizer(self) -> Optimizer:
        return self._optimizer

    @batch_size.setter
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
