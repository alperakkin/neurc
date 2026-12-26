from neurc import _neurc
from enum import IntEnum
DEFAULT_EPSILON = 1e-8


class Activations(IntEnum):
    SIGMOID = 0
    RELU = 1
    TANH = 2
    SOFTMAX = 3
    LINEAR = 4
    GELU = 5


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
