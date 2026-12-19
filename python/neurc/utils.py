import numpy as np
from .import _neurc


_rng = np.random.default_rng(0)


def seed(value: int) -> None:
    global _rng
    _neurc.seed(value)
    np.random.seed(value)
    _rng = np.random.default_rng(value)


def set_num_threads(n: int) -> None:
    _neurc.set_num_threads(n)


def get_num_threads() -> int:
    return _neurc.get_num_threads()


def get_rng() -> np.random.Generator:
    return _rng
