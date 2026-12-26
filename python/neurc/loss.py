from . import _neurc
from .matrix import Matrix
from enum import IntEnum
import numpy as np


class Losses(IntEnum):
    MSE = 0
    SOFTMAX_CROSS_ENTROPY = 1


class Loss:
    @staticmethod
    def mean_square_error(output: Matrix = None, target: Matrix = None) -> float:
        return _neurc.mean_square_error(output._ptr, target._ptr)

    @staticmethod
    def softmax_cross_entropy(logit: Matrix = None, gradient: Matrix = None, labels: list[int] = None) -> float:
        arr = np.ascontiguousarray(labels, dtype=np.uint32)
        arr_ptr = arr.ctypes.data_as(_neurc.UINT32_P)
        return _neurc.softmax_cross_entropy(logit._ptr, gradient._ptr, arr_ptr)

    @staticmethod
    def gradient_loss(output: Matrix = None, target: Matrix = None, gradient: Matrix = None) -> None:
        return _neurc.gradient_loss(output._ptr, target._ptr, gradient._ptr)
