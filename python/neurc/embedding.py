from . import _neurc
from .matrix import Matrix
from .optimizers import Optimizers, Optimizer, Activations
from enum import IntEnum
import numpy as np
import ctypes


class Embedding:
    def __init__(self, vocab_size: int, dim: int, context_len: int) -> None:
        self._vocab_size = vocab_size
        self._dim = dim
        self.context_len = context_len
        self._ptr = _neurc.create_embedding(vocab_size, dim, context_len)

    def forward(self, ids: np.ndarray) -> Matrix:
        ids_c = np.ascontiguousarray(ids, dtype=np.uint32)
        batch_size, context_len = ids_c.shape if ids_c.ndim > 1 else (ids_c.size, 1)
        ids_ptr = ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        out_ptr = _neurc.embedding_forward(self._ptr, ids_ptr, batch_size, context_len)
        return Matrix._from_ptr(out_ptr, owns=False)

    def backward(self, grad: Matrix) -> None:
        _neurc.embedding_backward(self._ptr, grad._ptr)

    def step(self, optimizer_ptr, batch_size: int) -> None:
        _neurc.embedding_step(self._ptr, optimizer_ptr, batch_size)

    def __str__(self):
        return f"Embedding(vocab_size={self._vocab_size}, dim={self._dim})"

    __repr__ = __str__

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _neurc.destroy_embedding(ptr)
            self._ptr = None
