import numpy as np
from . import _neurc

NP_M_FLOAT = np.float32


class Matrix:
    def __init__(self, shape: tuple, data: np.array = None) -> None:
        rows, cols = shape
        if data is not None:
            arr = arr = np.ascontiguousarray(data, dtype=NP_M_FLOAT)
            ptr = arr.ctypes.data_as(_neurc.M_FLOAT_P)
            if arr.size != rows * cols:
                raise ValueError(f"Incorrect Shape: {arr.shape}")
        else:
            ptr = None
        self._ptr = _neurc.mat_create(rows, cols, ptr)
        self._owns = True

    @classmethod
    def _from_ptr(cls, ptr, owns=False):
        obj = cls.__new__(cls)
        obj._ptr = ptr
        obj._owns = owns
        return obj

    def __repr__(self) -> str:
        return f"Matrix (shape={self.shape})"

    def __str__(self) -> str:
        CYAN = "\033[96m"
        BOLD = "\033[1m"
        RESET = "\033[0m"

        arr = self.to_numpy()
        return f"{BOLD}{CYAN}{repr(self)}{RESET}{CYAN}{RESET}\n{arr}"

    @property
    def shape(self) -> tuple:
        return (self._ptr.contents.row_size, self._ptr.contents.col_size)

    def to_numpy(self):
        return np.ctypeslib.as_array(self._ptr.contents.data, shape=self.shape).copy()

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr and getattr(self, "_owns", False):
            _neurc.mat_destroy(ptr)
            self._ptr = None
