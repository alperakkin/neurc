import numpy as np
from . import _neurc

NP_M_FLOAT = np.float32


class Matrix:
    def __init__(self, shape: tuple, data: np.ndarray = None) -> None:
        rows, cols = shape
        if data is not None:
            arr = np.ascontiguousarray(data, dtype=NP_M_FLOAT)
            if arr.size != rows * cols:
                raise ValueError(f"Incorrect Shape: {arr.shape}")
            ptr = arr.ctypes.data_as(_neurc.M_FLOAT_P)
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

    def copy(self) -> "Matrix":
        return Matrix(self.shape, self.to_numpy())

    def multiply_scalar(self, value: float) -> None:
        _neurc.mat_multiply_scalar(self._ptr, _neurc.M_FLOAT(value))

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            res = self.copy()
            res.multiply_scalar(other)
            return res
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __imul__(self, other):
        if isinstance(other, (int, float)):
            self.multiply_scalar(other)
            return self
        return NotImplemented

    def __matmul__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented

        m, k_a = self.shape
        k_b, n = other.shape
        if k_a != k_b:
            raise ValueError(f"Matmul shape mismatch: {self.shape} @ {other.shape}")

        out = Matrix((m, n))
        _neurc.matmul(self._ptr, other._ptr, out._ptr)
        return out

    def __repr__(self) -> str:
        return f"Matrix (shape={self.shape})"

    def __str__(self) -> str:
        CYAN = "\033[96m"
        BOLD = "\033[1m"
        RESET = "\033[0m"

        arr = self.to_numpy()
        return f"{BOLD}{CYAN}{repr(self)}{RESET}\n{arr}"

    @property
    def shape(self) -> tuple:
        return (self._ptr.contents.row_size, self._ptr.contents.col_size)

    def to_numpy(self) -> np.ndarray:
        if _neurc.HAS_CUDA and getattr(_neurc, "cuda_mat_sync_host", None) is not None:
            _neurc.cuda_mat_sync_host(self._ptr)

        arr = np.ctypeslib.as_array(self._ptr.contents.data, shape=self.shape)
        return np.array(arr, copy=True)

    def matmul_a_bt(self, other: "Matrix") -> "Matrix":
        if not isinstance(other, Matrix):
            return NotImplemented
        m, k_a = self.shape
        n, k_b = other.shape
        if k_a != k_b:
            raise ValueError(f"matmul_a_bt shape mismatch: {self.shape} vs {other.shape}")
        out = Matrix((m, n))
        _neurc.matmul_a_bt(self._ptr, other._ptr, out._ptr)
        return out

    def matmul_at_b(self, other: "Matrix") -> "Matrix":
        if not isinstance(other, Matrix):
            return NotImplemented
        k_a, m = self.shape
        k_b, n = other.shape
        if k_a != k_b:
            raise ValueError(f"matmul_at_b shape mismatch: {self.shape} vs {other.shape}")
        out = Matrix((m, n))
        _neurc.matmul_at_b(self._ptr, other._ptr, out._ptr)
        return out

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr and getattr(self, "_owns", False):
            destroy = getattr(_neurc, "mat_destroy", None)
            if destroy is not None:
                try:
                    destroy(ptr)
                except Exception:
                    pass
        self._ptr = None
        self._owns = False
