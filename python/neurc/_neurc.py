from pathlib import Path
from ctypes import CDLL
from ctypes import c_float, c_uint32, c_void_p, POINTER, Structure


SHARED_LIB = Path(__file__).parent / "libneurc.so"

if not SHARED_LIB.exists():
    raise FileNotFoundError(f"Neurc library not found: {SHARED_LIB}")


lib = CDLL(SHARED_LIB)

M_FLOAT = c_float
UINT32 = c_uint32
VOID = c_void_p
M_FLOAT_P = POINTER(M_FLOAT)


def _bind(name, restype, argtypes):
    module = getattr(lib, name)
    module.restype = restype
    module.argtypes = argtypes
    return module


# Matrix Methods

class CMatrix(Structure):
    _fields_ = [
        ("data", M_FLOAT_P),
        ("row_size", UINT32),
        ("col_size", UINT32),
    ]


# mat_create(uint32_t rows, uint32_t cols, const m_float * data)
mat_create = _bind("mat_create", POINTER(CMatrix),
                   (UINT32, UINT32, M_FLOAT_P))


# void mat_destroy(Matrix *matrix);
mat_destroy = _bind("mat_destroy", None, (POINTER(CMatrix),))


# Network Methods

class CNetwork(Structure):
    __fields__ = [
        ()
    ]
