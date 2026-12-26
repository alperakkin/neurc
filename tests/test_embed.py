import unittest
import numpy as np
from neurc import _neurc
from neurc.matrix import Matrix


def gather(table: Matrix, dest: Matrix, ids) -> None:
    arr = np.ascontiguousarray(ids, dtype=np.uint32)
    ptr = arr.ctypes.data_as(_neurc.UINT32_P)
    _neurc.mat_gather_embed(table._ptr, dest._ptr, ptr, len(arr))


def scatter_add(d_out: Matrix, d_table: Matrix, ids) -> None:
    arr = np.ascontiguousarray(ids, dtype=np.uint32)
    ptr = arr.ctypes.data_as(_neurc.UINT32_P)
    _neurc.mat_scatter_add_embed(d_out._ptr, d_table._ptr, ptr, len(arr))


def make_table() -> Matrix:
    return Matrix((4, 2), np.repeat(np.arange(4, dtype=np.float32), 2))


class TestEmbedding(unittest.TestCase):

    def test_forward(self):
        table = make_table()
        dest = Matrix((1, 6))
        gather(table, dest, [1, 1, 3])
        np.testing.assert_array_almost_equal(
            dest.to_numpy(), [[1, 1, 1, 1, 3, 3]])

    def test_forward_other_shape_same_memory(self):
        table = make_table()
        dest = Matrix((3, 2))
        gather(table, dest, [2, 0, 3])
        np.testing.assert_array_almost_equal(
            dest.to_numpy(), [[2, 2], [0, 0], [3, 3]])

    def test_scatter_add_accumulates(self):
        d_table = Matrix((4, 2), np.full(8, 99.0))
        d_out = Matrix((1, 6), [1, 1, 2, 2, 5, 5])
        scatter_add(d_out, d_table, [1, 1, 3])
        expected = np.array([[0, 0], [3, 3], [0, 0], [5, 5]])
        np.testing.assert_array_almost_equal(d_table.to_numpy(), expected)

    def test_scatter_add_sum_preserved(self):
        rng = np.random.default_rng(0)
        ids = np.array([0, 4, 4, 2, 0, 0, 1, 4], dtype=np.uint32)
        d_out_np = rng.normal(size=(8, 3)).astype(np.float32)
        d_out = Matrix((2, 12), d_out_np)               # [B=2, T*D=12], count=8
        d_table = Matrix((5, 3))
        scatter_add(d_out, d_table, ids)

        ref = np.zeros((5, 3), dtype=np.float32)
        np.add.at(ref, ids, d_out_np)
        np.testing.assert_array_almost_equal(d_table.to_numpy(), ref, decimal=5)

    def test_gather_scatter_consistency(self):
        table = make_table()
        ids = [1, 1, 3, 0, 1]
        out = Matrix((5, 2))
        gather(table, out, ids)
        d_table = Matrix((4, 2))
        scatter_add(out, d_table, ids)
        counts = np.bincount(ids, minlength=4).astype(np.float32)
        expected = (np.arange(4, dtype=np.float32) * counts)[:, None] * np.ones((1, 2))
        np.testing.assert_array_almost_equal(d_table.to_numpy(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
