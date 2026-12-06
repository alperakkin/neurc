import io
import unittest
from unittest.mock import patch
from neurc.matrix import Matrix
from neurc.network import Activations, Net, Optimizer, Optimizers
import numpy as np


class TestMatrix(unittest.TestCase):

    def test_zero_initialization(self):
        m = Matrix((2, 3))
        arr = m.to_numpy()
        self.assertEqual(arr.shape, (2, 3))
        np.testing.assert_array_almost_equal(arr, np.zeros((2, 3)))

    def test_numpy_initialization(self):
        data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
        m = Matrix((3, 3), data)
        np.testing.assert_array_almost_equal(m.to_numpy(), data)

    def test_flat_list_initialization(self):
        x = Matrix((4, 2), [0, 0, 0, 1, 1, 0, 1, 1])
        expected = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
        np.testing.assert_array_almost_equal(x.to_numpy(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
