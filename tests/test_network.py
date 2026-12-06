import io
import unittest
from unittest.mock import patch
from neurc.matrix import Matrix
from neurc.network import Activations, Net, Optimizer, Optimizers
import numpy as np


class TestNet(unittest.TestCase):

    def setUp(self):
        self.x = Matrix((4, 2), [0, 0, 0, 1, 1, 0, 1, 1])
        self.y = Matrix((4, 1), [0, 1, 1, 0])
        self.net = Net([
            {"shape": (2, 8), "activation": Activations.SIGMOID},
            {"shape": (8, 1), "activation": Activations.SIGMOID},
        ])

    def test_network_architecture(self):
        self.assertEqual(len(self.net._layers), 2)
        self.net.batch_size = 4
        self.net.optimizer = Optimizer(Optimizers.ADAM, 0.05)
        self.assertEqual(self.net.batch_size, 4)

    def test_xor_convergence(self):
        self.net.batch_size = 4
        self.net.optimizer = Optimizer(Optimizers.ADAM, 0.05)

        with patch("sys.stdout", new_callable=io.StringIO):
            self.net.train(self.x, self.y, 2000)

        preds = self.net.predict(self.x).to_numpy()
        self.assertEqual(preds.shape, (4, 1))

        binary_preds = (preds > 0.5).astype(int)
        expected = np.array([[0], [1], [1], [0]])
        np.testing.assert_array_equal(binary_preds, expected)

        loss = self.net.evaluate(self.x, self.y)
        self.assertIsInstance(loss, float)
        self.assertLess(loss, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
