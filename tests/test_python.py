from neurc.matrix import Matrix
from neurc.network import Net, Optimizer, Optimizers, Activations
import numpy as np

m = Matrix((2, 3))

print(m)


data = np.array([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])

m = Matrix((3, 3), data)
print(m)

x = Matrix((4, 2), [0, 0, 0, 1, 1, 0, 1, 1])
y = Matrix((4, 1), [0, 1, 1, 0])
net = Net([{'shape': (2, 8), 'activation': Activations.SIGMOID},
           {'shape': (8, 1), 'activation': Activations.SIGMOID}])
print(len(net._layers))
net.batch_size = 4
net.optimizer = Optimizer(Optimizers.ADAM, 0.05)
net.train(x, y, 2000)
print(net.predict(x).to_numpy())
print(net.evaluate(x, y))
