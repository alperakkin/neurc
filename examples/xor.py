from neurc.matrix import Matrix
from neurc.network import Net, Optimizer, Optimizers, Activations

import numpy as np


x = Matrix((4, 2), np.array([[0, 0],
                             [0, 1],
                             [1, 0],
                             [1, 1]]))
y = Matrix((4, 1), np.array([[0],
                             [1],
                             [1],
                             [0]]))
net = Net([{'shape': (2, 8), 'activation': Activations.SIGMOID},
           {'shape': (8, 1), 'activation': Activations.SIGMOID}])

net.batch_size = 4
net.optimizer = Optimizer(Optimizers.ADAM, 0.05)
net.train(x, y, 2000)


pred = net.predict(x)
print(pred)
print(net.evaluate(x, y))
