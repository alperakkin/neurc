import sys
import numpy as np
from neurc.matrix import Matrix
from neurc.network import Net, Activations, Optimizer, Optimizers
from neurc.dataloader import DataLoader
from neurc.utils import seed


# uv run mnist.py  examples/mnist/mnist.csv data/mnist
DATA_PATH = sys.argv[1]
MODEL_PATH = sys.argv[2]

print(DATA_PATH, MODEL_PATH)

layers = [
    {'shape': (784, 64), 'activation': Activations.RELU},
    {'shape': (64, 10), 'activation': Activations.SOFTMAX},
]

seed(0)

net = Net(layers=layers)
net.batch_size = 64
net.optimizer = Optimizer(Optimizers.ADAM, lr=0.03,
                          beta1=.9, beta2=.999, epsilon=1e-8)


x_scale = (1.0 / 255.0)
data_loader = DataLoader(
    path=DATA_PATH, one_hot=True,
    number_of_classes=10, x_scale=x_scale
)

train_x, train_y, test_x, test_y = data_loader.splitted


net.train(train_x=train_x, train_y=train_y, epoch_size=30)

loss = net.evaluate(test_x=test_x, test_y=test_y)

print(loss)

net.save_model(MODEL_PATH)
