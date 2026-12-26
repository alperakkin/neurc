import sys
import numpy as np
from neurc.matrix import Matrix
from neurc.network import Net, Activations, Optimizer, Optimizers, LayerType, Shape
from neurc.dataloader import DataLoader
from neurc.utils import seed


# uv run mnist.py  examples/mnist/mnist.csv data/mnist
DATA_PATH = sys.argv[1]
MODEL_PATH = sys.argv[2]

print(DATA_PATH, MODEL_PATH)

layers = [
    {'shape': Shape(784, 64), 'activation': Activations.RELU, 'type': LayerType.DENSE},
    {'shape': Shape(64, 10), 'activation': Activations.LINEAR, 'type': LayerType.DENSE},
]

seed(0)

net = Net(layers=layers)
net.batch_size = 64
net.optimizer = Optimizer(Optimizers.ADAM, lr=0.03,
                          beta1=.9, beta2=.999, epsilon=1e-8)


x_scale = (1.0 / 255.0)
data_loader = DataLoader(
    path=DATA_PATH,
    number_of_classes=10, x_scale=x_scale, one_hot=True
)

train_x, train_y, test_x, test_y = data_loader.splitted


y_train_idx = np.argmax(train_y.to_numpy(), axis=1).astype(np.uint32)

grad = Matrix((64, 10))
net.train(train_x=train_x, train_y=y_train_idx, steps=30, batch_size=64, grad=grad, log_every=1)


loss = net.evaluate(test_x=test_x, test_y=test_y, metric='argmax')
print(loss)

net.save_model(MODEL_PATH)
