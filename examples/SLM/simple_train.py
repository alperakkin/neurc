import numpy as np
from neurc.network import Net, Optimizer, Optimizers, Activations
from neurc.matrix import Matrix
from neurc.loss import Loss
from neurc.utils import seed


seed(0)
N, D, H, C = 8, 4, 16, 5
rng = np.random.default_rng(0)

x = Matrix((N, D), rng.normal(size=(N, D)))
labels = rng.integers(0, C, size=N).astype(np.uint32)
grad = Matrix((N, C))

net = Net([
    {'shape': (D, H), 'activation': Activations.RELU},
    {'shape': (H, C), 'activation': Activations.LINEAR},
])
net.batch_size = N
net.optimizer = Optimizer(Optimizers.ADAM, lr=0.01)
net.needs_input_grad = False

for step in range(300):
    logit = net.network_forward(x)
    loss = Loss.softmax_cross_entropy(logit, grad, labels)
    net.network_backward(grad)
    net.network_step()
    if step % 50 == 0 or step == 299:
        print(step, loss)
