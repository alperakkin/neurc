# Using 1.1 Mb input file from karpathy
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt


import numpy as np
from neurc.matrix import Matrix
from neurc.network import Net, Activations, Optimizer, Optimizers
from neurc.loss import Loss
from neurc.utils import seed

with open("examples/SLM/tinyshakespeare/input.txt", "r") as f:
    text = f.read()

vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}


def encode(s):
    return np.array([stoi[c] for c in s], dtype=np.uint32)


def decode(ids):
    return "".join([itos[i] for i in ids])


ids = encode(text)


n = int(len(ids) * 0.9)
train_ids = ids[:n]
test_ids = ids[n:]
x_train = train_ids[:-1]
y_train = train_ids[1:]
x_test = test_ids[:-1]
y_test = test_ids[1:]


B = 64

seed(0)

rng = np.random.default_rng(0)
net = Net(layers=[{'shape': (65, 65), 'activation': Activations.LINEAR}])
net.batch_size = B
net.optimizer = Optimizer(Optimizers.ADAM, lr=0.01,)
grad = Matrix((B, 65))

for i in range(3000):
    idx = rng.integers(0, len(x_train), size=B)
    x_batch = x_train[idx]
    y_batch = y_train[idx]

    x_onehot = np.eye(65, dtype=np.float32)[x_batch]

    x_mat = Matrix((B, 65), x_onehot)
    logit = net.network_forward(x_mat)
    loss = Loss.softmax_cross_entropy(logit, grad, y_batch)
    net.network_backward(grad)
    net.network_step()
    if i % 100 == 0:
        print("Loss:", loss)


T = 0.5  # temperature

current = stoi['\n']

out = [current]
eye = np.eye(65, dtype=np.float32)

for _ in range(300):
    x = Matrix((1, 65), eye[[current]])
    logit = net.network_forward(x).to_numpy()[0]
    z = logit / T
    z = z - z.max()
    p = np.exp(z.astype(np.float64))
    p = p / p.sum()
    current = rng.choice(65, p=p)
    out.append(current)

print(decode(out))
