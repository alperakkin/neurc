import numpy as np
from neurc.network import Net, Activations, Optimizer, Optimizers, LayerType, Shape, HyperParameters
from neurc.loss import Loss
from neurc.embedding import Embedding
from neurc.utils import get_rng


with open("examples/SLM/embedding/input.txt", "r") as f:
    text = f.read()

vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}


def encode(s):
    return np.array([stoi[c] for c in s], dtype=np.uint32)


def decode(ids):
    return "".join([itos[i] for i in ids])


ids = encode(text)

V = len(vocab)
STEPS = 5000

hp = HyperParameters(
    batch_size=64,
    vocab_size=V,
    context_len=64,
    embed_dim=64,
    max_new_tokens=350,
    temperature=0.7,
    top_k=10,
    rep_penalty=1.2,
    number_of_threads=3,
    seed=0,
    attention_heads=4
)


n = int(len(ids) * 0.9)
train_ids = ids[:n]
test_ids = ids[n:]

embedding = Embedding(hp.vocab_size, hp.embed_dim, hp.context_len)

layers = [
    {'type': LayerType.ATTENTION, 'shape': Shape(
        embed_dim=hp.embed_dim, seq_len=hp.context_len, num_heads=hp.attention_heads), 'activation': Activations.LINEAR},
    {'type': LayerType.FFN, 'shape': Shape(
        embed_dim=hp.embed_dim, hidden_dim=hp.embed_dim * 4, seq_len=hp.context_len), 'activation': Activations.RELU},
    {'type': LayerType.ATTENTION, 'shape': Shape(
        embed_dim=hp.embed_dim, seq_len=hp.context_len, num_heads=hp.attention_heads), 'activation': Activations.LINEAR},
    {'type': LayerType.FFN, 'shape': Shape(
        embed_dim=hp.embed_dim, hidden_dim=hp.embed_dim * 4, seq_len=hp.context_len), 'activation': Activations.RELU},

    {'type': LayerType.DENSE, 'shape': Shape(
        inputs=hp.embed_dim, outputs=hp.vocab_size), 'activation': Activations.LINEAR},
]

attn_net = Net(layers=layers, embedding=embedding, hyper_parameters=hp)
attn_net.optimizer = Optimizer(Optimizers.ADAM, lr=0.003)

offsets = np.arange(hp.context_len)
starts = np.arange(len(train_ids) - hp.context_len - 1)
X_slm = train_ids[starts[:, None] + offsets]
Y_slm = train_ids[starts[:, None] + offsets + 1]

attn_net.train(X_slm, Y_slm, steps=STEPS, loss_fn=Loss.softmax_cross_entropy,
               log_every=50, use_decay=True, tie_weights=True)


def generate(prompt: str, max_new_tokens: int = hp.max_new_tokens, temperature: float = hp.temperature, top_k: int = hp.top_k, rep_penalty: float = hp.rep_penalty) -> str:
    rng = get_rng()
    prompt_ids = [stoi[ch] for ch in prompt if ch in stoi]
    pad_id = stoi.get('\n', 0)

    if len(prompt_ids) < hp.context_len:
        context = [pad_id] * (hp.context_len - len(prompt_ids)) + prompt_ids
    else:
        context = prompt_ids[-hp.context_len:]

    out = list(prompt_ids)

    for _ in range(max_new_tokens):
        x_ctx = np.array([context], dtype=np.uint32)
        logit = attn_net.forward(x_ctx).to_numpy()[-1].astype(np.float64)

        for prev_id in set(out[-50:]):
            if logit[prev_id] > 0:
                logit[prev_id] /= rep_penalty
            else:
                logit[prev_id] *= rep_penalty

        logit = logit / temperature

        if top_k is not None and top_k < hp.vocab_size:
            top_indices = np.argpartition(logit, -top_k)[-top_k:]
            filtered = np.full_like(logit, -np.inf)
            filtered[top_indices] = logit[top_indices]
            logit = filtered

        logit -= np.max(logit)
        p = np.exp(logit)
        p /= p.sum()

        next_id = int(rng.choice(hp.vocab_size, p=p))
        out.append(next_id)
        context = context[1:] + [next_id]

    return decode(out)


user_input = "All:\nWe know't, we know't."
reply = generate(user_input)
print(f"{reply}")

attn_net.save_model("data/slm")
