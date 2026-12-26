import time
import os
from neurc.matrix import Matrix
import numpy as np
from neurc.network import Net, Activations, LayerType, Shape, HyperParameters
from neurc.optimizers import Optimizers, Optimizer
from neurc.loss import Loss
from neurc.embedding import Embedding
from neurc.utils import get_rng
from neurc.slm.tokenizer import BPETokenizer

with open("examples/SLM/embedding/input.txt", "r") as f:
    text = f.read()


tokenizer = BPETokenizer(vocab_size=512)

tokenizer.train(text)
tokenizer.save(f"data/bpe_tokenizer")
tokenizer.load(f"data/bpe_tokenizer")

V = tokenizer.vocab_size
STEPS = 5000

hp = HyperParameters(
    batch_size=32,
    vocab_size=V,
    context_len=128,
    embed_dim=128,
    max_new_tokens=350,
    temperature=0.7,
    top_k=10,
    rep_penalty=1.0,
    number_of_threads=4,
    seed=0,
    attention_heads=4
)

ids = tokenizer.encode(text)

ids.tofile("data/train_ids.bin")

tokens = np.memmap(
    "data/train_ids.bin",
    dtype=np.uint16,
    mode="r",
)
n = int(len(ids) * 0.9)
train_ids = ids[:n]
test_ids = ids[n:]

embedding = Embedding(hp.vocab_size, hp.embed_dim, hp.context_len)


layers = [
    {'type': LayerType.ATTENTION, 'shape': Shape(
        embed_dim=hp.embed_dim, seq_len=hp.context_len, num_heads=hp.attention_heads), 'activation': Activations.LINEAR},
    {'type': LayerType.FFN, 'shape': Shape(
        embed_dim=hp.embed_dim, hidden_dim=hp.embed_dim * 4, seq_len=hp.context_len), 'activation': Activations.GELU},
    {'type': LayerType.ATTENTION, 'shape': Shape(
        embed_dim=hp.embed_dim, seq_len=hp.context_len, num_heads=hp.attention_heads), 'activation': Activations.LINEAR},
    {'type': LayerType.FFN, 'shape': Shape(
        embed_dim=hp.embed_dim, hidden_dim=hp.embed_dim * 4, seq_len=hp.context_len), 'activation': Activations.GELU},

    {'type': LayerType.DENSE, 'shape': Shape(
        inputs=hp.embed_dim, outputs=hp.vocab_size), 'activation': Activations.LINEAR},
]

attn_net = Net(layers=layers, embedding=embedding, hyper_parameters=hp)
attn_net.optimizer = Optimizer(Optimizers.ADAM, lr=0.005)

offsets = np.arange(hp.context_len)
starts = np.arange(len(train_ids) - hp.context_len - 1)
X_slm = train_ids[starts[:, None] + offsets]
Y_slm = train_ids[starts[:, None] + offsets + 1]


attn_net.train(X_slm, Y_slm, steps=STEPS, loss_fn=Loss.softmax_cross_entropy,
               log_every=10, use_decay=True, tie_weights=True, simple_ui=False)


attn_net.save_model("data/slm")

loaded = Net.load_model("data/slm")


def generate(network: Net, tokenizer: BPETokenizer, prompt: str, max_new_tokens: int = hp.max_new_tokens, temperature: float = hp.temperature, top_k: int = hp.top_k, rep_penalty: float = hp.rep_penalty) -> str:
    rng = get_rng()
    prompt_ids = list(tokenizer.encode(prompt, show_progress=False))
    pad_id = int(tokenizer.encode("\n", show_progress=False)[0])

    if len(prompt_ids) < network.hyper_parameters.context_len:
        context = [pad_id] * (network.hyper_parameters.context_len - len(prompt_ids)) + prompt_ids
    else:
        context = prompt_ids[-network.hyper_parameters.context_len:]

    out = list(prompt_ids)

    for _ in range(max_new_tokens):
        x_ctx = np.array([context], dtype=np.uint32)
        logit = network.forward(x_ctx).to_numpy()[-1].astype(np.float64)

        for prev_id in set(out[-50:]):
            if logit[prev_id] > 0:
                logit[prev_id] /= rep_penalty
            else:
                logit[prev_id] *= rep_penalty

        logit = logit / temperature

        if top_k is not None and top_k < network.hyper_parameters.vocab_size:
            top_indices = np.argpartition(logit, -top_k)[-top_k:]
            filtered = np.full_like(logit, -np.inf)
            filtered[top_indices] = logit[top_indices]
            logit = filtered

        logit -= np.max(logit)
        p = np.exp(logit)
        p /= p.sum()

        next_id = int(rng.choice(network.hyper_parameters.vocab_size, p=p))
        out.append(next_id)
        context = context[1:] + [next_id]

    return tokenizer.decode(out)


user_input = "All:\nWe know't, we know't."
print("Trained Response:")
reply = generate(attn_net, tokenizer, user_input)
print(f"{reply}")
print("Pretrained Response:")
reply = generate(loaded, tokenizer, user_input)
print(f"{reply}")
