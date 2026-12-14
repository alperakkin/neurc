# Using 1.1 Mb input file from karpathy
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt


import numpy as np
from neurc.matrix import Matrix
from neurc.network import Net, Activations, Optimizer, Optimizers
from neurc.loss import Loss
from neurc.embedding import Embedding
from neurc.utils import seed

with open("examples/SLM/embedding/input.txt", "r") as f:
    text = f.read()


augmented_blocks = []
for block in text.strip().split("\n\n"):
    augmented_blocks.append(block)
    lines = block.split("\n")
    if len(lines) == 2 and lines[0].startswith("Soru: "):
        q_raw = lines[0][6:]
        # Küçük harfli ve '?' işaretsiz varyasyon ekle
        q_lower_no_punct = q_raw.lower().rstrip("?.!")
        augmented_blocks.append(f"Soru: {q_lower_no_punct}\n{lines[1]}")

text = "\n\n".join(augmented_blocks) + "\n\n"

vocab = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}


def encode(s):
    return np.array([stoi[c] for c in s], dtype=np.uint32)


def decode(ids):
    return "".join([itos[i] for i in ids])


ids = encode(text)

# Hyper Params
V = len(vocab)  # Vocabulary Size
C = 20    # Context Window
D = 24   # Embedding Size
H = 256  # Hidden Layers Neuron Count
B = 64   # Batch Size
T = 0.5  # temperature
EPOCHS = 50000

n = int(len(ids) * 0.9)
train_ids = ids[:n]
test_ids = ids[n:]

embedding = Embedding(V, D)

seed(0)
rng = np.random.default_rng(0)

layers_original = [
    {'shape': (C*D, H), 'activation': Activations.TANH},
    {'shape': (H, V), 'activation': Activations.LINEAR},
]

layers_trial = [{'shape': (C * D, 192), 'activation': Activations.RELU},
                {'shape': (192, 128),   'activation': Activations.RELU},
                {'shape': (128, V),     'activation': Activations.LINEAR}]


mlp_net = Net(layers=layers_original, embedding=embedding)
mlp_net.batch_size = B
mlp_net.optimizer = Optimizer(Optimizers.ADAM, lr=0.003)
grad = Matrix((B, V))
offsets = np.arange(C)


current = stoi['\n']

out = [current]
eye = np.eye(65, dtype=np.float32)

#  Training
for i in range(EPOCHS):
    idx = rng.integers(0, len(train_ids) - C, size=B)
    x_batch = train_ids[idx[:, None] + offsets]  # (B, 8)
    y_batch = train_ids[idx + C]                 # (B,)

    logit = mlp_net.forward(x_batch)
    loss = Loss.softmax_cross_entropy(logit, grad, y_batch)
    mlp_net.backward(grad)
    mlp_net.step()
    if EPOCHS > 35000:
        mlp_net.optimizer.learning_rate = 0.001

    if i % 100 == 0:
        print(f"Step {i:4d} | Loss: {loss:.4f}")


def generate(prompt: str, max_new_tokens: int = 300, temperature: float = 0.75, top_k: int = 8, rep_penalty: float = 1.2) -> str:
    prompt_ids = [stoi[ch] for ch in prompt if ch in stoi]
    pad_id = stoi.get('\n', 0)

    if len(prompt_ids) < C:
        context = [pad_id] * (C - len(prompt_ids)) + prompt_ids
    else:
        context = prompt_ids[-C:]

    out = list(prompt_ids)

    for _ in range(max_new_tokens):
        x_ctx = np.array([context], dtype=np.uint32)
        logit = mlp_net.forward(x_ctx).to_numpy()[0].astype(np.float64)

        for prev_id in set(out[-50:]):
            if logit[prev_id] > 0:
                logit[prev_id] /= rep_penalty
            else:
                logit[prev_id] *= rep_penalty

        logit = logit / temperature

        if top_k is not None and top_k < V:
            top_indices = np.argpartition(logit, -top_k)[-top_k:]
            filtered = np.full_like(logit, -np.inf)
            filtered[top_indices] = logit[top_indices]
            logit = filtered

        logit -= np.max(logit)
        p = np.exp(logit)
        p /= p.sum()

        next_id = int(rng.choice(V, p=p))
        out.append(next_id)
        context = context[1:] + [next_id]

    return decode(out)


def normalize_prompt(text: str) -> str:
    text = text.strip()
    if not text:
        return text

    tr_map = {"i": "İ", "ı": "I", "ğ": "Ğ", "ü": "Ü", "ş": "Ş", "ö": "Ö", "ç": "Ç"}
    first = tr_map.get(text[0], text[0].upper())
    text = first + text[1:]

    lower = text.lower()
    question_words = ("kim", "ne", "nasıl", "naber", "neden", "nerede", "kaç", "mı", "mi", "mu", "mü", "misin", "musun")
    if not text.endswith(("?", "!", ".")) and any(w in lower for w in question_words):
        text += "?"

    return text


def generate_chat(user_message: str, max_new_tokens: int = 200, temperature: float = 0.6, top_k: int = 6) -> str:
    formatted_prompt = f"\n\nSoru: {user_message.strip()}\nCevap:"
    prompt_ids = [stoi[ch] for ch in formatted_prompt if ch in stoi]
    space_id = stoi.get(' ', 0)
    context = ([space_id] * (C - len(prompt_ids)) + prompt_ids) if len(prompt_ids) < C else prompt_ids[-C:]

    if len(prompt_ids) < C:
        context = [space_id] * (C - len(prompt_ids)) + prompt_ids
    else:
        context = prompt_ids[-C:]

    generated_ids = []

    for _ in range(max_new_tokens):
        x_ctx = np.array([context], dtype=np.uint32)  # (1, C)
        logit = mlp_net.forward(x_ctx).to_numpy()[0].astype(np.float64)

        logit = logit / temperature

        if top_k is not None and top_k < V:
            top_indices = np.argpartition(logit, -top_k)[-top_k:]
            filtered = np.full_like(logit, -np.inf)
            filtered[top_indices] = logit[top_indices]
            logit = filtered

        logit -= np.max(logit)
        p = np.exp(logit)
        p /= p.sum()

        next_id = int(rng.choice(V, p=p))
        if next_id == stoi['\n']:
            break
        generated_ids.append(next_id)
        context = context[1:] + [next_id]

        if len(generated_ids) >= 2 and decode(generated_ids[-2:]) == "\n\n":
            break

    return decode(generated_ids).strip()


print("\nChat is ready! Press 'q' to quit")
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in {"q", "quit", "exit"}:
        break
    if not user_input:
        continue
    reply = generate_chat(user_input, max_new_tokens=300, temperature=0.5, top_k=5)
    print(f"Bot: {reply}")
