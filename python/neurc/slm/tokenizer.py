
from collections import Counter
import numpy as np
import json
import sys
import time

with open("examples/SLM/embedding/input.txt", "r") as f:
    text = f.read()


class BPETokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.merges = {}
        if vocab_size < 256:
            raise ValueError("Vocab Size must be higher than 255")
        self.vocab_size = vocab_size
        self.vocab = {i: bytes([i]) for i in range(256)}

    def _get_stats(self, ids: list) -> dict:
        return Counter(zip(ids, ids[1:]))

    def _merge(self, ids: list, pair: list, new_id: int) -> list:
        merged = []
        i = 0
        n = len(ids)
        a, b = pair
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def _render_bpe_dashboard(self, step: int, total: int, start_len: int, cur_len: int,
                              new_id: int, token_bytes: bytes, elapsed: float) -> None:
        progress = step / total if total > 0 else 1.0
        bar_width = 30
        filled = int(progress * bar_width)
        bar = "█" * filled + "░" * (bar_width - filled)

        ratio = start_len / cur_len if cur_len > 0 else 1.0
        eta = (elapsed / step) * (total - step) if step > 0 else 0.0
        tok_preview = repr(token_bytes.decode("utf-8", errors="replace"))

        sys.stdout.write(
            f"\r[BPE] [{bar}] {progress*100:5.1f}% ({step}/{total}) | "
            f"ID: {new_id:<4} {tok_preview:<12} | "
            f"Len: {cur_len:<7} ({ratio:.2f}x) | "
            f"ETA: {eta:5.1f}s   "
        )
        sys.stdout.flush()

    def train(self, text: str, log_every: int = 1) -> None:
        ids = list(text.encode("utf-8"))
        start_len = len(ids)
        num_merges = self.vocab_size - 256
        t0 = time.perf_counter()

        for i in range(num_merges):
            stats = self._get_stats(ids)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = self._merge(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            step = i + 1
            if step % log_every == 0 or step == num_merges:
                self._render_bpe_dashboard(
                    step, num_merges, start_len, len(ids),
                    new_id, self.vocab[new_id], time.perf_counter() - t0
                )
        print()

    def encode(self, text: str) -> np.ndarray:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            new_id = self.merges[pair]
            ids = self._merge(ids, pair, new_id)
        return np.array(ids, dtype=np.uint32)

    def decode(self, ids: list) -> str:
        byte_arr = []
        for i in ids:
            byte_arr.append(self.vocab[int(i)])
        return b"".join(byte_arr).decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        tokenizer = {'vocab_size': self.vocab_size}
        json_list = []
        for k, v in self.merges.items():
            json_list.append([list(k), v])
        tokenizer.update({'merges': json_list})
        with open(f"{path}.json", "w", encoding="utf-8") as f:
            f.write(json.dumps(tokenizer))

    def load(self, path: str) -> None:
        with open(f"{path}.json", "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab_size = data['vocab_size']
        for items in data['merges']:
            a, b = items[0]
            new_id = items[1]
            self.merges[(a, b)] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
