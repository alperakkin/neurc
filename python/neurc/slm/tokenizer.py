
from collections import Counter
import numpy as np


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

    def train(self, text: str):
        ids = list(text.encode("utf-8"))
        num_merges = self.vocab_size - 256
        for i in range(num_merges):
            stats = self._get_stats(ids)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = self._merge(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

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
