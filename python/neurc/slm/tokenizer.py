
from collections import Counter
import numpy as np
import json
import time
from ..utils import render_progress_bar
from pathlib import Path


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
        ratio = start_len / cur_len if cur_len > 0 else 1.0
        eta = (elapsed / step) * (total - step) if step > 0 else 0.0
        tok_preview = repr(token_bytes.decode("utf-8", errors="replace"))[:10]

        render_progress_bar(
            "BPE TRAIN", step, total, elapsed,
            extra=f"ID:{new_id:<4} {tok_preview:<10} {ratio:.2f}x ETA:{eta:4.1f}s",
            bar_width=20,
        )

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

    def encode(self, text: str, log_every: int = 10, show_progress: bool = True) -> np.ndarray:
        ids = list(text.encode("utf-8"))
        start_len = len(ids)
        total = len(self.merges)
        t0 = time.perf_counter()
        step = 0

        if show_progress and total == 0:
            render_progress_bar("BPE ENCODE", 0, 0, time.perf_counter() - t0, done=True)

        while len(ids) >= 2:
            stats = self._get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            new_id = self.merges[pair]
            ids = self._merge(ids, pair, new_id)
            step += 1

            if show_progress and (step % log_every == 0 or step == total):
                elapsed = time.perf_counter() - t0
                ratio = start_len / len(ids) if len(ids) > 0 else 1.0
                render_progress_bar(
                    "BPE ENCODE",
                    step,
                    total,
                    elapsed,
                    extra=f"ID:{new_id:<4} {ratio:.2f}x",
                    bar_width=20,
                )

        if show_progress and total > 0:
            ratio = start_len / len(ids) if len(ids) > 0 else 1.0
            render_progress_bar(
                "BPE ENCODE",
                total,
                total,
                time.perf_counter() - t0,
                extra=f"Len:{len(ids)} ({ratio:.2f}x)",
                bar_width=20,
                done=True,
            )

        return np.array(ids, dtype=np.uint32)

    def decode(self, ids: list) -> str:
        byte_arr = []
        for i in ids:
            byte_arr.append(self.vocab[int(i)])
        return b"".join(byte_arr).decode("utf-8", errors="replace")

    def save(self, path: str, log_every: int = 10) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        token_path = p / f"token_{self.vocab_size}.json"
        t0 = time.perf_counter()
        items = list(self.merges.items())
        total = len(items)
        json_list = []

        if total == 0:
            render_progress_bar("BPE SAVE", 0, 0, time.perf_counter() - t0)
        else:
            for i, (k, v) in enumerate(items, start=1):
                json_list.append([list(k), v])
                if i % log_every == 0 or i == total:
                    render_progress_bar("BPE SAVE", i, total, time.perf_counter() - t0)

        with open(str(token_path), "w", encoding="utf-8") as f:
            json.dump({'vocab_size': self.vocab_size, 'merges': json_list}, f)

        render_progress_bar(
            "BPE SAVE", total, total, time.perf_counter() - t0,
            extra=f"Saved: {token_path}", done=True
        )

    def load(self, path: str, log_every: int = 10) -> None:
        p = Path(path)
        token_path = p / f"token_{self.vocab_size}.json"
        t0 = time.perf_counter()
        with open(str(token_path), "r", encoding="utf-8") as f:
            data = json.load(f)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab_size = data['vocab_size']

        merges = data['merges']
        total = len(merges)

        if total == 0:
            render_progress_bar("BPE LOAD", 0, 0, time.perf_counter() - t0)
        else:
            for i, item in enumerate(merges, start=1):
                a, b = item[0]
                new_id = item[1]
                self.merges[(a, b)] = new_id
                self.vocab[new_id] = self.vocab[a] + self.vocab[b]
                if i % log_every == 0 or i == total:
                    render_progress_bar("BPE LOAD", i, total, time.perf_counter() - t0)

        render_progress_bar(
            "BPE LOAD", total, total, time.perf_counter() - t0,
            extra=f"Loaded: {token_path}", done=True
        )
