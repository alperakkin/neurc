from collections import Counter, defaultdict
import numpy as np
import json
import re
import time
from pathlib import Path
from ..utils import render_progress_bar

_PRE_TOKEN_RE = re.compile(r"\s?\S+|\s+")


class BPETokenizer:
    def __init__(self, vocab_size: int = 256, special_tokens: list[str] | None = None) -> None:
        self.merges = {}
        self.vocab_size = vocab_size
        self.special_tokens: dict[str, int] = {}
        self.special_token_ids: set[int] = set()
        self._special_re = None

        special_tokens = special_tokens or []
        if vocab_size < 256 + len(special_tokens):
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")

        self.vocab = {i: bytes([i]) for i in range(256)}
        self._register_special_tokens(special_tokens)

    def _register_special_tokens(self, tokens: list[str]) -> None:
        self.special_tokens = {}
        self.special_token_ids = set()
        for i, tok in enumerate(tokens):
            tok_id = 256 + i
            self.special_tokens[tok] = tok_id
            self.special_token_ids.add(tok_id)
            self.vocab[tok_id] = tok.encode("utf-8")

        if tokens:
            pattern = "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True))
            self._special_re = re.compile(f"({pattern})")
        else:
            self._special_re = None

    def _split_special(self, text: str) -> list[str]:
        if not self._special_re:
            return [text]
        return [part for part in self._special_re.split(text) if part]

    def _pretokenize(self, text: str) -> list[str]:
        return _PRE_TOKEN_RE.findall(text)

    def _merge(self, ids: list | tuple, pair: tuple, new_id: int) -> list:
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
        t0 = time.perf_counter()
        chunks = []
        for part in self._split_special(text):
            if part in self.special_tokens:
                continue
            chunks.extend(self._pretokenize(part))

        word_freqs = Counter(tuple(c.encode("utf-8")) for c in chunks)

        start_len = sum(len(w) * f for w, f in word_freqs.items())
        cur_len = start_len
        base_id = 256 + len(self.special_tokens)
        num_merges = self.vocab_size - base_id

        stats = defaultdict(int)
        pair_to_words = defaultdict(set)

        for word, freq in word_freqs.items():
            for j in range(len(word) - 1):
                pair = (word[j], word[j + 1])
                stats[pair] += freq
                pair_to_words[pair].add(word)

        for i in range(num_merges):
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            if stats[best_pair] <= 0:
                break

            new_id = base_id + i
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            affected_words = list(pair_to_words.pop(best_pair, ()))
            for old_word in affected_words:
                freq = word_freqs.pop(old_word, 0)
                if freq == 0:
                    continue

                for j in range(len(old_word) - 1):
                    p = (old_word[j], old_word[j + 1])
                    stats[p] -= freq
                    if stats[p] <= 0:
                        stats.pop(p, None)
                    if p != best_pair:
                        pair_to_words[p].discard(old_word)

                new_word = tuple(self._merge(old_word, best_pair, new_id))
                cur_len -= (len(old_word) - len(new_word)) * freq
                word_freqs[new_word] += freq

                for j in range(len(new_word) - 1):
                    p = (new_word[j], new_word[j + 1])
                    stats[p] += freq
                    pair_to_words[p].add(new_word)

            step = i + 1
            if step % log_every == 0 or step == num_merges:
                self._render_bpe_dashboard(
                    step, num_merges, start_len, cur_len,
                    new_id, self.vocab[new_id], time.perf_counter() - t0
                )
        print()

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str, log_every: int = 1000, show_progress: bool = True) -> np.ndarray:
        t0 = time.perf_counter()
        parts = self._split_special(text)
        total_items = []
        for part in parts:
            if part in self.special_tokens:
                total_items.append((True, part))
            else:
                for chunk in self._pretokenize(part):
                    total_items.append((False, chunk))

        total = len(total_items)
        start_len = 0
        cache = {}
        out_ids = []

        if show_progress and total == 0:
            render_progress_bar("BPE ENCODE", 0, 0, time.perf_counter() - t0, done=True)

        for i, (is_special, item) in enumerate(total_items, start=1):
            if is_special:
                out_ids.append(self.special_tokens[item])
                if show_progress:
                    start_len += len(item.encode("utf-8"))
            else:
                cached = cache.get(item)
                if cached is None:
                    chunk_bytes = item.encode("utf-8")
                    cached = self._encode_chunk(chunk_bytes)
                    cache[item] = cached
                    if show_progress:
                        start_len += len(chunk_bytes)
                elif show_progress:
                    start_len += len(item.encode("utf-8"))

                out_ids.extend(cached)

            if show_progress and (i % log_every == 0 or i == total):
                elapsed = time.perf_counter() - t0
                ratio = start_len / len(out_ids) if out_ids else 1.0
                render_progress_bar(
                    "BPE ENCODE",
                    i,
                    total,
                    elapsed,
                    extra=f"Cache:{len(cache)} {ratio:.2f}x",
                    bar_width=20,
                    done=(i == total),
                )

        return np.array(out_ids, dtype=np.uint32)

    def decode(self, ids: list, skip_special_tokens: bool = False) -> str:
        special_ids = set(self.special_tokens.values()) if skip_special_tokens else set()
        byte_arr = [
            self.vocab[int(i)]
            for i in ids
            if int(i) not in special_ids
        ]
        return b"".join(byte_arr).decode("utf-8", errors="replace")

    def save(self, path: str, log_every: int = 10) -> None:
        p = Path(path)
        if p.suffix == ".json":
            token_path = p
            p.parent.mkdir(parents=True, exist_ok=True)
        else:
            p.mkdir(parents=True, exist_ok=True)
            token_path = p / "tokenizer.json"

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
            json.dump({
                'vocab_size': self.vocab_size,
                'special_tokens': list(self.special_tokens.keys()),
                'merges': json_list,
            }, f)

        render_progress_bar(
            "BPE SAVE", total, total, time.perf_counter() - t0,
            extra=f"Saved: {token_path}", done=True
        )

    def load(self, path: str, log_every: int = 10) -> None:
        t0 = time.perf_counter()
        with open(str(path), "r", encoding="utf-8") as f:
            data = json.load(f)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab_size = data['vocab_size']
        self._register_special_tokens(data.get('special_tokens', []))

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
            extra=f"Loaded: {path}", done=True
        )
