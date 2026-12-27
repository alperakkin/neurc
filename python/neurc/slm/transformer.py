from pathlib import Path
import numpy as np
from ..network import Net, HyperParameters, LayerType, Shape, Activations
from .tokenizer import BPETokenizer
from ..optimizers import Optimizer, Optimizers
from ..embedding import Embedding
from ..loss import Loss, Losses
from ..utils import get_rng


class Transformer:
    def __init__(
        self,
        model: str = "neurc-transformer",
        network: Net | None = None,
        tokenizer: BPETokenizer | None = None,
        embedding: Embedding | None = None,
        hyper_parameters: HyperParameters | None = None,
        cache_tokens: bool = True

    ) -> None:
        self.model_name = model
        self.hyper_parameters = hyper_parameters or HyperParameters()
        self.cache_tokens = cache_tokens
        self._cached_tokens = None

        if tokenizer is None:
            if self.hyper_parameters.vocab_size is None:
                self.hyper_parameters.vocab_size = self.hyper_parameters.vocab_size
            self.tokenizer = BPETokenizer(self.hyper_parameters.vocab_size)
        else:
            self.tokenizer = tokenizer
            if self.hyper_parameters.vocab_size is None:
                self.hyper_parameters.vocab_size = self.tokenizer.vocab_size

        if network is None:
            if embedding is None:
                self.embedding = Embedding(
                    self.hyper_parameters.vocab_size,
                    self.hyper_parameters.embed_dim,
                    self.hyper_parameters.context_len,
                )
            else:
                self.embedding = embedding

            layers = []
            for _ in range(self.hyper_parameters.num_attention_layers):
                layers.extend([
                    {
                        "type": LayerType.ATTENTION,
                        "shape": Shape(
                            embed_dim=self.hyper_parameters.embed_dim,
                            seq_len=self.hyper_parameters.context_len,
                            num_heads=self.hyper_parameters.attention_heads,
                        ),
                        "activation": Activations.LINEAR,
                    },
                    {
                        "type": LayerType.FFN,
                        "shape": Shape(
                            embed_dim=self.hyper_parameters.embed_dim,
                            hidden_dim=self.hyper_parameters.hidden_dim,
                            seq_len=self.hyper_parameters.context_len,
                        ),
                        "activation": Activations.GELU,
                    },
                ])
            layers.append({
                "type": LayerType.DENSE,
                "shape": Shape(
                    inputs=self.hyper_parameters.embed_dim,
                    outputs=self.hyper_parameters.vocab_size,
                ),
                "activation": Activations.LINEAR,
            })

            self.net = Net(
                layers=layers,
                embedding=self.embedding,
                hyper_parameters=self.hyper_parameters,
            )
        else:
            self.net = network
            self.embedding = getattr(network, "embedding", embedding)

        self.net.optimizer = Optimizer(Optimizers.ADAM, lr=hyper_parameters.learning_rate)

    @staticmethod
    def _get_paths(model_name: str | Path) -> tuple[Path, Path, Path, Path]:
        base = Path(model_name)
        return base, base / "model", base / "tokenizer", base / "tokens.bin"

    @classmethod
    def load_pretrained(cls, model: str = "neurc-transformer") -> "Transformer":
        base, model_path, tok_path, cache_path = cls._get_paths(model)
        tokenizer = BPETokenizer()
        tokenizer.load(str(tok_path / f"tokenizer.json"))
        network = Net.load_model(str(model_path))

        transformer = cls.__new__(cls)
        transformer.model_name = model
        transformer.tokenizer = tokenizer
        transformer.net = network
        transformer.hyper_parameters = network.hyper_parameters
        transformer.embedding = getattr(network, "embedding", None)
        transformer.net.optimizer = Optimizer(
            Optimizers.ADAM, lr=transformer.hyper_parameters.learning_rate
        )
        transformer.cache_tokens = cache_path.exists()
        transformer._cached_tokens = None

        if transformer.cache_tokens:
            transformer.load_cached_tokens()
        return transformer

    def load_cached_tokens(self, cache_token_path: str | Path | None = None) -> None:
        if cache_token_path is None:
            _, _, _, cache_token_path = self._get_paths(self.model_name)
        self._cached_tokens = np.memmap(
            cache_token_path,
            dtype=np.uint32,
            mode="r",
        )

    def save(self, path: str | None = None, save_tokenizer: bool = False) -> None:
        target_name = path or self.model_name
        base, model_path, tok_path, cache_path = self._get_paths(target_name)
        base.mkdir(parents=True, exist_ok=True)

        if save_tokenizer or not tok_path.exists():
            self.tokenizer.save(str(tok_path))

        self.net.save_model(str(model_path))

        cache_missing_or_empty = (not cache_path.exists()) or (cache_path.stat().st_size == 0)
        if cache_missing_or_empty and self.cache_tokens and self._cached_tokens is not None:
            if not isinstance(self._cached_tokens, np.memmap):
                self._cached_tokens.tofile(str(cache_path))

    def train(self, text: str, epochs: int, from_cache: bool = False, simple_ui=False) -> None:
        tokens = None
        if from_cache:
            if self._cached_tokens is None:
                self.load_cached_tokens()
            tokens = self._cached_tokens
        elif not from_cache:
            if len(self.tokenizer.merges) == 0 and self.hyper_parameters.vocab_size > 256 + len(self.tokenizer.special_tokens):
                self.tokenizer.train(text)
            tokens = self.tokenizer.encode(text)
            if self.cache_tokens:
                self._cached_tokens = tokens

        n = int(len(tokens) * 0.9)
        train_tokens = tokens[:n]
        self.net.train(
            train_tokens,
            None,
            steps=epochs,
            loss_fn=Loss.softmax_cross_entropy,
            log_every=10,
            use_decay=True,
            tie_weights=True,
            simple_ui=simple_ui,
        )

    def generate(self, prompt: str, context_len: int = None, max_new_tokens: int = None, temperature: float = None, top_k: float = None, rep_penalty: float = None) -> str:
        rng = get_rng()
        hp = self.hyper_parameters
        input_text = f"{hp.prompt_start or ''}{prompt}{hp.prompt_end or ''}{hp.answer_start or ''}"
        prompt_ids = list(self.tokenizer.encode(input_text, show_progress=False))

        stop_id = None
        if hp.answer_end:
            stop_id = self.tokenizer.special_tokens.get(hp.answer_end)

        pad_id = int(self.tokenizer.encode("\n", show_progress=False)[0])

        if context_len is None:
            context_len = self.hyper_parameters.context_len
        if max_new_tokens is None:
            max_new_tokens = self.hyper_parameters.max_new_tokens
        if temperature is None:
            temperature = self.hyper_parameters.temperature
        if top_k is None:
            top_k = self.hyper_parameters.top_k
        if rep_penalty is None:
            rep_penalty = self.hyper_parameters.rep_penalty

        if len(prompt_ids) < context_len:
            context = [pad_id] * (context_len - len(prompt_ids)) + prompt_ids
        else:
            context = prompt_ids[-context_len:]

        out = list(prompt_ids)

        for _ in range(max_new_tokens):
            x_ctx = np.array([context], dtype=np.uint32)
            logit = self.net.forward(x_ctx).to_numpy()[-1].astype(np.float64)

            for prev_id in set(out[-50:]):
                if logit[prev_id] > 0:
                    logit[prev_id] /= rep_penalty
                else:
                    logit[prev_id] *= rep_penalty

            logit = logit / temperature

            if top_k is not None and top_k < self.net.hyper_parameters.vocab_size:
                top_indices = np.argpartition(logit, -top_k)[-top_k:]
                filtered = np.full_like(logit, -np.inf)
                filtered[top_indices] = logit[top_indices]
                logit = filtered

            logit -= np.max(logit)
            p = np.exp(logit)
            p /= p.sum()

            next_id = int(rng.choice(self.net.hyper_parameters.vocab_size, p=p))
            out.append(next_id)
            context = context[1:] + [next_id]

        return self.tokenizer.decode(out, skip_special_tokens=True)
