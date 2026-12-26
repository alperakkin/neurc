from . import _neurc
from .matrix import Matrix
from .optimizers import Optimizer, Activations
from .embedding import Embedding
from .loss import Loss
from .utils import get_rng, set_num_threads, seed, render_progress_bar
from enum import IntEnum
from dataclasses import dataclass
import time
import math
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np


class LayerType(IntEnum):
    DENSE = 0
    ATTENTION = 1
    FFN = 2


@dataclass
class HyperParameters:
    batch_size: int = 16
    vocab_size: int | None = None
    context_len: int | None = None
    embed_dim: int | None = 32
    max_new_tokens: int = 200
    temperature: float = 0.55
    top_k: int | None = 8
    rep_penalty: float = 1.2
    number_of_threads: int = 1
    seed: int = 0
    attention_heads: int = 1
    num_attention_layers: int = 2
    hidden_dim: int = 128
    tie_weights: bool = True
    learning_rate: float = 0.001
    use_decay: bool = True
    prompt_start: str | None = "<pst>"
    prompt_end: str | None = "</pet>"
    answer_start: str | None = "<ast>"
    answer_end: str | None = "</aet>"

    def __post_init__(self) -> None:
        if self.hidden_dim is None and self.embed_dim is not None:
            self.hidden_dim = 4 * self.embed_dim


@dataclass
class Shape:
    inputs: int = 0
    outputs: int = 0
    embed_dim: int = 0
    seq_len: int = 0
    hidden_dim: int = 0
    num_heads: int = 0


class Net:
    def __init__(self, layers: list | None = None, embedding: Embedding | None = None, hyper_parameters: HyperParameters | None = None) -> None:
        self._ptr = _neurc.create_network()
        self._layers = []
        self._batch_size = 0
        self._optimizer = None
        self._last_loss = None

        self.hyper_parameters = hyper_parameters or HyperParameters()
        self._tie_weights = False
        set_num_threads(self.hyper_parameters.number_of_threads)
        seed(self.hyper_parameters.seed)
        self.__init__layers(layers)
        self._embedding = embedding
        if self._embedding is not None:
            _neurc.set_embedding(self._ptr, embedding._ptr)
            self.needs_input_grad = True

        if self._embedding is not None and self.hyper_parameters.context_len is not None:
            self.batch_size = self.hyper_parameters.batch_size * self.hyper_parameters.context_len
        else:
            self.batch_size = self.hyper_parameters.batch_size

    def __init__layers(self, layers: list | None) -> None:
        if isinstance(layers, list):
            for layer in layers:
                shape = layer.get('shape')
                activation = layer.get('activation')
                layer_type = layer.get('type', LayerType.DENSE)
                if not shape:
                    raise ValueError('Shape must be given')
                if activation is None:
                    raise ValueError('Activation must be given')
                self.add_layer(shape, activation, layer_type)

    def add_layer(self, shape: Shape, activation: Activations, layer_type: LayerType) -> None:
        c_shape = _neurc.CShape(input=shape.inputs, output=shape.outputs,
                                embed_dim=shape.embed_dim, seq_len=shape.seq_len, hidden_dim=shape.hidden_dim, num_heads=shape.num_heads)
        _neurc.add_layer(self._ptr, c_shape, activation, layer_type)
        self._layers.append({'shape': shape, 'activation': activation, 'type': layer_type})

    @property
    def input_grad(self) -> Matrix:
        node = self._ptr.contents.layers[0].contents
        if node.type == LayerType.DENSE:
            return Matrix._from_ptr(node.dense.contents.dX, owns=False)
        return Matrix._from_ptr(node.attention.contents.dX, owns=False)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        if value <= 0:
            raise ValueError("Batch size must be bigger than 0")

        _neurc.set_batch_size(self._ptr, value)
        self._batch_size = value

    @property
    def needs_input_grad(self) -> bool:
        return bool(self._ptr.contents.needs_input_grad)

    @needs_input_grad.setter
    def needs_input_grad(self, value: bool) -> None:
        self._ptr.contents.needs_input_grad = value

    @property
    def optimizer(self) -> Optimizer:
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer: Optimizer) -> None:
        _neurc.set_optimizer(self._ptr, optimizer._c)
        self._optimizer = optimizer

    def get_layer_params(self, layer: any) -> int:
        if layer.get('type') == LayerType.DENSE:
            a = layer.get('shape').input_count
            b = layer.get('shape').output_count
            return (a * b) + b
        elif layer.get('type') == LayerType.ATTENTION:
            d = layer.get('shape').embed_dim
            return 4 * ((d * d) + d) + (2 * d)
        elif layer.get('type') == LayerType.FFN:
            d = layer.get('shape').embed_dim
            h = layer.get('shape').hidden_dim
            return (d * h) + h + (h * d) + d + (2 * d)
        return 0

    @property
    def total_params(self):
        total = 0
        for layer in self._layers:
            total += self.get_layer_params(layer)
        return total

    @classmethod
    def load_model(cls, path: str) -> "Net":
        t0 = time.perf_counter()

        p = Path(path)

        model_path = str(p / "model").encode("utf-8")
        hyper_path = p / "hyperparams.neurc"
        render_progress_bar(f"Model: {path}", 1, 3, time.perf_counter() - t0, extra="Loading weights...")
        ptr = _neurc.load_model(model_path)
        if not ptr:
            raise FileNotFoundError(path)

        net = cls.__new__(cls)
        net._ptr = ptr
        net._layers = []
        net._optimizer = None
        net._tie_weights = False
        net._last_loss = None

        render_progress_bar(f"Model: {path}", 2, 3, time.perf_counter() - t0, extra="Loading hyper parameters...")
        if hyper_path.exists():
            with open(hyper_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            net.hyper_parameters = HyperParameters(**data)
        else:
            net.hyper_parameters = HyperParameters()

        c_net = ptr.contents

        if c_net.embedding:
            net._embedding = Embedding._from_ptr(c_net.embedding, owns=False)
            net.needs_input_grad = True
        else:
            net._embedding = None
        render_progress_bar(f"Model: {path}", 3, 3, time.perf_counter() - t0, extra="Loading weights...")

        for i in range(c_net.length):
            render_progress_bar(f"Model: {path}", i, c_net.length, time.perf_counter() - t0, extra="Loading layers...")
            node = c_net.layers[i].contents
            l_type = LayerType(node.type)

            if l_type == LayerType.DENSE:
                l = node.dense.contents
                net._layers.append({
                    'shape': Shape(inputs=l.input_count, outputs=l.output_count),
                    'activation': Activations(l.activation),
                    'type': l_type
                })
                if getattr(l, "is_tied", False):
                    net._tie_weights = True
            elif l_type == LayerType.ATTENTION:
                l = node.attention.contents
                net._layers.append({
                    'shape': Shape(embed_dim=l.embed_dim, seq_len=l.seq_len, num_heads=l.num_heads),
                    'activation': Activations(l.activation),
                    'type': l_type
                })
            elif l_type == LayerType.FFN:
                l = node.ffn.contents
                net._layers.append({
                    'shape': Shape(embed_dim=l.embed_dim, hidden_dim=l.hidden_dim, seq_len=l.seq_len),
                    'activation': Activations(l.activation),
                    'type': l_type
                })
        if net._embedding is not None and net.hyper_parameters.context_len is not None:
            net.batch_size = net.hyper_parameters.batch_size * net.hyper_parameters.context_len
        else:
            net.batch_size = net.hyper_parameters.batch_size
        render_progress_bar(f"Model: {path}", c_net.length+3, c_net.length+3,
                            time.perf_counter() - t0, extra="Model Loaded!", done=True)
        return net

    def save_model(self, path: str) -> None:
        t0 = time.perf_counter()
        p = Path(path)
        p.mkdir(exist_ok=True, parents=True)
        model_path = str(p / "model").encode("utf-8")
        hyper_path = p / "hyperparams.neurc"
        render_progress_bar(f"Model: {path}", 1, 2, time.perf_counter() - t0, extra="Writing weights...")
        _neurc.save_model(model_path, self._ptr)
        with open(hyper_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(asdict(self.hyper_parameters)))
        render_progress_bar(f"Model: {path}", 2, 2, time.perf_counter() - t0, extra=f"Saved!", done=True)

    def forward(self, inp: Matrix) -> Matrix:
        if self._embedding:
            inp = self._embedding.forward(inp)

        _neurc.network_forward(self._ptr, inp._ptr)
        return Matrix._from_ptr(_neurc.network_output(self._ptr), owns=False)

    def backward(self, grad: Matrix = None) -> None:
        _neurc.network_backward(self._ptr, grad._ptr)
        if self._embedding:
            self._embedding.backward(self.input_grad)

    def step(self) -> None:
        _neurc.network_step(self._ptr)
        if self._embedding is not None:
            self._embedding.step(self._ptr.contents.optimizer, self._batch_size)

    def _get_cosine_lr(self, step: int, total_steps: int, max_lr: float, min_lr: float) -> float:
        progress = step / max(total_steps, 1)
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    def tie_weights(self):
        _neurc.network_tie_weights(self._ptr, self._embedding._ptr)

    @property
    def loss(self):
        return self._last_loss

    def train(
        self,
        train_x,
        train_y,
        steps: int,
        loss_fn=Loss.softmax_cross_entropy,
        log_every: int = 1,
        use_decay: bool = False,
        tie_weights: bool = False,
        simple_ui: bool = False,
    ) -> None:
        rng = get_rng()
        if isinstance(train_x, Matrix):
            train_x = train_x.to_numpy()
        if isinstance(train_y, Matrix):
            train_y = train_y.to_numpy()

        is_token_stream = (self._embedding is not None and train_y is None)

        if self._embedding is not None:
            if is_token_stream:
                seq_len = self.hyper_parameters.context_len
                offsets = np.arange(seq_len)
                max_start = len(train_x) - seq_len - 1
                if max_start <= 0:
                    raise ValueError(f"Insufficient tokens: len={len(train_x)}, context_len={seq_len}")
            else:
                seq_len = train_x.shape[1]
                n_samples = len(train_x)

            rows_per_batch = self.batch_size // seq_len
            if tie_weights:
                self.tie_weights()
                self._tie_weights = True
        else:
            n_samples = len(train_x)
            rows_per_batch = self.batch_size

        grad = None
        start_time = time.perf_counter()
        if self.optimizer is None:
            raise ValueError("Optimizer must be set before training")
        max_lr = self.optimizer.learning_rate
        self._last_loss = float("inf")
        last_step = 0

        if log_every and not simple_ui:
            _neurc.training_ui_init()
            _neurc.print_network(self._ptr, 0, steps, float("inf"), 0)

        try:
            for i in range(steps):
                last_step = i
                if is_token_stream:
                    starts = rng.integers(0, max_start, size=rows_per_batch)
                    idx = starts[:, None] + offsets
                    x_batch = np.asarray(train_x[idx], dtype=np.uint32)
                    y_batch = np.asarray(train_x[idx + 1], dtype=np.uint32)
                else:
                    idx = rng.integers(0, n_samples, size=rows_per_batch)
                    x_batch = train_x[idx]
                    y_batch = train_y[idx]

                x_in = x_batch if self._embedding is not None else Matrix(x_batch.shape, x_batch)
                logit = self.forward(x_in)

                if grad is None:
                    grad = Matrix(logit.shape)
                loss = loss_fn(logit, grad, y_batch.reshape(-1))
                self._last_loss = float(loss)
                self.backward(grad)

                if use_decay is True:
                    new_lr = self._get_cosine_lr(
                        i, steps, max_lr=max_lr, min_lr=float(max_lr / 10)
                    )
                    _neurc.set_learning_rate(self._ptr, new_lr)
                    self.hyper_parameters.learning_rate = new_lr

                if log_every and i % log_every == 0:
                    elapsed_time = time.perf_counter() - start_time
                    if simple_ui:
                        cur_lr = float(
                            self._ptr.contents.optimizer.contents.learning_rate) if self._ptr.contents.optimizer else max_lr
                        render_progress_bar(
                            "TRAIN",
                            i,
                            steps,
                            elapsed_time,
                            extra=f"Loss: {self._last_loss:.4f} | LR: {cur_lr:.5f}",
                        )
                    else:
                        _neurc.print_network(self._ptr, i, steps, loss, elapsed_time)

                self.step()

            if log_every and simple_ui:
                render_progress_bar(
                    "TRAIN",
                    steps,
                    steps,
                    time.perf_counter() - start_time,
                    extra=f"Loss: {self._last_loss:.4f}",
                    done=True,
                )

        except KeyboardInterrupt:
            print(f"\nTraining stopped at step {last_step}.")
        finally:
            if log_every and not simple_ui:
                _neurc.training_ui_finish()

    def evaluate(self, test_x: Matrix, test_y: Matrix, metric: str = None, threshold: float = 0.5) -> dict:
        is_multi_column = self._layers[-1]['shape'].outputs > 1
        activation = self._layers[-1].get('activation')
        loss = _neurc.evaluate_mse(self._ptr, test_x._ptr, test_y._ptr)
        acc = None

        if metric == 'argmax':
            acc = _neurc.evaluate_accuracy_argmax(
                self._ptr, test_x._ptr, test_y._ptr)
        elif metric == 'threshold':
            acc = _neurc.evaluate_accuracy(
                self._ptr, test_x._ptr, test_y._ptr, threshold)
        elif metric is None:
            if not is_multi_column:
                acc = _neurc.evaluate_accuracy(
                    self._ptr, test_x._ptr, test_y._ptr, threshold)
            elif activation == Activations.SOFTMAX:
                acc = _neurc.evaluate_accuracy_argmax(
                    self._ptr, test_x._ptr, test_y._ptr)
            else:
                raise ValueError("Ambiguous output, specify metric")

        return {
            'accuracy': acc,
            'loss': loss
        }

    def predict(self, input: Matrix) -> Matrix:
        ptr = _neurc.predict(self._ptr, input._ptr)
        return Matrix._from_ptr(ptr, owns=False)

    def __str__(self):
        return f"Network:\n{self._layers}"

    __repr__ = __str__

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _neurc.destroy_network(ptr)
            self._ptr = None
