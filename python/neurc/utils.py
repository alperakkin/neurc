import numpy as np
from .import _neurc
import sys
import shutil

_rng = np.random.default_rng(0)


def seed(value: int) -> None:
    global _rng
    _neurc.seed(value)
    np.random.seed(value)
    _rng = np.random.default_rng(value)


def set_num_threads(n: int) -> None:
    _neurc.set_num_threads(n)


def get_num_threads() -> int:
    return _neurc.get_num_threads()


def get_rng() -> np.random.Generator:
    return _rng


def render_progress_bar(
    label: str,
    step: int,
    total: int,
    elapsed: float,
    extra: str = "",
    bar_width: int = 20,
    done: bool = False,
) -> None:
    progress = 1.0 if done else (step / total if total > 0 else 1.0)
    filled = int(progress * bar_width)
    bar = "█" * filled + "░" * (bar_width - filled)

    cols = shutil.get_terminal_size((120, 20)).columns

    if done:
        tail = f" | {extra}" if extra else ""
        line = f"[{label}] [{bar}] 100.0% ({step}/{total}) | Time: {elapsed:5.2f}s{tail}"
        sys.stdout.write(f"\r{line.ljust(cols - 1)}\n")
    else:
        eta = (elapsed / step) * (total - step) if step > 0 else 0.0
        tail = f" | {extra}" if extra else f" | ETA: {eta:4.1f}s"
        line = f"[{label}] [{bar}] {progress*100:5.1f}% ({step}/{total}) | Time: {elapsed:5.2f}s{tail}"
        sys.stdout.write(f"\r{line[:cols - 1].ljust(cols - 1)}")

    sys.stdout.flush()
