from . import _neurc
from .matrix import Matrix


class DataLoader:
    def __init__(self, path: str = None, label_position: int = 0, one_hot: bool = False, number_of_classes: int = 1, x_scale: float = 1.0) -> None:
        self.path = path
        self._ptr = _neurc.create_dataloader(path.encode("utf-8"), label_position, one_hot, number_of_classes, x_scale)

    def __repr__(self) -> str:
        return f"DataLoader (path={self.path})"

    @property
    def splitted(self) -> tuple[Matrix, Matrix, Matrix, Matrix]:
        if not self._ptr:
            raise ImportError("Dataloader could not be imported properly")

        contents = self._ptr.contents
        train_x = Matrix._from_ptr(contents.train_x)
        train_y = Matrix._from_ptr(contents.train_y)
        test_x = Matrix._from_ptr(contents.test_x)
        test_y = Matrix._from_ptr(contents.test_y)
        return (train_x, train_y, test_x, test_y)

    __str__ = __repr__

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _neurc.destroy_dataloader(ptr)
            self._ptr = None
