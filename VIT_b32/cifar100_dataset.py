"""Read a local CIFAR-100 archive in its original Python batch format."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


CIFAR100_IMAGE_SIZE = 32
CIFAR100_NUM_CLASSES = 100


def resolve_cifar100_data_dir(path: Path) -> Path:
    """Find CIFAR-100 under either the dataset directory or its parent."""
    path = path.expanduser()
    candidates = [
        path,
        path / "cifar-100",
        path / "cifar-100-python",
        path / "cifar100",
    ]
    checked: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in checked:
            continue
        checked.add(resolved)
        if all((resolved / filename).is_file() for filename in ("train", "test", "meta")):
            return resolved

    raise FileNotFoundError(
        "Could not find CIFAR-100 under "
        f"'{path}'. Expected train, test, and meta in the directory "
        "(or in cifar-100/, cifar-100-python/, or cifar100/)."
    )


def _load_pickle(path: Path) -> dict[object, object]:
    try:
        with path.open("rb") as handle:
            value = pickle.load(handle, encoding="latin1")
    except (OSError, pickle.UnpicklingError) as error:
        raise RuntimeError(f"Could not read CIFAR-100 file '{path}': {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a dictionary in CIFAR-100 file '{path}'.")
    return value


def _pickle_field(data: dict[object, object], name: str) -> object:
    """Read a field from both Python 2 and Python 3 CIFAR pickles."""
    if name in data:
        return data[name]
    encoded_name = name.encode("ascii")
    if encoded_name in data:
        return data[encoded_name]
    raise KeyError(f"CIFAR-100 pickle does not contain the '{name}' field.")


def _decode_class_name(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        raise TypeError(
            f"Expected a string CIFAR-100 class name, got {type(value).__name__}."
        )
    # The source metadata uses underscores, while natural-language CLIP prompts
    # and readable confusion matrices look better with spaces.
    return value.replace("_", " ")


def load_cifar100_class_names(root: Path) -> tuple[str, ...]:
    resolved_root = resolve_cifar100_data_dir(root)
    metadata = _load_pickle(resolved_root / "meta")
    raw_names = _pickle_field(metadata, "fine_label_names")
    if not isinstance(raw_names, (list, tuple)):
        raise TypeError("CIFAR-100 'fine_label_names' must be a list or tuple.")
    class_names = tuple(_decode_class_name(value) for value in raw_names)
    if len(class_names) != CIFAR100_NUM_CLASSES:
        raise ValueError(
            f"Expected {CIFAR100_NUM_CLASSES} CIFAR-100 classes, "
            f"found {len(class_names)}."
        )
    return class_names


class CIFAR100Dataset(Dataset[tuple[torch.Tensor, int]]):
    """CIFAR-100 reader for the repository's extracted source archive.

    The upstream ``cifar-100-python.tar.gz`` archive stores ``train`` and
    ``test`` as pickled dictionaries. This reader avoids relying on a
    torchvision-specific directory name and never attempts a download.
    """

    def __init__(
        self,
        root: Path,
        split: str = "test",
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
        limit: Optional[int] = None,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(
                f"CIFAR-100 has no '{split}' split; use 'train' or 'test'."
            )
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer.")

        self.root = resolve_cifar100_data_dir(root)
        self.split = split
        self.transform = transform
        self.classes = load_cifar100_class_names(self.root)

        batch = _load_pickle(self.root / split)
        raw_images = _pickle_field(batch, "data")
        raw_labels = _pickle_field(batch, "fine_labels")
        images = np.asarray(raw_images)
        labels = np.asarray(raw_labels, dtype=np.int64).reshape(-1)

        if images.dtype != np.uint8:
            raise TypeError(f"Expected uint8 CIFAR-100 pixels, got {images.dtype}.")
        if images.size != labels.size * 3 * CIFAR100_IMAGE_SIZE * CIFAR100_IMAGE_SIZE:
            raise ValueError(
                f"CIFAR-100 '{split}' contains {images.size} pixel values for "
                f"{labels.size} labels."
            )
        if labels.size and (
            int(labels.min()) < 0
            or int(labels.max()) >= len(self.classes)
        ):
            raise ValueError(f"CIFAR-100 '{split}' contains an invalid class label.")

        # CIFAR stores N x (3 x 32 x 32), channel first. Convert once into
        # height x width x channel arrays that Pillow can read directly.
        images = images.reshape(
            -1, 3, CIFAR100_IMAGE_SIZE, CIFAR100_IMAGE_SIZE
        ).transpose(0, 2, 3, 1)
        self.images = np.ascontiguousarray(images[:limit])
        self.labels = labels[:limit]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = torch.from_numpy(self.images[index].copy()).permute(
                2, 0, 1
            )
        return image_tensor, int(self.labels[index])
