#!/usr/bin/env python3
"""Use the local CLIP ViT-B/32 model for zero-shot image classification."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
from scipy.io import loadmat
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoProcessor, CLIPModel

from cifar100_dataset import (
    CIFAR100Dataset,
    resolve_cifar100_data_dir,
)
from evaluation_outputs import (
    ConfusionMatrixAccumulator,
    CurveSpec,
    EvaluationRun,
    create_run_directory,
    ensure_plotting_available,
    save_confusion_matrix,
    save_metric_curves,
)


DEFAULT_MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = DEFAULT_MODEL_DIR.parent / "datasets" / "102flowers"
DEFAULT_CIFAR100_DATA_DIR = DEFAULT_MODEL_DIR.parent / "cifar-100"
DEFAULT_OUTPUT_DIR = DEFAULT_MODEL_DIR / "outputs"
IMAGE_SIZE = 224
CLIP_IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
SPLIT_TO_MAT_KEY = {"train": "trnid", "val": "valid", "test": "tstid"}
SUPPORTED_DATASETS = ("flowers102", "cifar100")

# Names are ordered by the zero-based labels stored in imagelabels.mat.
FLOWERS102_CLASSES = (
    "pink primrose",
    "hard-leaved pocket orchid",
    "canterbury bells",
    "sweet pea",
    "english marigold",
    "tiger lily",
    "moon orchid",
    "bird of paradise",
    "monkshood",
    "globe thistle",
    "snapdragon",
    "colts foot",
    "king protea",
    "spear thistle",
    "yellow iris",
    "globe-flower",
    "purple coneflower",
    "peruvian lily",
    "balloon flower",
    "giant white arum lily",
    "fire lily",
    "pincushion flower",
    "fritillary",
    "red ginger",
    "grape hyacinth",
    "corn poppy",
    "prince of wales feathers",
    "stemless gentian",
    "artichoke",
    "sweet william",
    "carnation",
    "garden phlox",
    "love in the mist",
    "mexican aster",
    "alpine sea holly",
    "ruby-lipped cattleya",
    "cape flower",
    "great masterwort",
    "siam tulip",
    "lenten rose",
    "barbeton daisy",
    "daffodil",
    "sword lily",
    "poinsettia",
    "bolero deep blue",
    "wallflower",
    "marigold",
    "buttercup",
    "oxeye daisy",
    "common dandelion",
    "petunia",
    "wild pansy",
    "primula",
    "sunflower",
    "pelargonium",
    "bishop of llandaff",
    "gaura",
    "geranium",
    "orange dahlia",
    "pink-yellow dahlia?",
    "cautleya spicata",
    "japanese anemone",
    "black-eyed susan",
    "silverbush",
    "californian poppy",
    "osteospermum",
    "spring crocus",
    "bearded iris",
    "windflower",
    "tree poppy",
    "gazania",
    "azalea",
    "water lily",
    "rose",
    "thorn apple",
    "morning glory",
    "passion flower",
    "lotus",
    "toad lily",
    "anthurium",
    "frangipani",
    "clematis",
    "hibiscus",
    "columbine",
    "desert-rose",
    "tree mallow",
    "magnolia",
    "cyclamen",
    "watercress",
    "canna lily",
    "hippeastrum",
    "bee balm",
    "ball moss",
    "foxglove",
    "bougainvillea",
    "camellia",
    "mallow",
    "mexican petunia",
    "bromelia",
    "blanket flower",
    "trumpet creeper",
    "blackberry lily",
)


@dataclass(frozen=True)
class DatasetInfo:
    """Dataset properties needed by classification and reporting."""

    name: str
    display_name: str
    data_dir: Path
    class_names: tuple[str, ...]
    default_prompt_template: str


def normalize_dataset_name(value: str) -> str:
    """Accept conventional spellings such as cifar-100 and CIFAR100."""
    compact_name = value.lower().replace("-", "").replace("_", "").replace(" ", "")
    aliases = {
        "flowers102": "flowers102",
        "cifar100": "cifar100",
    }
    return aliases.get(compact_name, value.lower())


def resolve_data_dir(path: Path) -> Path:
    """Accept either the dataset directory itself or its parent directory."""
    candidates = (path, path / "102flowers", path / "flowers-102")
    for candidate in candidates:
        if (candidate / "jpg").is_dir() and (candidate / "imagelabels.mat").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find Flowers102 under "
        f"'{path}'. Expected jpg/, imagelabels.mat, and setid.mat."
    )


class Flowers102Dataset(Dataset):
    """Flowers102 reader for the layout already used by this repository."""

    def __init__(
        self,
        root: Path,
        split: str = "test",
        transform: Optional[Callable[..., torch.Tensor]] = None,
        limit: Optional[int] = None,
    ) -> None:
        if split not in SPLIT_TO_MAT_KEY:
            raise ValueError(f"Unknown split '{split}'.")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer.")

        self.root = resolve_data_dir(root)
        self.split = split
        self.transform = transform

        labels = loadmat(self.root / "imagelabels.mat")["labels"].reshape(-1)
        split_data = loadmat(self.root / "setid.mat")
        image_ids = split_data[SPLIT_TO_MAT_KEY[split]].reshape(-1)
        if limit is not None:
            image_ids = image_ids[:limit]

        self.samples: list[tuple[Path, int]] = []
        for image_id in image_ids:
            image_id_int = int(image_id)
            label = int(labels[image_id_int - 1]) - 1
            if not 0 <= label < len(FLOWERS102_CLASSES):
                raise ValueError(f"Invalid Flowers102 label {label} for image {image_id_int}.")
            self.samples.append(
                (self.root / "jpg" / f"image_{image_id_int:05d}.jpg", label)
            )

        missing = [image_path for image_path, _ in self.samples if not image_path.is_file()]
        if missing:
            example = missing[0]
            raise FileNotFoundError(
                f"{len(missing)} Flowers102 images are missing; for example, '{example}'."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        from PIL import Image

        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = self.transform(image) if self.transform else image.copy()
        return image_tensor, label


def build_classification_dataset(
    dataset_name: str,
    data_dir: Optional[Path],
    split: str,
    transform: Callable[..., torch.Tensor],
    limit: Optional[int],
) -> tuple[Dataset, DatasetInfo]:
    """Build a supported local dataset and return its reporting metadata."""
    normalized_name = normalize_dataset_name(dataset_name)
    if normalized_name == "flowers102":
        resolved_data_dir = resolve_data_dir(data_dir or DEFAULT_DATA_DIR)
        dataset = Flowers102Dataset(
            root=resolved_data_dir,
            split=split,
            transform=transform,
            limit=limit,
        )
        return dataset, DatasetInfo(
            name=normalized_name,
            display_name="Flowers102",
            data_dir=resolved_data_dir,
            class_names=FLOWERS102_CLASSES,
            default_prompt_template="A photo of a {}, a type of flower.",
        )

    if normalized_name == "cifar100":
        resolved_data_dir = resolve_cifar100_data_dir(
            data_dir or DEFAULT_CIFAR100_DATA_DIR
        )
        dataset = CIFAR100Dataset(
            root=resolved_data_dir,
            split=split,
            transform=transform,
            limit=limit,
        )
        return dataset, DatasetInfo(
            name=normalized_name,
            display_name="CIFAR-100",
            data_dir=resolved_data_dir,
            class_names=tuple(dataset.classes),
            default_prompt_template="A photo of a {}.",
        )

    choices = ", ".join(SUPPORTED_DATASETS)
    raise ValueError(
        f"Unsupported dataset '{dataset_name}'. Choose one of: {choices}."
    )


def build_image_transform(image_size: int = IMAGE_SIZE) -> Callable[..., torch.Tensor]:
    """Match CLIP preprocessing but stop before normalization.

    Keeping pixels in [0, 1] makes PGD perturbation budgets directly
    interpretable in pixel units.
    """
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_projected_features(output: Any) -> torch.Tensor:
    """Read CLIP features from transformers 4.x and 5.x return types."""
    if torch.is_tensor(output):
        return output
    pooler_output = getattr(output, "pooler_output", None)
    if torch.is_tensor(pooler_output):
        return pooler_output
    raise TypeError(
        "CLIP returned an unsupported feature type; expected a Tensor or "
        "an output with a Tensor field named 'pooler_output'."
    )


class CLIPZeroShotClassifier:
    """Normalized CLIP image-text scoring for a supplied class vocabulary."""

    def __init__(
        self,
        model_dir: Path,
        device: torch.device,
        prompt_template: str,
        allow_download: bool = False,
        class_names: Sequence[str] = FLOWERS102_CLASSES,
    ) -> None:
        if "{}" not in prompt_template:
            raise ValueError("prompt-template must contain the '{}' placeholder.")
        class_names = tuple(class_names)
        if not class_names:
            raise ValueError("class_names must contain at least one class.")

        local_only = not allow_download
        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=local_only
        )
        self.model = CLIPModel.from_pretrained(
            str(model_dir), local_files_only=local_only
        )
        self.model.to(device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.device = device
        self.image_size = IMAGE_SIZE
        self.image_mean = torch.tensor(
            CLIP_IMAGE_MEAN, device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.image_std = torch.tensor(
            CLIP_IMAGE_STD, device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.class_names = class_names

        prompts = [
            prompt_template.format(class_name) for class_name in self.class_names
        ]
        tokenized = self.processor(
            text=prompts, padding=True, truncation=True, return_tensors="pt"
        )
        tokenized = {key: value.to(device) for key, value in tokenized.items()}
        # Keep the cached text embeddings as ordinary tensors. Inference-mode
        # tensors cannot participate in the PGD autograd graph later.
        with torch.no_grad():
            text_features = extract_projected_features(
                self.model.get_text_features(**tokenized)
            )
            self.text_features = F.normalize(
                text_features.float(), dim=-1
            ).detach()
            self.logit_scale = (
                self.model.logit_scale.detach().float().exp().clamp(max=100.0)
            )

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def normalize_images(self, raw_images: torch.Tensor) -> torch.Tensor:
        """Convert [0, 1] images to CLIP-normalized input tensors."""
        return (raw_images - self.image_mean) / self.image_std

    def encode_raw_images(self, raw_images: torch.Tensor) -> torch.Tensor:
        """Return normalized CLIP image features for [0, 1] images."""
        normalized_images = self.normalize_images(raw_images)
        image_features = extract_projected_features(
            self.model.get_image_features(pixel_values=normalized_images)
        ).float()
        return F.normalize(image_features, dim=-1)

    def logits_from_image_features(
        self, image_features: torch.Tensor
    ) -> torch.Tensor:
        """Score normalized image features against the cached text features."""
        return self.logit_scale * image_features @ self.text_features.T

    def logits_from_raw_images(self, raw_images: torch.Tensor) -> torch.Tensor:
        """Return class logits; gradients flow to raw_images."""
        image_features = self.encode_raw_images(raw_images)
        return self.logits_from_image_features(image_features)


def evaluate_clean(
    classifier: CLIPZeroShotClassifier,
    data_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    top_k: int,
    history_callback: Callable[[dict[str, Any]], None] | None = None,
    confusion_matrix: ConfusionMatrixAccumulator | None = None,
) -> dict[str, float | int]:
    total = 0
    correct = 0
    correct_top_k = 0
    loss_sum = 0.0
    k = min(top_k, classifier.num_classes)
    batch_index = 0
    evaluation_started = time.perf_counter()

    for raw_images, labels in data_loader:
        raw_images = raw_images.to(classifier.device, non_blocking=True)
        labels = labels.to(classifier.device, non_blocking=True)
        with torch.inference_mode():
            logits = classifier.logits_from_raw_images(raw_images)
            losses = F.cross_entropy(logits, labels, reduction="sum")
            predictions = logits.argmax(dim=1)
            top_k_indices = logits.topk(k, dim=1).indices

        batch_size = labels.numel()
        batch_correct = int((predictions == labels).sum().item())
        batch_correct_top_k = int(
            top_k_indices.eq(labels.unsqueeze(1)).any(dim=1).sum().item()
        )
        batch_loss_sum = float(losses.item())
        total += batch_size
        correct += batch_correct
        correct_top_k += batch_correct_top_k
        loss_sum += batch_loss_sum

        if confusion_matrix is not None:
            confusion_matrix.update(predictions, labels)
        batch_index += 1
        if history_callback is not None:
            history_callback(
                {
                    "batch_index": batch_index,
                    "samples_seen": total,
                    "batch_size": batch_size,
                    "elapsed_seconds": time.perf_counter()
                    - evaluation_started,
                    "batch_accuracy": (
                        batch_correct / batch_size if batch_size else 0.0
                    ),
                    "batch_top_k_accuracy": (
                        batch_correct_top_k / batch_size if batch_size else 0.0
                    ),
                    "batch_mean_cross_entropy": (
                        batch_loss_sum / batch_size if batch_size else 0.0
                    ),
                    "accuracy": correct / total if total else 0.0,
                    "top_k_accuracy": (
                        correct_top_k / total if total else 0.0
                    ),
                    "mean_cross_entropy": loss_sum / total if total else 0.0,
                }
            )

    return {
        "samples": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "top_k": k,
        "top_k_correct": correct_top_k,
        "top_k_accuracy": correct_top_k / total if total else 0.0,
        "mean_cross_entropy": loss_sum / total if total else 0.0,
    }


def build_clean_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate zero-shot Flowers102 or CIFAR-100 classification with "
            "the local CLIP ViT-B/32 checkpoint."
        )
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--dataset",
        type=normalize_dataset_name,
        choices=SUPPORTED_DATASETS,
        default="flowers102",
        help=(
            "Dataset to evaluate. Flowers102 is the default; CIFAR-100 accepts "
            "cifar100, cifar-100, and CIFAR100."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help=(
            "Dataset directory or its parent. Defaults to "
            "datasets/102flowers/ or cifar-100/ for the selected dataset."
        ),
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Data split. CIFAR-100 provides train and test; Flowers102 also has val.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prompt-template",
        default=None,
        help=(
            "Text prompt containing '{}' for the class name. Defaults to the "
            "selected dataset's standard prompt."
        ),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face files to be downloaded if the local model is incomplete.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Root directory for the timestamped run folder containing logs, "
            "curves, and confusion matrices."
        ),
    )
    parser.add_argument("--output-json", type=Path)
    return parser


def validate_common_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative.")
    if args.prompt_template is not None and "{}" not in args.prompt_template:
        raise ValueError("prompt-template must contain the '{}' placeholder.")


def main() -> None:
    args = build_clean_parser().parse_args()
    validate_common_args(args)
    if args.top_k <= 0:
        raise ValueError("top-k must be positive.")
    ensure_plotting_available()
    seed_everything(args.seed)

    dataset, dataset_info = build_classification_dataset(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        split=args.split,
        transform=build_image_transform(),
        limit=args.limit,
    )
    prompt_template = (
        dataset_info.default_prompt_template
        if args.prompt_template is None
        else args.prompt_template
    )
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    device = resolve_device(args.device)
    model_dir = args.model_dir.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: '{model_dir}'.")

    run_prefix = f"clean_{args.split}"
    run_dir = create_run_directory(args.output_dir, run_prefix)
    run = EvaluationRun(
        run_dir,
        {
            "task": "clean",
            "dataset": dataset_info.display_name,
            "dataset_key": dataset_info.name,
            "split": args.split,
            "data_dir": str(dataset_info.data_dir),
            "model_dir": str(model_dir),
            "device": str(device),
            "prompt_template": prompt_template,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "limit": args.limit,
            "top_k": args.top_k,
        },
    )
    print(f"Run directory: {run_dir}")

    started_at = time.perf_counter()
    classifier = CLIPZeroShotClassifier(
        model_dir=model_dir,
        device=device,
        prompt_template=prompt_template,
        allow_download=args.allow_download,
        class_names=dataset_info.class_names,
    )
    confusion_matrix = ConfusionMatrixAccumulator(len(dataset_info.class_names))
    metrics = evaluate_clean(
        classifier,
        data_loader,
        top_k=args.top_k,
        history_callback=run.record,
        confusion_matrix=confusion_matrix,
    )
    elapsed_seconds = time.perf_counter() - started_at

    curves_path = run_dir / "evaluation_curves.png"
    save_metric_curves(
        run.history,
        curves_path,
        title=f"{dataset_info.display_name} clean evaluation ({args.split})",
        curves=(
            CurveSpec("accuracy", "Top-1 accuracy", "Accuracy", percent=True),
            CurveSpec(
                "top_k_accuracy",
                f"Top-{metrics['top_k']} accuracy",
                "Accuracy",
                percent=True,
            ),
            CurveSpec(
                "mean_cross_entropy",
                "Cumulative mean cross-entropy",
                "Cross-entropy",
            ),
        ),
    )
    confusion_paths = save_confusion_matrix(
        confusion_matrix,
        run_dir,
        stem=f"confusion_matrix_{args.split}",
        class_names=dataset_info.class_names,
        title=(
            f"{dataset_info.display_name} clean confusion matrix ({args.split}, "
            f"{metrics['samples']} samples)"
        ),
    )

    result: dict[str, Any] = {
        "task": "clean",
        "dataset": dataset_info.display_name,
        "dataset_key": dataset_info.name,
        "split": args.split,
        "model": str(model_dir),
        "device": str(device),
        "prompt_template": prompt_template,
        **metrics,
        "elapsed_seconds": elapsed_seconds,
        "artifacts": {
            "run_dir": str(run_dir),
            "log": str(run.log_path),
            "history_jsonl": str(run.history_path),
            "config_json": str(run.config_path),
            "metrics_json": str(run.metrics_path),
            "curves_png": str(curves_path),
            "confusion_matrix_counts_csv": str(
                confusion_paths["counts_csv"]
            ),
            "confusion_matrix_normalized_csv": str(
                confusion_paths["normalized_csv"]
            ),
            "confusion_matrix_png": str(confusion_paths["image"]),
        },
    }
    run.finalize(result)

    print(f"Dataset: {dataset_info.display_name}")
    print(f"Split: {args.split}")
    print(f"Samples: {metrics['samples']}")
    print(f"Accuracy: {100.0 * metrics['accuracy']:.2f}%")
    print(
        f"Top-{metrics['top_k']} accuracy: "
        f"{100.0 * metrics['top_k_accuracy']:.2f}%"
    )
    print(f"Mean cross-entropy: {metrics['mean_cross_entropy']:.4f}")
    print(f"Elapsed: {elapsed_seconds:.1f} s")
    print(f"Logs: {run.log_path}")
    print(f"Curves: {curves_path}")
    print(f"Confusion matrix: {confusion_paths['image']}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Metrics saved to: {args.output_json.resolve()}")


if __name__ == "__main__":
    main()
