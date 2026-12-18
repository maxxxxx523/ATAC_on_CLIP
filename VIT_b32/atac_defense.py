#!/usr/bin/env python3
"""ATAC runtime correction for the local zero-shot CLIP classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF

from classify_clean import CLIPZeroShotClassifier


# Defaults reported in the paper's experimental setup (Sec. 5.1).
PAPER_ATAC_THRESHOLD = 0.85
PAPER_ATAC_STRENGTH = 7.0


def _horizontal_flip(image: object) -> object:
    return TF.hflip(image)


def _rotate_by(degrees: float) -> Callable[[object], object]:
    def rotate(image: object) -> object:
        return TF.rotate(image, angle=degrees)

    return rotate


# This is the fixed augmentation policy used by my_code/atac_utils.py.
ATAC_AUGMENTATION_NAMES = (
    "horizontal_flip",
    "rotate_15",
    "rotate_minus_15",
    "rotate_30",
    "rotate_minus_30",
)
ATAC_AUGMENTATIONS: tuple[Callable[[object], object], ...] = (
    _horizontal_flip,
    _rotate_by(15.0),
    _rotate_by(-15.0),
    _rotate_by(30.0),
    _rotate_by(-30.0),
)
assert len(ATAC_AUGMENTATION_NAMES) == len(ATAC_AUGMENTATIONS)


def _apply_augmentation(
    images: torch.Tensor,
    augmentation: Callable[[object], object],
) -> torch.Tensor:
    """Apply one of the original PIL-based ATAC augmentations to a batch."""
    augmented_batch = []
    for image in images.detach().cpu():
        pil_image = TF.to_pil_image(image)
        augmented_batch.append(TF.to_tensor(augmentation(pil_image)))
    return torch.stack(augmented_batch).to(
        device=images.device, dtype=images.dtype, non_blocking=True
    )


@dataclass(frozen=True)
class ATACResult:
    """Scores and diagnostics returned by one ATAC forward pass."""

    logits: torch.Tensor
    image_features: torch.Tensor
    directional_consistency: torch.Tensor
    gate: torch.Tensor


class ATACClassifier:
    """Classify images after augmentation-based test-time correction.

    The correction uses no labels. It compares the embedding of each input
    with the embeddings of deterministic augmented views, estimates their
    common embedding drift, and subtracts that drift only when all views move
    consistently in the same direction.
    """

    def __init__(
        self,
        classifier: CLIPZeroShotClassifier,
        threshold: float = PAPER_ATAC_THRESHOLD,
        strength: float = PAPER_ATAC_STRENGTH,
    ) -> None:
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("ATAC threshold must be in [-1, 1].")
        if strength <= 0.0:
            raise ValueError("ATAC counter-attack strength must be positive.")
        self.classifier = classifier
        self.threshold = threshold
        self.strength = strength

    @torch.inference_mode()
    def classify(self, raw_images: torch.Tensor) -> ATACResult:
        """Return corrected logits for a batch of [0, 1] RGB images.

        The returned gate is true when the original ATAC condition
        ``directional_consistency > threshold`` activates correction.
        """
        reference_features = self.classifier.encode_raw_images(raw_images)
        drifts = []
        for augmentation in ATAC_AUGMENTATIONS:
            augmented_images = _apply_augmentation(raw_images, augmentation)
            augmented_features = self.classifier.encode_raw_images(
                augmented_images
            )
            drifts.append(reference_features - augmented_features)

        drift_stack = torch.stack(drifts, dim=0)
        mean_drift = drift_stack.mean(dim=0)
        directional_consistency = (
            F.normalize(drift_stack, dim=-1)
            * F.normalize(mean_drift, dim=-1).unsqueeze(0)
        ).sum(dim=-1).mean(dim=0)

        gate = directional_consistency > self.threshold
        corrected_features = F.normalize(
            reference_features - self.strength * mean_drift,
            dim=-1,
        )
        selected_features = torch.where(
            gate.unsqueeze(1),
            corrected_features,
            reference_features,
        )
        logits = self.classifier.logits_from_image_features(selected_features)
        return ATACResult(
            logits=logits,
            image_features=selected_features,
            directional_consistency=directional_consistency,
            gate=gate,
        )

    @torch.inference_mode()
    def predict_logits(self, raw_images: torch.Tensor) -> torch.Tensor:
        """Return only the corrected class logits."""
        return self.classify(raw_images).logits
