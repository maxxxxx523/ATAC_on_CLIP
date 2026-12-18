#!/usr/bin/env python3
"""Evaluate local ViT-B/32 classification under an untargeted PGD attack."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from atac_defense import (
    ATAC_AUGMENTATION_NAMES,
    PAPER_ATAC_STRENGTH,
    PAPER_ATAC_THRESHOLD,
    ATACClassifier,
)
from classify_clean import (
    DEFAULT_MODEL_DIR,
    DEFAULT_OUTPUT_DIR,
    SUPPORTED_DATASETS,
    CLIPZeroShotClassifier,
    build_classification_dataset,
    build_image_transform,
    normalize_dataset_name,
    resolve_device,
    seed_everything,
    validate_common_args,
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


# Defaults reported in the paper's experimental setup (Sec. 5.1).
PAPER_PGD_EPSILON = 4.0 / 255.0
PAPER_PGD_STEP_SIZE = 1.0 / 255.0
PAPER_PGD_STEPS = 10
PAPER_PGD_RESTARTS = 1


def parse_fraction(value: str) -> float:
    """Parse values such as '4/255' or '0.01569'."""
    try:
        numerator, denominator = value.split("/", maxsplit=1)
        result = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        try:
            result = float(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"'{value}' is not a number or a fraction such as '4/255'."
            ) from error
    if not 0.0 < result <= 1.0:
        raise argparse.ArgumentTypeError("Perturbation sizes must be in (0, 1].")
    return result


def pgd_linf(
    classifier: CLIPZeroShotClassifier,
    clean_images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    restarts: int,
    random_start: bool,
) -> torch.Tensor:
    """Return the highest-loss untargeted PGD example for every image.

    ``clean_images`` are in [0, 1]. Each perturbation satisfies
    ``abs(x_adv - x_clean) <= epsilon`` and keeps pixels in [0, 1].
    Normalization is applied inside the classifier.
    """
    lower_bound = (clean_images - epsilon).clamp(min=0.0, max=1.0)
    upper_bound = (clean_images + epsilon).clamp(min=0.0, max=1.0)

    with torch.no_grad():
        clean_logits = classifier.logits_from_raw_images(clean_images)
        clean_predictions = clean_logits.argmax(1)
        best_correct = clean_predictions.eq(labels)
        best_losses = F.cross_entropy(clean_logits, labels, reduction="none")
    best_adversarial = clean_images.clone()

    for restart in range(restarts):
        if random_start:
            delta = torch.empty_like(clean_images).uniform_(-epsilon, epsilon)
            adversarial = (clean_images + delta).clamp(min=0.0, max=1.0)
        else:
            adversarial = clean_images.clone()

        for _ in range(steps):
            adversarial = adversarial.detach().requires_grad_(True)
            logits = classifier.logits_from_raw_images(adversarial)
            losses = F.cross_entropy(logits, labels, reduction="none")
            gradients = torch.autograd.grad(losses.sum(), adversarial)[0]
            adversarial = (
                adversarial.detach() + alpha * gradients.sign()
            ).clamp(min=lower_bound, max=upper_bound)

        with torch.no_grad():
            logits = classifier.logits_from_raw_images(adversarial)
            losses = F.cross_entropy(logits, labels, reduction="none")
            correct = logits.argmax(dim=1).eq(labels)

        # Once an attack succeeds, keep a successful example even if another
        # restart happens to obtain a higher loss while still being correct.
        becomes_wrong = best_correct & ~correct
        better_failed_attack = best_correct & correct & losses.gt(best_losses)
        better_successful_attack = (
            ~best_correct & ~correct & losses.gt(best_losses)
        )
        replace = becomes_wrong | better_failed_attack | better_successful_attack
        if restart == 0:
            replace = torch.ones_like(replace)

        best_adversarial[replace] = adversarial[replace]
        best_losses[replace] = losses[replace]
        best_correct[replace] = correct[replace]

    return best_adversarial.detach()


def evaluate_attack(
    classifier: CLIPZeroShotClassifier,
    data_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    epsilon: float,
    alpha: float,
    steps: int,
    restarts: int,
    random_start: bool,
    defense: ATACClassifier | None = None,
    history_callback: Callable[[dict[str, Any]], None] | None = None,
    confusion_matrices: Mapping[
        str, ConfusionMatrixAccumulator
    ] | None = None,
) -> dict[str, float | int]:
    total = 0
    clean_correct = 0
    adversarial_correct = 0
    initially_correct_and_kept_correct = 0
    clean_atac_correct = 0
    adversarial_atac_correct = 0
    clean_atac_correct_and_attacked_wrong = 0
    clean_gate_activations = 0
    adversarial_gate_activations = 0
    clean_consistency_sum = 0.0
    adversarial_consistency_sum = 0.0
    l_inf_sum = 0.0
    largest_l_inf = 0.0
    batch_index = 0
    evaluation_started = time.perf_counter()

    def cumulative_metrics() -> dict[str, float | int]:
        successful_attacks = clean_correct - initially_correct_and_kept_correct
        current: dict[str, float | int] = {
            "samples": total,
            "clean_correct": clean_correct,
            "clean_accuracy": clean_correct / total if total else 0.0,
            "adversarial_correct": adversarial_correct,
            "adversarial_accuracy": (
                adversarial_correct / total if total else 0.0
            ),
            "successful_attacks": successful_attacks,
            "attack_success_rate_on_clean_correct": (
                successful_attacks / clean_correct if clean_correct else 0.0
            ),
            "mean_linf": l_inf_sum / total if total else 0.0,
            "max_linf": largest_l_inf,
        }
        if defense is not None:
            current.update(
                {
                    "clean_atac_correct": clean_atac_correct,
                    "clean_atac_accuracy": (
                        clean_atac_correct / total if total else 0.0
                    ),
                    "adversarial_atac_correct": adversarial_atac_correct,
                    "adversarial_atac_accuracy": (
                        adversarial_atac_correct / total if total else 0.0
                    ),
                    "successful_attacks_after_atac": (
                        clean_atac_correct_and_attacked_wrong
                    ),
                    "attack_success_rate_after_atac": (
                        clean_atac_correct_and_attacked_wrong
                        / clean_atac_correct
                        if clean_atac_correct
                        else 0.0
                    ),
                    "clean_atac_gate_rate": (
                        clean_gate_activations / total if total else 0.0
                    ),
                    "adversarial_atac_gate_rate": (
                        adversarial_gate_activations / total if total else 0.0
                    ),
                    "clean_atac_mean_directional_consistency": (
                        clean_consistency_sum / total if total else 0.0
                    ),
                    "adversarial_atac_mean_directional_consistency": (
                        adversarial_consistency_sum / total if total else 0.0
                    ),
                }
            )
        return current

    progress = tqdm(data_loader, desc="PGD", unit="batch", leave=False)
    for raw_images, labels in progress:
        raw_images = raw_images.to(classifier.device, non_blocking=True)
        labels = labels.to(classifier.device, non_blocking=True)

        with torch.inference_mode():
            clean_predictions = classifier.logits_from_raw_images(raw_images).argmax(1)

        adversarial_images = pgd_linf(
            classifier=classifier,
            clean_images=raw_images,
            labels=labels,
            epsilon=epsilon,
            alpha=alpha,
            steps=steps,
            restarts=restarts,
            random_start=random_start,
        )
        with torch.inference_mode():
            adversarial_predictions = classifier.logits_from_raw_images(
                adversarial_images
            ).argmax(1)

        clean_was_correct = clean_predictions.eq(labels)
        adversarial_is_correct = adversarial_predictions.eq(labels)
        batch_size = labels.numel()
        batch_clean_correct = int(clean_was_correct.sum().item())
        batch_adversarial_correct = int(adversarial_is_correct.sum().item())
        batch_successful_attacks = int(
            (clean_was_correct & ~adversarial_is_correct).sum().item()
        )
        batch_atac_clean_correct = 0
        batch_atac_adversarial_correct = 0
        batch_atac_successful_attacks = 0

        if confusion_matrices is not None:
            clean_matrix = confusion_matrices.get("clean")
            if clean_matrix is not None:
                clean_matrix.update(clean_predictions, labels)
            adversarial_matrix = confusion_matrices.get("adversarial")
            if adversarial_matrix is not None:
                adversarial_matrix.update(adversarial_predictions, labels)

        if defense is not None:
            clean_atac_result = defense.classify(raw_images)
            adversarial_atac_result = defense.classify(adversarial_images)
            clean_atac_was_correct = clean_atac_result.logits.argmax(1).eq(labels)
            adversarial_atac_is_correct = (
                adversarial_atac_result.logits.argmax(1).eq(labels)
            )

            batch_atac_clean_correct = int(
                clean_atac_was_correct.sum().item()
            )
            batch_atac_adversarial_correct = int(
                adversarial_atac_is_correct.sum().item()
            )
            batch_atac_successful_attacks = int(
                (
                    clean_atac_was_correct & ~adversarial_atac_is_correct
                ).sum().item()
            )
            clean_atac_correct += batch_atac_clean_correct
            adversarial_atac_correct += batch_atac_adversarial_correct
            clean_atac_correct_and_attacked_wrong += (
                batch_atac_successful_attacks
            )
            clean_gate_activations += int(clean_atac_result.gate.sum().item())
            adversarial_gate_activations += int(
                adversarial_atac_result.gate.sum().item()
            )
            clean_consistency_sum += float(
                clean_atac_result.directional_consistency.sum().item()
            )
            adversarial_consistency_sum += float(
                adversarial_atac_result.directional_consistency.sum().item()
            )
            if confusion_matrices is not None:
                clean_atac_matrix = confusion_matrices.get("clean_atac")
                if clean_atac_matrix is not None:
                    clean_atac_matrix.update(
                        clean_atac_result.logits.argmax(1), labels
                    )
                adversarial_atac_matrix = confusion_matrices.get(
                    "adversarial_atac"
                )
                if adversarial_atac_matrix is not None:
                    adversarial_atac_matrix.update(
                        adversarial_atac_result.logits.argmax(1), labels
                    )

        per_image_l_inf = (
            (adversarial_images - raw_images).abs().amax(dim=(1, 2, 3))
        )
        batch_l_inf_sum = float(per_image_l_inf.sum().item())

        total += batch_size
        clean_correct += batch_clean_correct
        adversarial_correct += batch_adversarial_correct
        initially_correct_and_kept_correct += int(
            (clean_was_correct & adversarial_is_correct).sum().item()
        )
        l_inf_sum += batch_l_inf_sum
        largest_l_inf = max(largest_l_inf, float(per_image_l_inf.max().item()))

        batch_index += 1
        if history_callback is not None:
            record: dict[str, Any] = {
                "batch_index": batch_index,
                "samples_seen": total,
                "batch_size": batch_size,
                "elapsed_seconds": time.perf_counter()
                - evaluation_started,
                "batch_clean_accuracy": (
                    batch_clean_correct / batch_size if batch_size else 0.0
                ),
                "batch_adversarial_accuracy": (
                    batch_adversarial_correct / batch_size
                    if batch_size
                    else 0.0
                ),
                "batch_attack_success_rate": (
                    batch_successful_attacks / batch_clean_correct
                    if batch_clean_correct
                    else 0.0
                ),
                "batch_mean_linf": (
                    batch_l_inf_sum / batch_size if batch_size else 0.0
                ),
                **cumulative_metrics(),
            }
            if defense is not None:
                record.update(
                    {
                        "batch_clean_atac_accuracy": (
                            batch_atac_clean_correct / batch_size
                            if batch_size
                            else 0.0
                        ),
                        "batch_adversarial_atac_accuracy": (
                            batch_atac_adversarial_correct / batch_size
                            if batch_size
                            else 0.0
                        ),
                        "batch_attack_success_rate_after_atac": (
                            batch_atac_successful_attacks
                            / batch_atac_clean_correct
                            if batch_atac_clean_correct
                            else 0.0
                        ),
                    }
                )
            history_callback(record)

        if total:
            progress.set_postfix(
                clean=f"{100.0 * clean_correct / total:.1f}%",
                attacked=f"{100.0 * adversarial_correct / total:.1f}%",
            )

    return cumulative_metrics()


def build_attack_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate zero-shot Flowers102 or CIFAR-100 classification under "
            "a white-box, untargeted L-infinity PGD attack."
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
    parser.add_argument("--batch-size", type=int, default=16)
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
    parser.add_argument(
        "--epsilon",
        type=parse_fraction,
        default=PAPER_PGD_EPSILON,
        help=(
            "Maximum per-pixel L-infinity change in [0, 1]. "
            "The paper default is 4/255."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=parse_fraction,
        default=PAPER_PGD_STEP_SIZE,
        help=(
            "PGD step size in [0, 1]. "
            "The paper default is 1/255."
        ),
    )
    parser.add_argument("--steps", type=int, default=PAPER_PGD_STEPS)
    parser.add_argument("--restarts", type=int, default=PAPER_PGD_RESTARTS)
    parser.add_argument(
        "--no-random-start",
        action="store_true",
        help="Start PGD from the clean image instead of random noise.",
    )
    parser.add_argument(
        "--no-atac",
        action="store_true",
        help="Skip ATAC and report only undefended classification metrics.",
    )
    parser.add_argument(
        "--atac-threshold",
        "--tau",
        dest="atac_threshold",
        type=float,
        default=PAPER_ATAC_THRESHOLD,
        help=(
            "ATAC directional-consistency gate threshold. "
            "The paper default is 0.85."
        ),
    )
    parser.add_argument(
        "--atac-strength",
        type=float,
        default=PAPER_ATAC_STRENGTH,
        help=(
            "ATAC counter-attack strength used to subtract embedding drift. "
            "The paper default is 7."
        ),
    )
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


def validate_attack_args(args: argparse.Namespace) -> None:
    if args.steps <= 0:
        raise ValueError("steps must be positive.")
    if args.restarts <= 0:
        raise ValueError("restarts must be positive.")
    if not args.no_atac:
        if not -1.0 <= args.atac_threshold <= 1.0:
            raise ValueError("atac-threshold must be in [-1, 1].")
        if args.atac_strength <= 0.0:
            raise ValueError("atac-strength must be positive.")


def main() -> None:
    args = build_attack_parser().parse_args()
    validate_attack_args(args)
    validate_common_args(args)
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

    defense_description = (
        None
        if args.no_atac
        else {
            "name": "ATAC",
            "threshold": args.atac_threshold,
            "strength": args.atac_strength,
            "augmentations": list(ATAC_AUGMENTATION_NAMES),
        }
    )
    run_prefix = f"attack_{args.split}"
    run_dir = create_run_directory(args.output_dir, run_prefix)
    run = EvaluationRun(
        run_dir,
        {
            "task": "untargeted_linf_pgd",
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
            "epsilon": args.epsilon,
            "alpha": args.alpha,
            "steps": args.steps,
            "restarts": args.restarts,
            "random_start": not args.no_random_start,
            "defense": defense_description,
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
    defense = (
        None
        if args.no_atac
        else ATACClassifier(
            classifier=classifier,
            threshold=args.atac_threshold,
            strength=args.atac_strength,
        )
    )
    num_classes = len(dataset_info.class_names)
    confusion_matrices = {
        "clean": ConfusionMatrixAccumulator(num_classes),
        "adversarial": ConfusionMatrixAccumulator(
            num_classes
        ),
    }
    if defense is not None:
        confusion_matrices["clean_atac"] = ConfusionMatrixAccumulator(
            num_classes
        )
        confusion_matrices["adversarial_atac"] = ConfusionMatrixAccumulator(
            num_classes
        )

    metrics = evaluate_attack(
        classifier=classifier,
        data_loader=data_loader,
        epsilon=args.epsilon,
        alpha=args.alpha,
        steps=args.steps,
        restarts=args.restarts,
        random_start=not args.no_random_start,
        defense=defense,
        history_callback=run.record,
        confusion_matrices=confusion_matrices,
    )
    elapsed_seconds = time.perf_counter() - started_at

    curves = [
        CurveSpec(
            "clean_accuracy",
            "Clean, no ATAC",
            "Accuracy",
            percent=True,
        ),
        CurveSpec(
            "adversarial_accuracy",
            "Adversarial, no ATAC",
            "Accuracy",
            percent=True,
        ),
        CurveSpec(
            "attack_success_rate_on_clean_correct",
            "Undefended attack success",
            "Attack success",
            percent=True,
        ),
        CurveSpec(
            "mean_linf",
            "Cumulative mean perturbation",
            "Perturbation",
        ),
    ]
    if defense is not None:
        curves.extend(
            [
                CurveSpec(
                    "clean_atac_accuracy",
                    "Clean with ATAC",
                    "Accuracy",
                    percent=True,
                ),
                CurveSpec(
                    "adversarial_atac_accuracy",
                    "Adversarial with ATAC",
                    "Accuracy",
                    percent=True,
                ),
                CurveSpec(
                    "attack_success_rate_after_atac",
                    "ATAC attack success",
                    "Attack success",
                    percent=True,
                ),
                CurveSpec(
                    "clean_atac_gate_rate",
                    "Clean gate activation",
                    "ATAC diagnostics",
                    percent=True,
                ),
                CurveSpec(
                    "adversarial_atac_gate_rate",
                    "Adversarial gate activation",
                    "ATAC diagnostics",
                    percent=True,
                ),
            ]
        )
    curves_path = run_dir / "evaluation_curves.png"
    save_metric_curves(
        run.history,
        curves_path,
        title=f"{dataset_info.display_name} PGD evaluation ({args.split})",
        curves=curves,
    )

    confusion_paths: dict[str, dict[str, Path]] = {}
    for name, accumulator in confusion_matrices.items():
        confusion_paths[name] = save_confusion_matrix(
            accumulator,
            run_dir,
            stem=f"confusion_matrix_{name}_{args.split}",
            class_names=dataset_info.class_names,
            title=(
                f"{dataset_info.display_name} "
                f"{name.replace('_', ' ')} confusion matrix "
                f"({args.split}, {metrics['samples']} samples)"
            ),
        )

    result: dict[str, Any] = {
        "task": "untargeted_linf_pgd",
        "dataset": dataset_info.display_name,
        "dataset_key": dataset_info.name,
        "split": args.split,
        "model": str(model_dir),
        "device": str(device),
        "prompt_template": prompt_template,
        "epsilon": args.epsilon,
        "alpha": args.alpha,
        "steps": args.steps,
        "restarts": args.restarts,
        "random_start": not args.no_random_start,
        "defense": defense_description,
        **metrics,
        "elapsed_seconds": elapsed_seconds,
        "artifacts": {
            "run_dir": str(run_dir),
            "log": str(run.log_path),
            "history_jsonl": str(run.history_path),
            "config_json": str(run.config_path),
            "metrics_json": str(run.metrics_path),
            "curves_png": str(curves_path),
            "confusion_matrices": {
                name: {
                    key: str(path) for key, path in paths.items()
                }
                for name, paths in confusion_paths.items()
            },
        },
    }
    run.finalize(result)

    print(f"Dataset: {dataset_info.display_name}")
    print(f"Split: {args.split}")
    print(f"Samples: {metrics['samples']}")
    print(f"Clean accuracy: {100.0 * metrics['clean_accuracy']:.2f}%")
    print(
        f"Adversarial accuracy: "
        f"{100.0 * metrics['adversarial_accuracy']:.2f}%"
    )
    print(
        "Attack success rate (on initially correct samples): "
        f"{100.0 * metrics['attack_success_rate_on_clean_correct']:.2f}%"
    )
    if defense is not None:
        print(
            f"ATAC clean accuracy: "
            f"{100.0 * metrics['clean_atac_accuracy']:.2f}%"
        )
        print(
            f"ATAC adversarial accuracy: "
            f"{100.0 * metrics['adversarial_atac_accuracy']:.2f}%"
        )
        print(
            "ATAC attack success rate (on ATAC-correct clean samples): "
            f"{100.0 * metrics['attack_success_rate_after_atac']:.2f}%"
        )
        print(
            f"ATAC gate rate (clean/adversarial): "
            f"{100.0 * metrics['clean_atac_gate_rate']:.2f}% / "
            f"{100.0 * metrics['adversarial_atac_gate_rate']:.2f}%"
        )
    print(
        f"Mean L-infinity perturbation: {metrics['mean_linf']:.8f} "
        f"(epsilon={args.epsilon:.8f})"
    )
    print(f"Elapsed: {elapsed_seconds:.1f} s")
    print(f"Logs: {run.log_path}")
    print(f"Curves: {curves_path}")
    print(f"Artifacts directory: {run_dir}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Metrics saved to: {args.output_json.resolve()}")


if __name__ == "__main__":
    main()
