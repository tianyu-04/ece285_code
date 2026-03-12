"""
Filter synthetic images with class-conditional Top-K scoring.
"""
import argparse
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torchvision import models
import torch.nn as nn

from src.dataset import NUM_CLASSES, CLASS_NAMES, load_split_info, ISIC2019Dataset
from src.filter import topk_filter_per_class
from src.utils import load_yaml_config, set_seed, count_per_class

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _has_class_dirs(root: Path) -> bool:
    return any((root / f"class_{class_idx}").exists() for class_idx in range(NUM_CLASSES))


def parse_args():
    parser = argparse.ArgumentParser(description="Top-K filter synthetic images")
    parser.add_argument("--config",      type=str, default="configs/filter.yaml")
    parser.add_argument(
        "--target_count",
        type=int,
        default=None,
        help="Target count per class for supplementation mode. Overrides legacy modes.",
    )
    parser.add_argument("--keep_ratio",  type=int, default=None,
                        help="N: keep N * |train_c| per class (overrides config)")
    parser.add_argument(
        "--balance_multiplier",
        type=int,
        default=None,
        help="If set, target per-class total = balance_multiplier * max_train_count. "
             "Overrides keep_ratio mode.",
    )
    parser.add_argument(
        "--overwrite_output",
        action="store_true",
        default=None,
        help="Overwrite filtered output directories before writing results",
    )
    parser.add_argument(
        "--keep_existing_output",
        dest="overwrite_output",
        action="store_false",
        help="Keep existing filtered files and write alongside them",
    )
    parser.add_argument(
        "--input_staging_dir",
        type=str,
        default=None,
        help="Optional local staging directory for unfiltered candidates",
    )
    parser.add_argument(
        "--output_staging_dir",
        type=str,
        default=None,
        help="Optional local staging directory for filtered results",
    )
    parser.add_argument(
        "--input_tar",
        type=str,
        default=None,
        help="Optional tar archive of unfiltered candidates to extract into input_staging_dir",
    )
    parser.add_argument(
        "--output_tar",
        type=str,
        default=None,
        help="Optional tar archive path for filtered results written from output_staging_dir",
    )
    return parser.parse_args()


def _list_class_image_paths(root: Path) -> Dict[int, List[Path]]:
    class_to_paths: Dict[int, List[Path]] = {}
    for class_idx in range(NUM_CLASSES):
        class_dir = root / f"class_{class_idx}"
        if not class_dir.exists():
            class_to_paths[class_idx] = []
            continue
        class_to_paths[class_idx] = sorted(
            p for p in class_dir.iterdir()
            if p.suffix.lower() in IMAGE_SUFFIXES
        )
    return class_to_paths


def _clear_class_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _sync_candidates_to_local(src_root: Path, dst_root: Path) -> None:
    print("\nSyncing unfiltered candidates from Drive to local staging...")
    dst_root.mkdir(parents=True, exist_ok=True)

    total_copied = 0
    total_skipped = 0
    for class_idx, src_paths in _list_class_image_paths(src_root).items():
        dst_class_dir = dst_root / f"class_{class_idx}"
        copied = 0
        skipped = 0
        if src_paths:
            dst_class_dir.mkdir(parents=True, exist_ok=True)
        for src_path in src_paths:
            dst_path = dst_class_dir / src_path.name
            if dst_path.exists():
                skipped += 1
                continue
            shutil.copy2(src_path, dst_path)
            copied += 1
        total_copied += copied
        total_skipped += skipped
        print(
            f"  {CLASS_NAMES[class_idx]}: copied={copied}, "
            f"skipped_existing={skipped}, total_local={len(src_paths)}"
        )

    print(
        f"Candidate sync complete: copied={total_copied}, "
        f"skipped_existing={total_skipped}"
    )


def _extract_candidates_tar_to_local(src_tar: Path, dst_root: Path) -> None:
    print("\nExtracting unfiltered candidates tar from Drive to local staging...")
    if not src_tar.exists():
        raise FileNotFoundError(f"Input tar not found: {src_tar}")

    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    with tarfile.open(src_tar, "r") as tar:
        for member in tar.getmembers():
            member_path = dst_root / member.name
            if not member_path.resolve().is_relative_to(dst_root.resolve()):
                raise ValueError(f"Unsafe tar member path: {member.name}")
        tar.extractall(path=dst_root)

    print(f"Candidate tar extraction complete: source={src_tar}, dest={dst_root}")


def _resolve_candidate_root(root: Path) -> Path:
    if _has_class_dirs(root):
        return root

    child_dirs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    for child_dir in child_dirs:
        if _has_class_dirs(child_dir):
            print(f"Detected nested candidate root: {child_dir}")
            return child_dir

    return root


def _archive_filtered_to_drive(src_root: Path, dst_tar: Path) -> None:
    print("\nArchiving filtered results from local staging to Drive tar...")
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    if dst_tar.exists():
        dst_tar.unlink()

    with tarfile.open(dst_tar, "w") as tar:
        for class_idx in range(NUM_CLASSES):
            class_dir = src_root / f"class_{class_idx}"
            if not class_dir.exists():
                continue
            tar.add(class_dir, arcname=class_dir.name)

    print(f"Filtered tar archive saved to {dst_tar}")


def _sync_filtered_back_to_drive(src_root: Path, dst_root: Path, overwrite_output: bool) -> None:
    print("\nSyncing filtered results from local staging back to Drive...")
    dst_root.mkdir(parents=True, exist_ok=True)

    if overwrite_output:
        for class_idx in range(NUM_CLASSES):
            _clear_class_dir(dst_root / f"class_{class_idx}")

    total_copied = 0
    total_skipped = 0
    for class_idx, src_paths in _list_class_image_paths(src_root).items():
        dst_class_dir = dst_root / f"class_{class_idx}"
        copied = 0
        skipped = 0
        if src_paths:
            dst_class_dir.mkdir(parents=True, exist_ok=True)
        for src_path in src_paths:
            dst_path = dst_class_dir / src_path.name
            if dst_path.exists():
                skipped += 1
                continue
            shutil.copy2(src_path, dst_path)
            copied += 1
        total_copied += copied
        total_skipped += skipped
        print(
            f"  {CLASS_NAMES[class_idx]}: copied={copied}, "
            f"skipped_existing={skipped}, total_drive={len(src_paths)}"
        )

    print(
        f"Filtered sync complete: copied={total_copied}, "
        f"skipped_existing={total_skipped}"
    )


def main():
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    filter_cfg = cfg["filtering"]
    keep_ratio = args.keep_ratio if args.keep_ratio is not None else filter_cfg["keep_ratio"]
    supplementation_cfg = cfg.get("supplementation", {})
    target_count = (
        args.target_count
        if args.target_count is not None
        else supplementation_cfg.get("target_count_per_class")
    )
    overwrite_output = (
        args.overwrite_output
        if args.overwrite_output is not None
        else filter_cfg.get("overwrite_output", True)
    )
    use_staging = (
        args.input_staging_dir is not None or args.output_staging_dir is not None
    )
    if use_staging and (
        args.input_staging_dir is None or args.output_staging_dir is None
    ):
        raise ValueError(
            "--input_staging_dir and --output_staging_dir must be provided together."
        )
    if args.input_tar is not None and args.input_staging_dir is None:
        raise ValueError("--input_tar requires --input_staging_dir.")
    if args.output_tar is not None and args.output_staging_dir is None:
        raise ValueError("--output_tar requires --output_staging_dir.")

    drive_input_root = Path(filter_cfg["synthetic_dir"])
    drive_output_root = Path(filter_cfg["output_dir"])
    active_input_root = drive_input_root
    active_output_root = drive_output_root

    if use_staging:
        active_input_root = Path(args.input_staging_dir)
        active_output_root = Path(args.output_staging_dir)
        print("\nLocal staging enabled:")
        print(f"  Drive input root        : {drive_input_root}")
        if args.input_tar is not None:
            print(f"  Drive input tar         : {args.input_tar}")
        print(f"  Local input staging root: {active_input_root}")
        print(f"  Local output staging root: {active_output_root}")
        print(f"  Drive output root       : {drive_output_root}")
        if args.output_tar is not None:
            print(f"  Drive output tar        : {args.output_tar}")

    # Load the weak classifier.
    ckpt_dir = cfg["output"]["checkpoint_dir"]
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(
        torch.load(f"{ckpt_dir}/resnet18_best.pt", map_location=device), strict=True
    )
    model = model.to(device)
    model.eval()

    # Load the temperature.
    with open(f"{ckpt_dir}/temperature.json") as f:
        temperature = json.load(f)["temperature"]
    print(f"Loaded T* = {temperature:.4f}")

    # Count real training samples per class.
    data_cfg = cfg["data"]
    split_info = load_split_info(data_cfg["split_file"])
    train_dataset = ISIC2019Dataset(
        data_dir=data_cfg["data_dir"],
        split_ids=split_info["train"],
        transform_mode="cls",
    )
    per_class_count = count_per_class(train_dataset, NUM_CLASSES)

    if target_count is not None:
        if target_count <= 0:
            raise ValueError("--target_count must be positive.")
        k_per_class = {
            c: max(int(target_count) - per_class_count[c], 0)
            for c in range(NUM_CLASSES)
        }
        print(f"\nTop-K filter (supplementation mode, target_count={target_count}):")
    elif args.balance_multiplier is not None:
        if args.balance_multiplier <= 0:
            raise ValueError("--balance_multiplier must be positive.")
        max_train_count = max(per_class_count.values())
        target_total = args.balance_multiplier * max_train_count
        k_per_class = {
            c: max(target_total - per_class_count[c], 0)
            for c in range(NUM_CLASSES)
        }
        print(
            f"\nTop-K filter (balanced mode): target_total={target_total} "
            f"(balance_multiplier={args.balance_multiplier}, max_train_count={max_train_count})"
        )
    else:
        # k_per_class = N × |train_c|
        k_per_class = {c: keep_ratio * per_class_count[c] for c in range(NUM_CLASSES)}
        target_total = None
        print(f"\nTop-K filter (ratio mode, N={keep_ratio}×):")

    if use_staging:
        if args.input_tar is not None:
            _extract_candidates_tar_to_local(Path(args.input_tar), active_input_root)
        else:
            _sync_candidates_to_local(drive_input_root, active_input_root)
        active_input_root = _resolve_candidate_root(active_input_root)
        active_output_root.mkdir(parents=True, exist_ok=True)
        if overwrite_output:
            print("\nClearing local filtered staging directories before Top-K filtering...")
            for class_idx in range(NUM_CLASSES):
                _clear_class_dir(active_output_root / f"class_{class_idx}")

    synthetic_root = active_input_root
    shortages = []
    for idx, name in enumerate(CLASS_NAMES):
        class_dir = synthetic_root / f"class_{idx}"
        if class_dir.exists():
            available = sum(
                1 for p in class_dir.iterdir()
                if p.suffix.lower() in IMAGE_SUFFIXES
            )
        else:
            available = 0

        required = k_per_class[idx]
        gap = required
        if target_count is not None:
            print(
                f"  {name}: train={per_class_count[idx]}, target={target_count}, gap={gap}, "
                f"required={required}, available={available}"
            )
        else:
            target_repr = target_total if target_total is not None else "N/A"
            print(
                f"  {name}: train={per_class_count[idx]}, required={required}, "
                f"available={available}, target_total={target_repr}"
            )
        if available < required:
            shortages.append((name, per_class_count[idx], required, available, required - available))

    if shortages:
        lines = [
            "Insufficient synthetic candidates before Top-K filtering:",
        ]
        for name, train_count, required, available, gap in shortages:
            if target_count is not None:
                lines.append(
                    f"  {name}: train={train_count}, target={target_count}, gap={required}, "
                    f"available={available}, short_by={gap}"
                )
            else:
                lines.append(
                    f"  {name}: required={required}, available={available}, short_by={gap}"
                )
        if target_count is not None:
            lines.append("Increase generation_multiplier and rerun generation + filtering.")
        else:
            lines.append("Increase generation candidates (e.g., oversample ratio) and rerun.")
        raise RuntimeError("\n".join(lines))

    # Run filtering.
    acceptance_rates = topk_filter_per_class(
        model=model,
        temperature=temperature,
        synthetic_dir=str(active_input_root),
        output_dir=str(active_output_root),
        k_per_class=k_per_class,
        inference_batch_size=filter_cfg["inference_batch_size"],
        overwrite_output=overwrite_output,
        device=device,
    )

    if use_staging:
        _sync_filtered_back_to_drive(
            src_root=active_output_root,
            dst_root=drive_output_root,
            overwrite_output=overwrite_output,
        )
        if args.output_tar is not None:
            _archive_filtered_to_drive(
                src_root=active_output_root,
                dst_tar=Path(args.output_tar),
            )

    print("\nAcceptance rates per class:")
    for idx, name in enumerate(CLASS_NAMES):
        rate = acceptance_rates.get(idx, 0.0)
        print(f"  {name}: {rate:.2%}")

    # Save acceptance rates.
    rates_path = Path(ckpt_dir).parent.parent / "results" / "filter_acceptance_rates.json"
    os.makedirs(rates_path.parent, exist_ok=True)
    with open(rates_path, "w") as f:
        json.dump({CLASS_NAMES[k]: v for k, v in acceptance_rates.items()}, f, indent=2)
    print(f"\nAcceptance rates saved to {rates_path}")


if __name__ == "__main__":
    main()
