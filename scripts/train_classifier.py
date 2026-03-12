"""Train the downstream classifier for the ablation runs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader

from src.classifier import build_vit_b16, train_classifier
from src.dataset import (
    NUM_CLASSES, HybridDataset, ISIC2019Dataset,
    build_balanced_sampler,
    get_dataloaders, load_split_info,
)
from src.utils import load_yaml_config, set_seed, get_tensorboard_writer, count_per_class


def parse_args():
    parser = argparse.ArgumentParser(description="Train downstream classifier")
    parser.add_argument("--config",     type=str, default="configs/classifier_baseline.yaml")
    parser.add_argument("--experiment", type=str, default="e1",
                        choices=["e1", "e2", "e3"],
                        help="Which experiment to run")
    parser.add_argument("--synthetic_ratio", type=int, default=1,
                        help="N for HybridDataset (E2/E3)")
    parser.add_argument(
        "--target_count",
        type=int,
        default=None,
        help="Target count per class for supplementation mode (E2/E3).",
    )
    parser.add_argument(
        "--use_balanced_sampling_for_overflow",
        action="store_true",
        default=None,
        help="Use balanced sampling for E2/E3 when any real class exceeds target_count.",
    )
    parser.add_argument(
        "--disable_balanced_sampling_for_overflow",
        dest="use_balanced_sampling_for_overflow",
        action="store_false",
        help="Disable balanced sampling for overflow classes in supplementation mode.",
    )
    parser.add_argument(
        "--balance_multiplier",
        type=int,
        default=None,
        help="If set, target per-class total = balance_multiplier * max_train_count for hybrid experiments.",
    )
    parser.add_argument("--synthetic_unfiltered_dir", type=str, default=None,
                        help="Override synthetic root for E2")
    parser.add_argument("--synthetic_filtered_dir", type=str, default=None,
                        help="Override synthetic root for E3")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Experiment: {args.experiment.upper()}")

    data_cfg = cfg["data"]
    split_info = load_split_info(data_cfg["split_file"])
    synthetic_unfiltered_dir = (
        args.synthetic_unfiltered_dir
        if args.synthetic_unfiltered_dir is not None
        else data_cfg.get("synthetic_unfiltered_dir", "data/synthetic/unfiltered")
    )
    synthetic_filtered_dir = (
        args.synthetic_filtered_dir
        if args.synthetic_filtered_dir is not None
        else data_cfg.get("synthetic_filtered_dir", "data/synthetic/filtered")
    )

    exp = args.experiment.lower()
    supplementation_cfg = cfg.get("supplementation", {})
    target_count = (
        args.target_count
        if args.target_count is not None
        else supplementation_cfg.get("target_count_per_class")
    )
    use_balanced_sampling_for_overflow = (
        args.use_balanced_sampling_for_overflow
        if args.use_balanced_sampling_for_overflow is not None
        else supplementation_cfg.get("use_balanced_sampling_for_overflow", True)
    )

    model_cfg = cfg["vit"]
    model = build_vit_b16(num_classes=NUM_CLASSES)
    exp_name = {
        "e1": "E1_ViT_real",
        "e2": "E2_ViT_unfiltered",
        "e3": "E3_ViT_filtered",
    }[exp]
    transform_train = model_cfg["transform_mode"]

    bs = model_cfg["batch_size"]
    num_workers = data_cfg["num_workers"]
    image_size = model_cfg["image_size"]

    real_train_dataset = ISIC2019Dataset(
        data_dir=data_cfg["data_dir"],
        split_ids=split_info["train"],
        transform_mode=transform_train,
        image_size=image_size,
    )

    per_class_count = count_per_class(real_train_dataset, NUM_CLASSES)
    balance_target_total = None
    if target_count is not None and exp in ("e2", "e3"):
        if target_count <= 0:
            raise ValueError("--target_count must be positive.")
        balance_target_total = int(target_count)
        print(f"Supplementation mode enabled: target_count={balance_target_total}")
    elif args.balance_multiplier is not None:
        if args.balance_multiplier <= 0:
            raise ValueError("--balance_multiplier must be positive.")
        max_train_count = max(per_class_count.values())
        balance_target_total = args.balance_multiplier * max_train_count
        print(
            f"Balanced hybrid mode enabled: target_total={balance_target_total} "
            f"(balance_multiplier={args.balance_multiplier}, max_train_count={max_train_count})"
        )

    overflow_exists = (
        balance_target_total is not None
        and exp in ("e2", "e3")
        and any(count > balance_target_total for count in per_class_count.values())
    )

    if exp == "e1":
        train_dataset = real_train_dataset
    elif exp == "e2":
        train_dataset = HybridDataset(
            real_dataset=real_train_dataset,
            synthetic_root=synthetic_unfiltered_dir,
            ratio=args.synthetic_ratio if balance_target_total is None else None,
            target_total_per_class=balance_target_total,
            strict_shortage=True,
            transform_mode=transform_train,
            image_size=image_size,
        )
    elif exp == "e3":
        train_dataset = HybridDataset(
            real_dataset=real_train_dataset,
            synthetic_root=synthetic_filtered_dir,
            ratio=args.synthetic_ratio if balance_target_total is None else None,
            target_total_per_class=balance_target_total,
            strict_shortage=True,
            transform_mode=transform_train,
            image_size=image_size,
        )
    else:
        raise ValueError(f"Unsupported experiment: {exp}")

    sampler = None
    if overflow_exists and use_balanced_sampling_for_overflow:
        sampler = build_balanced_sampler(train_dataset)
        print(
            "Balanced sampling enabled for overflow classes in supplementation mode "
            f"(target_count={balance_target_total})."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = get_dataloaders(
        data_dir=data_cfg["data_dir"],
        split_file=data_cfg["split_file"],
        split="val",
        batch_size=bs,
        transform_mode="val",
        image_size=image_size,
        num_workers=num_workers,
    )

    checkpoint_path = f"{cfg['output']['checkpoint_dir']}/{exp_name}_best.pt"
    log_dir = f"{cfg['output']['log_dir']}/{exp_name}"
    writer = get_tensorboard_writer(log_dir)

    model = train_classifier(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=model_cfg,
        checkpoint_path=checkpoint_path,
        device=device,
        writer=writer,
    )
    writer.close()
    print(f"Training complete. Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
