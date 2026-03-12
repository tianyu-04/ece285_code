"""Evaluate the ablation runs on the test split."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader

from src.classifier import build_vit_b16, evaluate_classifier
from src.dataset import CLASS_NAMES, NUM_CLASSES, ISIC2019Dataset, SyntheticDataset, get_dataloaders, load_split_info
from src.metrics import compute_fid, compute_kid
from src.utils import load_checkpoint, load_yaml_config, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ablation experiments")
    parser.add_argument("--config", type=str, default="configs/classifier_baseline.yaml")
    parser.add_argument("--compute_fid", action="store_true", help="Also compute FID/KID (slow)")
    parser.add_argument("--synthetic_unfiltered_dir", type=str, default=None)
    parser.add_argument("--synthetic_filtered_dir", type=str, default=None)
    parser.add_argument("--fid_batch_size", type=int, default=128)
    parser.add_argument("--fid_max_samples", type=int, default=None)
    return parser.parse_args()


EXPERIMENT_CONFIGS = {
    "E1": {"ckpt": "E1_ViT_real_best.pt"},
    "E2": {"ckpt": "E2_ViT_unfiltered_best.pt"},
    "E3": {"ckpt": "E3_ViT_filtered_best.pt"},
}

def load_model(exp_name: str, ckpt_dir: str, device: torch.device):
    exp_cfg = EXPERIMENT_CONFIGS[exp_name]
    model = build_vit_b16(num_classes=NUM_CLASSES)

    ckpt_path = os.path.join(ckpt_dir, exp_cfg["ckpt"])
    if not os.path.exists(ckpt_path):
        print(f"  WARNING: checkpoint not found: {ckpt_path}")
        return None
    load_checkpoint(model, ckpt_path, device)
    return model.to(device)


def main():
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_cfg = cfg["data"]
    ckpt_dir = cfg["output"]["checkpoint_dir"]
    results_dir = cfg["output"]["results_dir"]
    figures_dir = str(Path(results_dir).parent / "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    experiment_configs = EXPERIMENT_CONFIGS
    experiment_names = list(experiment_configs.keys())

    test_loader = get_dataloaders(
        data_dir=data_cfg["data_dir"],
        split_file=data_cfg["split_file"],
        split="test",
        batch_size=64,
        transform_mode="val",
        image_size=224,
        num_workers=data_cfg["num_workers"],
        shuffle=False,
    )

    all_results = {}

    for exp_name in experiment_names:
        print(f"\nEvaluating {exp_name}...")
        model = load_model(exp_name, ckpt_dir, device)
        if model is None:
            print(f"  Skipping {exp_name} (no checkpoint)")
            continue

        metrics = evaluate_classifier(model, test_loader, device)
        all_results[exp_name] = metrics

        print(f"  Macro-F1:           {metrics['macro_f1']:.4f}")
        print(f"  Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}")
        print(f"  Macro-Recall:       {metrics['macro_recall']:.4f}")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  AUC:       {metrics['auc']:.4f}")
        per_f1 = metrics["per_class_f1"]
        for idx, name in enumerate(CLASS_NAMES):
            print(f"    {name}: {per_f1[idx]:.4f}")

    rows = []
    for exp_name, metrics in all_results.items():
        row = {
            "Experiment": exp_name,
            "Macro-F1": metrics["macro_f1"],
            "Balanced-Accuracy": metrics["balanced_accuracy"],
            "Macro-Recall": metrics["macro_recall"],
            "Accuracy": metrics["accuracy"],
            "AUC": metrics["auc"],
        }
        for idx, name in enumerate(CLASS_NAMES):
            row[f"F1_{name}"] = metrics["per_class_f1"][idx]
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(results_dir, "all_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    if not df.empty:
        print(
            df[["Experiment", "Macro-F1", "Balanced-Accuracy", "Macro-Recall", "Accuracy", "AUC"]]
            .to_string(index=False)
        )

    if all_results:
        exps = list(all_results.keys())
        mf1s = [all_results[e]["macro_f1"] for e in exps]
        bal_accs = [all_results[e]["balanced_accuracy"] for e in exps]
        macro_recalls = [all_results[e]["macro_recall"] for e in exps]

        x = np.arange(len(exps))
        width = 0.24
        fig, ax = plt.subplots(figsize=(10, 5))
        bars1 = ax.bar(x - width, mf1s, width, label="Macro-F1", color="coral")
        bars2 = ax.bar(x, bal_accs, width, label="Balanced Accuracy", color="steelblue")
        bars3 = ax.bar(x + width, macro_recalls, width, label="Macro-Recall", color="seagreen")
        ax.set_xticks(x)
        ax.set_xticklabels(exps)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Primary Metrics on Test Set")
        ax.legend()
        ax.bar_label(bars1, fmt="%.3f", padding=2, fontsize=8)
        ax.bar_label(bars2, fmt="%.3f", padding=2, fontsize=8)
        ax.bar_label(bars3, fmt="%.3f", padding=2, fontsize=8)
        plt.tight_layout()
        fig.savefig(os.path.join(figures_dir, "primary_metrics_bar.png"), dpi=150)
        plt.close(fig)
        print(f"Saved bar chart: {figures_dir}/primary_metrics_bar.png")

        per_class_matrix = [all_results[exp_name]["per_class_f1"] for exp_name in exps]
        per_class_df = pd.DataFrame(per_class_matrix, index=exps, columns=CLASS_NAMES)
        fig, ax = plt.subplots(figsize=(12, 4))
        sns.heatmap(
            per_class_df,
            annot=True,
            fmt=".3f",
            cmap="YlOrRd",
            vmin=0,
            vmax=1,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_title("Per-Class F1 Scores")
        ax.set_xlabel("Class")
        ax.set_ylabel("Experiment")
        plt.tight_layout()
        fig.savefig(os.path.join(figures_dir, "per_class_f1_heatmap.png"), dpi=150)
        plt.close(fig)
        print(f"Saved heatmap: {figures_dir}/per_class_f1_heatmap.png")

    if args.compute_fid:
        print("\nComputing FID/KID (this may take a while)...")
        _plot_fid_kid(
            cfg=cfg,
            device=device,
            figures_dir=figures_dir,
            results_dir=results_dir,
            synthetic_unfiltered_dir=(
                args.synthetic_unfiltered_dir
                if args.synthetic_unfiltered_dir is not None
                else data_cfg.get("synthetic_unfiltered_dir", "data/synthetic/unfiltered")
            ),
            synthetic_filtered_dir=(
                args.synthetic_filtered_dir
                if args.synthetic_filtered_dir is not None
                else data_cfg.get("synthetic_filtered_dir", "data/synthetic/filtered")
            ),
            fid_batch_size=args.fid_batch_size,
            fid_max_samples=args.fid_max_samples,
        )

    with open(os.path.join(results_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)


def _plot_fid_kid(
    cfg,
    device,
    figures_dir,
    results_dir,
    synthetic_unfiltered_dir,
    synthetic_filtered_dir,
    fid_batch_size,
    fid_max_samples,
):
    split_info = load_split_info(cfg["data"]["split_file"])
    real_ds = ISIC2019Dataset(
        data_dir=cfg["data"]["data_dir"],
        split_ids=split_info["train"],
        transform_mode="fid",
        image_size=299,
    )
    real_loader = DataLoader(
        real_ds,
        batch_size=fid_batch_size,
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    results = {}
    for label, syn_dir in [
        ("unfiltered", synthetic_unfiltered_dir),
        ("filtered", synthetic_filtered_dir),
    ]:
        syn_ds = SyntheticDataset(syn_dir, transform_mode="fid", image_size=299)
        if len(syn_ds) == 0:
            print(f"  No synthetic images in {syn_dir}, skipping FID/KID")
            continue

        syn_loader = DataLoader(
            syn_ds,
            batch_size=fid_batch_size,
            shuffle=False,
            num_workers=cfg["data"]["num_workers"],
        )

        fid = compute_fid(
            real_loader,
            syn_loader,
            device=device,
            batch_size=fid_batch_size,
            max_samples=fid_max_samples,
        )
        kid = compute_kid(
            real_loader,
            syn_loader,
            device=device,
            batch_size=fid_batch_size,
            max_samples=fid_max_samples,
        )
        results[label] = {"FID": fid, "KID": kid}
        print(f"  {label}: FID={fid:.2f}, KID={kid:.6f}")

    if len(results) == 2:
        labels = list(results.keys())
        fids = [results[l]["FID"] for l in labels]
        kids = [results[l]["KID"] * 1000 for l in labels]

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, vals, metric in zip(axes, [fids, kids], ["FID", "KID (x1e3)"]):
            ax.bar(labels, vals, color=["steelblue", "coral"])
            ax.set_title(metric)
            ax.set_ylabel(metric)
            for i, v in enumerate(vals):
                ax.text(i, v + 0.01 * max(vals), f"{v:.2f}", ha="center", fontsize=9)
        plt.suptitle("FID / KID: Unfiltered vs Filtered Synthetic Images")
        plt.tight_layout()
        fig.savefig(os.path.join(figures_dir, "fid_kid_scatter.png"), dpi=150)
        plt.close(fig)
        print(f"Saved FID/KID plot: {figures_dir}/fid_kid_scatter.png")

    with open(os.path.join(results_dir, "fid_kid.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
