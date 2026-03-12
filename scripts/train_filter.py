"""
Train the weak classifier and calibrate temperature.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import get_dataloaders
from src.filter import calibrate_temperature, train_weak_classifier
from src.utils import load_yaml_config, set_seed
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Train weak classifier (ResNet-18) for filtering")
    parser.add_argument("--config", type=str, default="configs/filter.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    wc_cfg = cfg["weak_classifier"]
    data_cfg = cfg["data"]

    train_loader = get_dataloaders(
        data_dir=data_cfg["data_dir"],
        split_file=data_cfg["split_file"],
        split="train",
        batch_size=wc_cfg["batch_size"],
        transform_mode=data_cfg["transform_mode"],
        image_size=data_cfg["image_size"],
        num_workers=data_cfg["num_workers"],
    )
    val_loader = get_dataloaders(
        data_dir=data_cfg["data_dir"],
        split_file=data_cfg["split_file"],
        split="val",
        batch_size=wc_cfg["batch_size"],
        transform_mode="val",
        image_size=data_cfg["image_size"],
        num_workers=data_cfg["num_workers"],
    )

    checkpoint_path = f"{cfg['output']['checkpoint_dir']}/resnet18_best.pt"

    # Train the weak classifier.
    model = train_weak_classifier(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=wc_cfg["num_epochs"],
        batch_size=wc_cfg["batch_size"],
        lr=wc_cfg["learning_rate"],
        momentum=wc_cfg["momentum"],
        weight_decay=wc_cfg["weight_decay"],
        step_size=wc_cfg["step_size"],
        gamma=wc_cfg["gamma"],
        checkpoint_path=checkpoint_path,
        device=device,
    )

    # Calibrate temperature.
    temperature = calibrate_temperature(
        model=model,
        val_loader=val_loader,
        lr=cfg["temperature_scaling"]["lr"],
        max_iter=cfg["temperature_scaling"]["max_iter"],
        device=device,
    )

    # Save the temperature.
    import json, os
    temp_path = f"{cfg['output']['checkpoint_dir']}/temperature.json"
    os.makedirs(cfg["output"]["checkpoint_dir"], exist_ok=True)
    with open(temp_path, "w") as f:
        json.dump({"temperature": temperature}, f)
    print(f"Temperature T* = {temperature:.4f} saved to {temp_path}")


if __name__ == "__main__":
    main()
