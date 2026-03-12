"""
Train DiT-XL/2 with LoRA.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import get_dataloaders
from src.dit_lora import build_dit_with_lora, load_vae, train_dit_lora
from src.utils import load_yaml_config, set_seed, get_tensorboard_writer


def parse_args():
    parser = argparse.ArgumentParser(description="Train DiT-XL/2 with LoRA on ISIC 2019")
    parser.add_argument("--config", type=str, default="configs/dit_lora.yaml")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to PEFT adapter directory to resume from")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_seed(cfg["training"]["seed"])

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data.
    train_loader = get_dataloaders(
        data_dir=cfg["data"]["data_dir"],
        split_file=cfg["data"]["split_file"],
        split="train",
        batch_size=cfg["training"]["batch_size"],
        transform_mode=cfg["data"]["transform_mode"],
        image_size=cfg["model"]["image_size"],
        num_workers=cfg["data"]["num_workers"],
    )
    print(f"Train batches: {len(train_loader)}")

    # Build the model.
    model = build_dit_with_lora(
        base_model_id=cfg["model"]["base_model_id"],
        rank=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"].get("target_modules", ["to_q", "to_k", "to_v"]),
        lora_adapter_path=args.resume,
        is_trainable=True,
    )

    vae, latent_scaling_factor = load_vae(
        vae_model_id=cfg["model"]["vae_model_id"],
        device=device,
        latent_scaling_factor=cfg["model"].get("latent_scaling_factor"),
    )

    writer = get_tensorboard_writer(cfg["output"]["log_dir"])

    # Train.
    train_dit_lora(
        model=model,
        vae=vae,
        latent_scaling_factor=latent_scaling_factor,
        train_loader=train_loader,
        num_epochs=cfg["training"]["num_epochs"],
        lr=cfg["training"]["learning_rate"],
        batch_size=cfg["training"]["batch_size"],
        precision=cfg["training"]["precision"],
        grad_ckpt=cfg["training"]["gradient_checkpointing"],
        gradient_accumulation_steps=cfg["training"].get("gradient_accumulation_steps", 1),
        warmup_steps=cfg["training"]["warmup_steps"],
        weight_decay=cfg["training"]["weight_decay"],
        save_every_n_epochs=cfg["training"]["save_every_n_epochs"],
        checkpoint_dir=cfg["output"]["checkpoint_dir"],
        log_dir=cfg["output"]["log_dir"],
        device=device,
        writer=writer,
    )

    writer.close()
    print("DiT LoRA training complete.")


if __name__ == "__main__":
    main()
