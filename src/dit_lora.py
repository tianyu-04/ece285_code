import math
import os
import shutil
from contextlib import nullcontext
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusers import AutoencoderKL, DDPMScheduler, DiffusionPipeline
from peft import LoraConfig, PeftModel, get_peft_model

from src.utils import log_metrics


def _resolve_latent_scaling_factor(
    vae: AutoencoderKL,
    latent_scaling_factor: Optional[float],
) -> float:
    if latent_scaling_factor is not None:
        return float(latent_scaling_factor)
    if hasattr(vae, "config") and hasattr(vae.config, "scaling_factor"):
        return float(vae.config.scaling_factor)
    return 1.0


def _extract_epsilon_prediction(model_output: torch.Tensor, latent_channels: int) -> torch.Tensor:
    """
    DiT may output 2*C channels; only keep the noise prediction.
    """
    out_channels = model_output.shape[1]
    if out_channels == latent_channels:
        return model_output
    if out_channels == latent_channels * 2:
        return model_output[:, :latent_channels]
    raise ValueError(
        f"Unexpected DiT output channels={out_channels}, expected {latent_channels} or {latent_channels * 2}."
    )


def _load_peft_adapter(
    base_model: nn.Module,
    adapter_path: str,
    is_trainable: bool,
) -> PeftModel:
    try:
        return PeftModel.from_pretrained(base_model, adapter_path, is_trainable=is_trainable)
    except TypeError:
        model = PeftModel.from_pretrained(base_model, adapter_path)
        for name, param in model.named_parameters():
            param.requires_grad = is_trainable and ("lora_" in name or "adapter_" in name)
        return model


def load_dit_base_transformer(base_model_id: str) -> nn.Module:
    """Load the DiT transformer component from a pipeline checkpoint."""
    pipeline = DiffusionPipeline.from_pretrained(base_model_id)
    return pipeline.transformer


def build_dit_with_lora(
    base_model_id: str = "facebook/DiT-XL-2-256", #facebook/DiT-XL-2-256
    rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    target_modules: Optional[Sequence[str]] = None,
    lora_adapter_path: Optional[str] = None,
    is_trainable: bool = True,
) -> nn.Module:
    """
    Load DiT-XL/2 and attach or restore LoRA.
    """
    if target_modules is None:
        target_modules = ["to_q", "to_k", "to_v"]

    print(f"Loading DiT base model: {base_model_id}")
    base_model = load_dit_base_transformer(base_model_id)

    if lora_adapter_path is not None:
        if not os.path.isdir(lora_adapter_path):
            raise FileNotFoundError(f"LoRA adapter directory not found: {lora_adapter_path}")
        model = _load_peft_adapter(base_model, lora_adapter_path, is_trainable=is_trainable)
        print(f"Loaded LoRA adapter from: {lora_adapter_path}")
    else:
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=lora_alpha,
            target_modules=list(target_modules),
            lora_dropout=lora_dropout,
            bias="none",
        )
        model = get_peft_model(base_model, lora_config)

    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return model


def load_vae(
    vae_model_id: str,
    device: torch.device,
    latent_scaling_factor: Optional[float] = None,
) -> Tuple[AutoencoderKL, float]:
    """Load a frozen VAE and return its latent scaling factor."""
    vae = AutoencoderKL.from_pretrained(vae_model_id)
    vae = vae.to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False

    resolved_scale = _resolve_latent_scaling_factor(vae, latent_scaling_factor)
    print(f"Loaded VAE: {vae_model_id} | latent_scaling_factor={resolved_scale}")
    return vae, resolved_scale


def _resolve_amp_setup(device: torch.device, precision: str):
    if device.type != "cuda":
        return None, None

    use_bf16 = precision == "bf16" and torch.cuda.is_bf16_supported()
    use_fp16 = precision == "fp16" and not use_bf16

    if use_bf16:
        return torch.bfloat16, None
    if use_fp16:
        return torch.float16, GradScaler()
    return None, None


def train_dit_lora(
    model: nn.Module,
    vae: AutoencoderKL,
    latent_scaling_factor: float,
    train_loader: DataLoader,
    num_epochs: int = 50,
    lr: float = 2e-4,
    batch_size: int = 32,
    precision: str = "bf16",
    grad_ckpt: bool = True,
    gradient_accumulation_steps: int = 1,
    warmup_steps: int = 500,
    weight_decay: float = 0.01,
    save_every_n_epochs: int = 10,
    checkpoint_dir: str = "outputs/checkpoints/dit_lora",
    log_dir: str = "outputs/logs/dit_lora",
    device: Optional[torch.device] = None,
    writer=None,
) -> nn.Module:
    """
    Train DiT LoRA in latent space.
    """
    del batch_size, log_dir  # Kept for backward compatibility.

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    vae = vae.to(device)
    vae.eval()

    if grad_ckpt and hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()

    grad_acc_steps = max(1, int(gradient_accumulation_steps))

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        beta_schedule="linear",
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=weight_decay,
    )

    updates_per_epoch = math.ceil(len(train_loader) / grad_acc_steps)
    total_updates = max(1, num_epochs * updates_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_updates - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    for pg in optimizer.param_groups:
        pg["lr"] = lr * lr_lambda(0)

    amp_dtype, scaler = _resolve_amp_setup(device, precision)

    os.makedirs(checkpoint_dir, exist_ok=True)
    latent_channels = int(getattr(model.config, "in_channels", 4))

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"DiT Epoch {epoch}/{num_epochs}")
        for step, batch in enumerate(pbar):
            images, class_labels = batch
            images = images.to(device)
            class_labels = class_labels.to(device)

            with torch.no_grad():
                latents = vae.encode(images).latent_dist.sample()
                latents = latents * latent_scaling_factor

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.num_train_timesteps,
                (latents.shape[0],),
                device=device,
                dtype=torch.long,
            )
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            amp_context = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with amp_context:
                model_output = model(
                    noisy_latents,
                    timestep=timesteps,
                    class_labels=class_labels,
                ).sample
                pred_noise = _extract_epsilon_prediction(model_output, latent_channels)
                loss = nn.functional.mse_loss(pred_noise, noise)
                loss = loss / grad_acc_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_is_update = ((step + 1) % grad_acc_steps == 0) or (step == len(train_loader) - 1)
            if step_is_update:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            display_loss = loss.item() * grad_acc_steps
            epoch_loss += display_loss
            pbar.set_postfix({"loss": f"{display_loss:.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

        avg_loss = epoch_loss / max(1, len(train_loader))
        print(f"Epoch {epoch}/{num_epochs} — avg loss: {avg_loss:.4f}")
        if writer is not None:
            log_metrics({"train/dit_loss": avg_loss}, epoch, writer)

        if epoch % save_every_n_epochs == 0:
            adapter_dir = os.path.join(checkpoint_dir, f"adapter_epoch_{epoch}")
            if os.path.isdir(adapter_dir):
                shutil.rmtree(adapter_dir)
            model.save_pretrained(adapter_dir)
            print(f"Saved LoRA adapter: {adapter_dir}")

    final_dir = os.path.join(checkpoint_dir, "adapter_final")
    if os.path.isdir(final_dir):
        shutil.rmtree(final_dir)
    model.save_pretrained(final_dir)
    print(f"Saved final LoRA adapter: {final_dir}")

    return model
