import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from diffusers import DDIMScheduler

from src.dataset import CLASS_NAMES, NUM_CLASSES
from src.dit_lora import build_dit_with_lora, load_dit_base_transformer, load_vae


def _extract_epsilon_prediction(model_output: torch.Tensor, latent_channels: int) -> torch.Tensor:
    out_channels = model_output.shape[1]
    if out_channels == latent_channels:
        return model_output
    if out_channels == latent_channels * 2:
        return model_output[:, :latent_channels]
    raise ValueError(
        f"Unexpected DiT output channels={out_channels}, expected {latent_channels} or {latent_channels * 2}."
    )


def _resolve_sample_size(model: nn.Module) -> int:
    sample_size = getattr(model.config, "sample_size", 32)
    if isinstance(sample_size, (tuple, list)):
        if len(sample_size) != 2 or sample_size[0] != sample_size[1]:
            raise ValueError(f"Unsupported sample_size: {sample_size}")
        return int(sample_size[0])
    return int(sample_size)


def _autocast_context(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def _sync_class_outputs(staging_class_dir: Path, final_class_dir: Path) -> None:
    final_class_dir.mkdir(parents=True, exist_ok=True)
    for src_path in sorted(staging_class_dir.glob("*.png")):
        dst_path = final_class_dir / src_path.name
        if dst_path.exists():
            continue
        shutil.copy2(src_path, dst_path)


def load_finetuned_dit(
    base_model_id: str = "facebook/DiT-XL-2-256",
    lora_adapter_path: Optional[str] = None,
    vae_model_id: str = "stabilityai/sd-vae-ft-ema",
    latent_scaling_factor: Optional[float] = None,
    target_modules: Optional[Sequence[str]] = None,
    rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Load base DiT, LoRA weights, and a frozen VAE.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if lora_adapter_path is not None:
        model = build_dit_with_lora(
            base_model_id=base_model_id,
            rank=rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            lora_adapter_path=lora_adapter_path,
            is_trainable=False,
        )
    else:
        print("WARNING: lora_adapter_path is None, using base DiT without fine-tuned adapter.")
        model = load_dit_base_transformer(base_model_id)

    model = model.to(device)
    model.eval()

    vae, resolved_scale = load_vae(
        vae_model_id=vae_model_id,
        device=device,
        latent_scaling_factor=latent_scaling_factor,
    )

    model._codex_vae = vae
    model._codex_latent_scaling_factor = resolved_scale
    return model


@torch.no_grad()
def generate_samples(
    model: nn.Module,
    class_label: int,
    num_samples: int,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.0,
    image_size: int = 256,
    batch_size: int = 32,
    vae: Optional[nn.Module] = None,
    latent_scaling_factor: Optional[float] = None,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """
    Run DDIM sampling in latent space.
    """
    del image_size

    if device is None:
        device = next(model.parameters()).device

    if vae is None:
        vae = getattr(model, "_codex_vae", None)
    if vae is None:
        raise ValueError("VAE is required for decoding. Please call load_finetuned_dit(...) first.")

    if latent_scaling_factor is None:
        latent_scaling_factor = getattr(model, "_codex_latent_scaling_factor", None)
    if latent_scaling_factor is None:
        latent_scaling_factor = getattr(getattr(vae, "config", object()), "scaling_factor", 1.0)

    if guidance_scale != 1.0:
        print("WARNING: guidance_scale != 1.0 is currently ignored (class-conditional DiT without CFG branch).")

    scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        beta_schedule="linear",
        clip_sample=False,
    )
    scheduler.set_timesteps(num_inference_steps)

    latent_size = _resolve_sample_size(model)
    latent_channels = int(getattr(model.config, "in_channels", 4))

    all_batches: List[torch.Tensor] = []
    num_batches = (num_samples + batch_size - 1) // batch_size

    vae.eval()

    for batch_idx in range(num_batches):
        curr_batch = min(batch_size, num_samples - batch_idx * batch_size)
        labels = torch.full((curr_batch,), class_label, dtype=torch.long, device=device)

        latents = torch.randn(
            (curr_batch, latent_channels, latent_size, latent_size),
            device=device,
        )

        for t in scheduler.timesteps:
            with _autocast_context(device, amp_dtype):
                timestep_batch = torch.full((curr_batch,), int(t), dtype=torch.long, device=device)
                model_output = model(
                    latents,
                    timestep=timestep_batch,
                    class_labels=labels,
                ).sample
            pred_noise = _extract_epsilon_prediction(model_output, latent_channels)
            latents = scheduler.step(pred_noise, t, latents).prev_sample

        with _autocast_context(device, amp_dtype):
            decoded = vae.decode(latents / float(latent_scaling_factor)).sample

        all_batches.append(decoded.clamp(-1.0, 1.0).cpu())

    return torch.cat(all_batches, dim=0)[:num_samples]


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a [-1, 1] tensor to a PIL image."""
    img = tensor.detach().to(dtype=torch.float32, device="cpu").clamp(-1, 1).add(1).div(2)
    img = img.permute(1, 2, 0).numpy()
    img = (img * 255).astype("uint8")
    return Image.fromarray(img)


@torch.no_grad()
def batch_generate_all_classes(
    model: nn.Module,
    samples_per_class: Dict[int, int],
    output_dir: str,
    staging_dir: Optional[str] = None,
    sampling_batch_size: int = 32,
    num_inference_steps: int = 50,
    guidance_scale: float = 1.0,
    image_size: int = 256,
    vae: Optional[nn.Module] = None,
    latent_scaling_factor: Optional[float] = None,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> None:
    """
    Generate and save synthetic images for all classes.
    """
    if device is None:
        device = next(model.parameters()).device

    output_path = Path(output_dir)
    staging_path = Path(staging_dir) if staging_dir is not None else output_path

    for class_idx in range(NUM_CLASSES):
        n_samples = samples_per_class.get(class_idx, 0)
        if n_samples == 0:
            continue

        final_class_dir = output_path / f"class_{class_idx}"
        final_class_dir.mkdir(parents=True, exist_ok=True)

        class_dir = staging_path / f"class_{class_idx}"
        class_dir.mkdir(parents=True, exist_ok=True)

        existing = list(final_class_dir.glob("*.png")) if staging_dir is not None else list(class_dir.glob("*.png"))
        start_idx = len(existing)
        remaining = n_samples - start_idx
        if remaining <= 0:
            print(
                f"Class {class_idx} ({CLASS_NAMES[class_idx]}): "
                f"already has {start_idx} images, skipping."
            )
            continue

        print(f"Generating {remaining} images for class {class_idx} ({CLASS_NAMES[class_idx]})...")

        saved_count = 0
        progress = tqdm(total=remaining, desc=f"  Saving class_{class_idx}")
        while saved_count < remaining:
            curr_batch = min(sampling_batch_size, remaining - saved_count)
            images = generate_samples(
                model=model,
                class_label=class_idx,
                num_samples=curr_batch,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                image_size=image_size,
                batch_size=curr_batch,
                vae=vae,
                latent_scaling_factor=latent_scaling_factor,
                device=device,
                amp_dtype=amp_dtype,
            )

            for img_tensor in images:
                pil_img = tensor_to_pil(img_tensor)
                save_path = class_dir / f"{start_idx + saved_count:06d}.png"
                pil_img.save(save_path, format="PNG", compress_level=1, optimize=False)
                saved_count += 1
                progress.update(1)

        progress.close()
        if staging_dir is not None:
            _sync_class_outputs(class_dir, final_class_dir)
        print(f"  Saved {saved_count} images to {class_dir}")

    print(f"Batch generation complete. Output: {output_dir}")
