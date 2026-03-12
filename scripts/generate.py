"""
Generate synthetic images with DiT LoRA.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import CLASS_NAMES, NUM_CLASSES, load_split_info, ISIC2019Dataset
from src.sample import batch_generate_all_classes, load_finetuned_dit
from src.utils import load_yaml_config, set_seed, count_per_class


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic images with DiT LoRA")
    parser.add_argument("--dit_config",   type=str, default="configs/dit_lora.yaml")
    parser.add_argument("--lora_adapter", type=str,
                        default="outputs/checkpoints/dit_lora/adapter_final",
                        help="Path to PEFT adapter directory")
    parser.add_argument("--output_dir",   type=str,
                        default="data/synthetic/unfiltered")
    parser.add_argument("--staging_dir",  type=str, default=None,
                        help="Optional local staging directory before syncing to output_dir")
    parser.add_argument("--target_count", type=int, default=None,
                        help="Target count per class for supplementation mode")
    parser.add_argument("--generation_multiplier", type=int, default=None,
                        help="Multiplier for class gap in supplementation mode")
    parser.add_argument("--oversample_ratio", type=int, default=10,
                        help="Legacy mode: generate M * |train_c| per class")
    parser.add_argument("--batch_size",   type=int, default=32)
    parser.add_argument("--num_steps",    type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--seed",         type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml_config(args.dit_config)
    set_seed(args.seed)

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        print(f"Using AMP dtype: {amp_dtype}")

    # Count real training samples per class.
    split_info = load_split_info(cfg["data"]["split_file"])
    train_dataset = ISIC2019Dataset(
        data_dir=cfg["data"]["data_dir"],
        split_ids=split_info["train"],
        transform_mode="cls",
    )
    per_class_count = count_per_class(train_dataset, NUM_CLASSES)
    print("Real train set per-class counts:")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {name}: {per_class_count[idx]}")

    supplementation_cfg = cfg.get("supplementation", {})
    target_count = (
        args.target_count
        if args.target_count is not None
        else supplementation_cfg.get("target_count_per_class")
    )
    generation_multiplier = args.generation_multiplier

    if target_count is not None:
        if generation_multiplier is None:
            generation_multiplier = 5
        if target_count <= 0:
            raise ValueError("--target_count must be positive.")
        if generation_multiplier <= 0:
            raise ValueError("--generation_multiplier must be positive.")

        samples_per_class = {}
        print(
            f"\nWill generate in supplementation mode "
            f"(target_count={target_count}, generation_multiplier={generation_multiplier}x gap):"
        )
        for idx, name in enumerate(CLASS_NAMES):
            gap = max(int(target_count) - per_class_count[idx], 0)
            generate_count = int(generation_multiplier) * gap
            samples_per_class[idx] = generate_count
            print(
                f"  {name}: train={per_class_count[idx]}, gap={gap}, generate={generate_count}"
            )
    else:
        print(
            f"WARNING: running generate.py in legacy oversample mode "
            f"(oversample_ratio={args.oversample_ratio})."
        )
        samples_per_class = {
            c: args.oversample_ratio * per_class_count[c]
            for c in range(NUM_CLASSES)
        }
        print(f"\nWill generate (legacy M={args.oversample_ratio}x):")
        for idx, name in enumerate(CLASS_NAMES):
            print(f"  {name}: train={per_class_count[idx]}, generate={samples_per_class[idx]}")

    # Load the fine-tuned DiT.
    model = load_finetuned_dit(
        base_model_id=cfg["model"]["base_model_id"],
        lora_adapter_path=args.lora_adapter,
        vae_model_id=cfg["model"]["vae_model_id"],
        latent_scaling_factor=cfg["model"].get("latent_scaling_factor"),
        target_modules=cfg["lora"].get("target_modules", ["to_q", "to_k", "to_v"]),
        rank=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        device=device,
    )

    # Generate images.
    batch_generate_all_classes(
        model=model,
        samples_per_class=samples_per_class,
        output_dir=args.output_dir,
        staging_dir=args.staging_dir,
        sampling_batch_size=args.batch_size,
        num_inference_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        image_size=cfg["model"]["image_size"],
        device=device,
        amp_dtype=amp_dtype,
    )

    print(f"\nGeneration complete. Images saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
