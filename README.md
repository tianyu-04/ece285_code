# ECE285 Final Project

This repository contains the code for an ECE285 course project on medical image classification with synthetic data augmentation. The project uses the ISIC 2019 skin lesion dataset, a LoRA-tuned DiT generator for class-conditional image synthesis, a filtering stage for generated samples, and a ViT-based downstream classifier for evaluation.

## Project Overview

The pipeline is organized around three core ideas:

1. Train a class-conditional diffusion model with LoRA on the real training split.
2. Generate synthetic lesion images and optionally filter them with a weak classifier.
3. Compare downstream classification performance using real-only, real + unfiltered synthetic, and real + filtered synthetic training data.

## Repository Structure

```text
code/
├── configs/        # YAML configs for DiT, filter, and classifier experiments
├── scripts/        # Training, generation, filtering, and evaluation entry points
├── src/            # Dataset, models, metrics, and utility code
└── requirements.txt
```
