import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(model: torch.nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    # Works with HuggingFace PEFT-wrapped models.
    state_dict = model.state_dict()
    torch.save(state_dict, path)


def load_checkpoint(
    model: torch.nn.Module,
    path: str,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    return model


def save_images_grid(
    images: Union[List, torch.Tensor],
    path: str,
    nrow: int = 4,
    title: Optional[str] = None,
) -> None:
    """
    Save an image grid.
    """
    from PIL import Image
    import math

    if isinstance(images, torch.Tensor):
        # Normalize to [0, 1].
        images = images.detach().cpu()
        if images.min() < 0:
            images = (images + 1) / 2.0
        images = [transforms_to_pil(img) for img in images]

    n = len(images)
    ncols = min(nrow, n)
    nrows = math.ceil(n / ncols)
    w, h = images[0].size
    grid = Image.new("RGB", (ncols * w, nrows * h))

    for idx, img in enumerate(images):
        r, c = divmod(idx, ncols)
        grid.paste(img, (c * w, r * h))

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    if title:
        fig, ax = plt.subplots(figsize=(ncols * 2, nrows * 2))
        ax.imshow(np.array(grid))
        ax.set_title(title)
        ax.axis("off")
        fig.savefig(path, bbox_inches="tight", dpi=100)
        plt.close(fig)
    else:
        grid.save(path)


def transforms_to_pil(tensor: torch.Tensor):
    """Tensor [C, H, W] (0~1) → PIL Image。"""
    from PIL import Image
    arr = tensor.clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def log_metrics(
    metrics_dict: Dict[str, float],
    epoch: int,
    writer,
) -> None:
    """Write metrics to TensorBoard."""
    for key, value in metrics_dict.items():
        writer.add_scalar(key, value, epoch)


def load_yaml_config(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_tensorboard_writer(log_dir: str):
    from torch.utils.tensorboard import SummaryWriter
    os.makedirs(log_dir, exist_ok=True)
    return SummaryWriter(log_dir=log_dir)


def count_per_class(dataset, num_classes: Optional[int] = None) -> Dict[int, int]:
    """Count samples per class."""
    if num_classes is None:
        from src.dataset import NUM_CLASSES
        num_classes = NUM_CLASSES
    counts = {i: 0 for i in range(num_classes)}
    for _, label in dataset.samples:
        counts[int(label)] += 1
    return counts
