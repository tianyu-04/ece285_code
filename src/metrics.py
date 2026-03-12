from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


def compute_classification_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    y_score: np.ndarray,
) -> Dict:
    """
    Compute classification metrics from labels and probabilities.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()

    try:
        auc = roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy),
        "auc": float(auc),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_recall": float(macro_recall),
        "per_class_f1": per_class_f1,
    }


def compute_fid(
    real_images: Union[torch.Tensor, DataLoader],
    generated_images: Union[torch.Tensor, DataLoader],
    device: Optional[torch.device] = None,
    batch_size: int = 128,
    max_samples: Optional[int] = None,
) -> float:
    """
    Compute FID with Inception-v3 features.
    """
    import scipy.linalg

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_features = _extract_inception_features(
        real_images, device=device, batch_size=batch_size, max_samples=max_samples
    )
    gen_features = _extract_inception_features(
        generated_images, device=device, batch_size=batch_size, max_samples=max_samples
    )

    if len(real_features) < 2 or len(gen_features) < 2:
        raise ValueError("Need at least 2 samples in both real and generated sets to compute FID.")

    mu_r, sigma_r = real_features.mean(0), np.cov(real_features, rowvar=False)
    mu_g, sigma_g = gen_features.mean(0), np.cov(gen_features, rowvar=False)

    diff = mu_r - mu_g
    covmean, _ = scipy.linalg.sqrtm(sigma_r @ sigma_g, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma_r + sigma_g - 2 * covmean))
    return fid


def compute_kid(
    real_images: Union[torch.Tensor, DataLoader],
    generated_images: Union[torch.Tensor, DataLoader],
    device: Optional[torch.device] = None,
    batch_size: int = 128,
    degree: int = 3,
    gamma: Optional[float] = None,
    coef: float = 1.0,
    n_subsets: int = 100,
    subset_size: int = 1000,
    max_samples: Optional[int] = None,
) -> float:
    """
    Compute KID with an unbiased polynomial-kernel MMD estimate.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_features = _extract_inception_features(
        real_images, device=device, batch_size=batch_size, max_samples=max_samples
    )
    gen_features = _extract_inception_features(
        generated_images, device=device, batch_size=batch_size, max_samples=max_samples
    )

    n_r = len(real_features)
    n_g = len(gen_features)
    if n_r < 2 or n_g < 2:
        raise ValueError("Need at least 2 samples in both real and generated sets to compute KID.")

    if gamma is None:
        gamma = 1.0 / real_features.shape[1]

    subset_n = min(subset_size, n_r, n_g)
    if subset_n < 2:
        raise ValueError("subset_size must be >=2 after clipping by dataset size.")

    rng = np.random.default_rng(42)
    kid_scores = []
    for _ in range(n_subsets):
        idx_r = rng.choice(n_r, size=subset_n, replace=False)
        idx_g = rng.choice(n_g, size=subset_n, replace=False)
        x = real_features[idx_r]
        y = gen_features[idx_g]

        k_xx = _poly_kernel(x, x, degree, gamma, coef)
        k_yy = _poly_kernel(y, y, degree, gamma, coef)
        k_xy = _poly_kernel(x, y, degree, gamma, coef)

        m, n = len(x), len(y)
        mmd2 = (
            (k_xx.sum() - np.diag(k_xx).sum()) / (m * (m - 1))
            + (k_yy.sum() - np.diag(k_yy).sum()) / (n * (n - 1))
            - 2 * k_xy.mean()
        )
        kid_scores.append(mmd2)

    return float(np.mean(kid_scores))


def _poly_kernel(x: np.ndarray, y: np.ndarray, degree: int, gamma: float, coef: float) -> np.ndarray:
    return (gamma * x @ y.T + coef) ** degree


def _normalize_for_inception(batch: torch.Tensor) -> torch.Tensor:
    """
    Normalize images to [0, 1] for Inception.
    """
    if batch.min().item() < 0:
        batch = (batch + 1.0) / 2.0
    return batch.clamp(0.0, 1.0)


def _iter_image_batches(
    images_or_loader: Union[torch.Tensor, DataLoader],
    batch_size: int,
    max_samples: Optional[int],
):
    seen = 0

    if isinstance(images_or_loader, torch.Tensor):
        total = len(images_or_loader)
        for start in range(0, total, batch_size):
            batch = images_or_loader[start:start + batch_size]
            if max_samples is not None:
                remaining = max_samples - seen
                if remaining <= 0:
                    break
                batch = batch[:remaining]
            seen += len(batch)
            if len(batch) > 0:
                yield batch
        return

    for batch in images_or_loader:
        imgs = batch[0] if isinstance(batch, (tuple, list)) else batch
        if not torch.is_tensor(imgs):
            raise TypeError("DataLoader must yield image tensors or (images, labels).")

        if max_samples is not None:
            remaining = max_samples - seen
            if remaining <= 0:
                break
            imgs = imgs[:remaining]

        seen += len(imgs)
        if len(imgs) > 0:
            yield imgs


def _extract_inception_features(
    images_or_loader: Union[torch.Tensor, DataLoader],
    device: torch.device,
    batch_size: int = 128,
    max_samples: Optional[int] = None,
) -> np.ndarray:
    """
    Extract 2048-dim Inception-v3 features.
    """
    from torchvision import models, transforms

    inception = models.inception_v3(
        weights=models.Inception_V3_Weights.IMAGENET1K_V1,
        transform_input=False,
    )
    # Newer torchvision versions force aux_logits=True when pretrained weights are used.
    # Disable the auxiliary classifier after construction so FID/KID extraction works
    # consistently across torchvision releases.
    if hasattr(inception, "AuxLogits"):
        inception.AuxLogits = None
    if hasattr(inception, "aux_logits"):
        inception.aux_logits = False
    inception.fc = nn.Identity()
    inception = inception.to(device)
    inception.eval()

    resize = transforms.Resize((299, 299), antialias=True)
    features = []

    with torch.no_grad():
        for imgs in _iter_image_batches(images_or_loader, batch_size=batch_size, max_samples=max_samples):
            batch = _normalize_for_inception(imgs)
            batch = resize(batch).to(device)
            feat = inception(batch)
            if isinstance(feat, tuple):
                feat = feat[0]
            features.append(feat.cpu().numpy())

    if not features:
        raise ValueError("No images found to extract inception features.")

    return np.concatenate(features, axis=0)
