import os
import shutil
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from src.dataset import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES
from src.utils import save_checkpoint


def train_weak_classifier(
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 20,
    batch_size: int = 128,
    lr: float = 0.001,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    step_size: int = 10,
    gamma: float = 0.1,
    checkpoint_path: str = "outputs/checkpoints/filter/resnet18_best.pt",
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Train a weak ResNet-18 classifier.
    """
    del batch_size

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    best_val_acc = 0.0
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Filter Train {epoch}/{num_epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()

        val_acc = _evaluate_accuracy(model, val_loader, device)
        avg_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch}/{num_epochs} - loss: {avg_loss:.4f}, val_acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, checkpoint_path)
            print(f"  Best model saved (val_acc={val_acc:.4f})")

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    print(f"Weak classifier training done. Best val_acc: {best_val_acc:.4f}")
    return model


def _evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def calibrate_temperature(
    model: nn.Module,
    val_loader: DataLoader,
    lr: float = 0.01,
    max_iter: int = 1000,
    device: Optional[torch.device] = None,
) -> float:
    """
    Fit a temperature scalar on the validation set.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    all_logits = []
    all_labels = []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    temperature = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.LBFGS([temperature], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        scaled_logits = all_logits / temperature.clamp(min=1e-6)
        loss = F.cross_entropy(scaled_logits, all_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    t_star = temperature.item()
    print(f"Calibrated temperature T* = {t_star:.4f}")
    return t_star


def _build_filter_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@torch.no_grad()
def topk_filter_per_class(
    model: nn.Module,
    temperature: float,
    synthetic_dir: str,
    output_dir: str,
    k_per_class: Dict[int, int],
    inference_batch_size: int = 128,
    overwrite_output: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[int, float]:
    """
    Keep the top-K synthetic images for each class.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    acceptance_rates: Dict[int, float] = {}
    transform = _build_filter_transform(image_size=224)

    for class_idx in range(NUM_CLASSES):
        class_synthetic_dir = Path(synthetic_dir) / f"class_{class_idx}"
        if not class_synthetic_dir.exists():
            print(f"Class {class_idx} ({CLASS_NAMES[class_idx]}): no candidate directory, skip.")
            continue

        candidate_paths = sorted(
            p for p in class_synthetic_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not candidate_paths:
            print(f"Class {class_idx} ({CLASS_NAMES[class_idx]}): no candidates, skip.")
            continue

        k_requested = int(k_per_class.get(class_idx, 0))
        if k_requested <= 0:
            print(f"Class {class_idx} ({CLASS_NAMES[class_idx]}): k=0, skip.")
            continue

        if len(candidate_paths) < k_requested:
            print(
                f"WARNING: class {class_idx} ({CLASS_NAMES[class_idx]}) has only "
                f"{len(candidate_paths)} candidates < requested {k_requested}."
            )
        k_effective = min(k_requested, len(candidate_paths))

        class_dataset = _ClassPathDataset(candidate_paths, transform)
        loader = DataLoader(
            class_dataset,
            batch_size=inference_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        scores = []
        img_paths = []
        for batch_imgs, batch_paths in loader:
            batch_imgs = batch_imgs.to(device)
            logits = model(batch_imgs)
            scaled_logits = logits / temperature
            probs = F.softmax(scaled_logits, dim=1)
            class_scores = probs[:, class_idx]
            scores.extend(class_scores.cpu().tolist())
            img_paths.extend(batch_paths)

        sorted_pairs = sorted(zip(scores, img_paths), key=lambda x: x[0], reverse=True)
        selected = sorted_pairs[:k_effective]
        acceptance_rate = len(selected) / len(scores)
        acceptance_rates[class_idx] = acceptance_rate

        class_out_dir = output_path / f"class_{class_idx}"
        if overwrite_output and class_out_dir.exists():
            shutil.rmtree(class_out_dir)
        class_out_dir.mkdir(parents=True, exist_ok=True)

        for rank, (_, src_path) in enumerate(selected):
            dst_path = class_out_dir / f"{rank:06d}.png"
            shutil.copy2(src_path, dst_path)

        print(
            f"Class {class_idx} ({CLASS_NAMES[class_idx]}): "
            f"selected {len(selected)}/{len(scores)} (acceptance rate: {acceptance_rate:.2%})"
        )

    return acceptance_rates


class _ClassPathDataset(Dataset):
    """Temporary dataset for one class directory."""

    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_path = self.paths[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), str(img_path)
