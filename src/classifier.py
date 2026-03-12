import os
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import ViTForImageClassification

from src.dataset import NUM_CLASSES
from src.utils import save_checkpoint, load_checkpoint


def build_vit_b16(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Build a ViT-B/16 classifier."""
    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    return model


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict,
    checkpoint_path: str = "outputs/checkpoints/classifier_best.pt",
    device: Optional[torch.device] = None,
    writer=None,
) -> nn.Module:
    """Train a classifier and keep the best checkpoint."""
    from src.metrics import compute_classification_metrics

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    num_epochs          = config.get("num_epochs", 30)
    lr                  = config.get("learning_rate", 2e-5)
    weight_decay        = config.get("weight_decay", 0.01)
    patience            = config.get("early_stopping_patience", 7)
    adam_beta1          = config.get("adam_beta1", 0.9)
    adam_beta2          = config.get("adam_beta2", 0.999)
    lr_schedule         = config.get("lr_schedule", "cosine_warmup")
    warmup_ratio        = config.get("warmup_ratio", 0.1)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr,
        betas=(adam_beta1, adam_beta2), weight_decay=weight_decay
    )

    total_steps = num_epochs * len(train_loader)
    warmup_steps = int(total_steps * warmup_ratio)

    if lr_schedule == "cosine_warmup":
        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(3.14159 * progress)).item()))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    elif lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    else:
        scheduler = None

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    best_val_macro_f1 = 0.0
    patience_counter = 0
    global_step = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Train Epoch {epoch}/{num_epochs}")
        for batch in pbar:
            images, labels = batch
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            out = model(images)
            logits = out.logits if hasattr(out, "logits") else out

            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if scheduler is not None and lr_schedule == "cosine_warmup":
                scheduler.step()

            train_loss += loss.item()
            global_step += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        if scheduler is not None and lr_schedule == "cosine":
            scheduler.step()

        val_metrics = evaluate_classifier(model, val_loader, device)
        val_macro_f1 = val_metrics["macro_f1"]
        avg_loss = train_loss / len(train_loader)

        print(f"Epoch {epoch}/{num_epochs} — loss: {avg_loss:.4f}, "
              f"val_acc: {val_metrics['accuracy']:.4f}, "
              f"val_macro_f1: {val_macro_f1:.4f}, "
              f"val_bal_acc: {val_metrics['balanced_accuracy']:.4f}, "
              f"val_macro_recall: {val_metrics['macro_recall']:.4f}, "
              f"val_auc: {val_metrics['auc']:.4f}")

        if writer is not None:
            from src.utils import log_metrics
            log_metrics({
                "train/loss": avg_loss,
                "val/accuracy": val_metrics["accuracy"],
                "val/macro_f1": val_macro_f1,
                "val/balanced_accuracy": val_metrics["balanced_accuracy"],
                "val/macro_recall": val_metrics["macro_recall"],
                "val/auc": val_metrics["auc"],
            }, epoch, writer)

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            save_checkpoint(model, checkpoint_path)
            patience_counter = 0
            print(f"  Best model saved (val_macro_f1={val_macro_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
                break

    load_checkpoint(model, checkpoint_path, device)
    return model


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Dict:
    """Return classification metrics for a dataloader."""
    from src.metrics import compute_classification_metrics

    if device is None:
        device = next(model.parameters()).device
    model.eval()

    all_labels = []
    all_preds = []
    all_scores = []

    for images, labels in loader:
        images = images.to(device)
        out = model(images)
        logits = out.logits if hasattr(out, "logits") else out
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_scores.append(probs.cpu())

    all_scores = torch.cat(all_scores, dim=0).numpy()
    return compute_classification_metrics(all_labels, all_preds, all_scores)
