import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
NUM_CLASSES = 8
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# ImageNet stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def _get_transform(mode: str, image_size: int = 224) -> transforms.Compose:
    if mode == "dit":
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])
    elif mode == "cls":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    elif mode == "val":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    elif mode == "fid":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
    else:
        raise ValueError(f"Unknown transform_mode: {mode}")


def load_split_info(split_file: str = "data/split_info.json") -> Dict[str, List[str]]:
    with open(split_file, "r") as f:
        return json.load(f)


def create_split(
    data_dir: str,
    split_file: str = "data/split_info.json",
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Create a class-stratified train/val/test split."""
    random.seed(seed)
    data_dir = Path(data_dir)

    gt_csv = data_dir / "ISIC_2019_Training_GroundTruth.csv"
    if gt_csv.exists():
        df = pd.read_csv(gt_csv)
        label_cols = CLASS_NAMES
        df["class_name"] = df[label_cols].idxmax(axis=1)
        id_to_class = dict(zip(df["image"], df["class_name"]))
    else:
        id_to_class = {}

    class_to_ids: Dict[str, List[str]] = {c: [] for c in CLASS_NAMES}
    for class_name in CLASS_NAMES:
        class_dir = data_dir / class_name
        if not class_dir.exists():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img_id = img_path.stem
                class_to_ids[class_name].append(img_id)

    if all(len(v) == 0 for v in class_to_ids.values()) and id_to_class:
        for img_id, class_name in id_to_class.items():
            if class_name in class_to_ids:
                class_to_ids[class_name].append(img_id)

    train_ids, val_ids, test_ids = [], [], []
    for class_name, ids in class_to_ids.items():
        random.shuffle(ids)
        n = len(ids)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)
        train_ids.extend(ids[:n_train])
        val_ids.extend(ids[n_train:n_train + n_val])
        test_ids.extend(ids[n_train + n_val:])

    split_info = {"train": train_ids, "val": val_ids, "test": test_ids}
    os.makedirs(os.path.dirname(split_file) if os.path.dirname(split_file) else ".", exist_ok=True)
    with open(split_file, "w") as f:
        json.dump(split_info, f, indent=2)

    print(f"Split saved to {split_file}: "
          f"train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    return split_info


class ISIC2019Dataset(Dataset):
    """ISIC 2019 image dataset."""

    def __init__(
        self,
        data_dir: str,
        split_ids: List[str],
        transform_mode: str = "cls",
        image_size: int = 224,
    ):
        self.data_dir = Path(data_dir)
        self.transform = _get_transform(transform_mode, image_size)

        id_to_info: Dict[str, Tuple[Path, int]] = {}
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                continue
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    id_to_info[img_path.stem] = (img_path, class_idx)

        self.samples: List[Tuple[Path, int]] = []
        for img_id in split_ids:
            if img_id in id_to_info:
                self.samples.append(id_to_info[img_id])

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No samples found in {data_dir} for the given split_ids. "
                "Please check data directory and split_info.json."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), label


class SyntheticDataset(Dataset):
    """Synthetic image dataset with {root}/class_{0..7}/ layout."""

    def __init__(self, root_dir: str, transform_mode: str = "cls", image_size: int = 224):
        self.transform = _get_transform(transform_mode, image_size)
        self.samples: List[Tuple[Path, int]] = []
        root = Path(root_dir)
        for class_idx in range(NUM_CLASSES):
            class_dir = root / f"class_{class_idx}"
            if not class_dir.exists():
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((img_path, class_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), label


class HybridDataset(Dataset):
    """Merge real training data with synthetic samples."""

    def __init__(
        self,
        real_dataset: ISIC2019Dataset,
        synthetic_root: str,
        ratio: Optional[int] = 1,
        target_total_per_class: Optional[int] = None,
        strict_shortage: bool = True,
        transform_mode: str = "cls",
        image_size: int = 224,
    ):
        self.transform = _get_transform(transform_mode, image_size)
        self.sample_labels: List[int] = []

        real_class_count: Dict[int, int] = {i: 0 for i in range(NUM_CLASSES)}
        for _, label in real_dataset.samples:
            real_class_count[label] += 1

        if target_total_per_class is not None and target_total_per_class <= 0:
            raise ValueError("target_total_per_class must be positive when provided.")
        if target_total_per_class is None and ratio is None:
            raise ValueError(
                "Either ratio or target_total_per_class must be provided."
            )

        synthetic_samples: List[Tuple[Path, int]] = []
        synthetic_root_path = Path(synthetic_root)
        for class_idx in range(NUM_CLASSES):
            class_dir = synthetic_root_path / f"class_{class_idx}"
            if target_total_per_class is not None:
                k = max(target_total_per_class - real_class_count[class_idx], 0)
            else:
                k = int(ratio) * real_class_count[class_idx]

            if not class_dir.exists():
                if strict_shortage and k > 0:
                    raise ValueError(
                        f"Class {class_idx} ({CLASS_NAMES[class_idx]}): missing synthetic directory "
                        f"{class_dir}, required {k}."
                    )
                all_imgs = []
            else:
                all_imgs = sorted([
                    p for p in class_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ])

            available = len(all_imgs)
            if strict_shortage and available < k:
                gap = k - available
                target_desc = (
                    f"target_total={target_total_per_class}"
                    if target_total_per_class is not None
                    else f"ratio={int(ratio)}"
                )
                raise ValueError(
                    f"Class {class_idx} ({CLASS_NAMES[class_idx]}): {target_desc}, "
                    f"real={real_class_count[class_idx]}, gap={k}, available={available} in {class_dir} "
                    f"(short by {gap})."
                )

            selected = all_imgs[:k]
            for p in selected:
                synthetic_samples.append((p, class_idx))

            final_count = real_class_count[class_idx] + len(selected)
            print(
                f"HybridDataset[{CLASS_NAMES[class_idx]}]: "
                f"real={real_class_count[class_idx]}, synthetic={len(selected)}, final={final_count}"
            )

        self.samples = real_dataset.samples + synthetic_samples
        self.sample_labels = [int(label) for _, label in self.samples]
        print(f"HybridDataset: {len(real_dataset.samples)} real + "
              f"{len(synthetic_samples)} synthetic = {len(self.samples)} total")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), label


def build_balanced_sampler(dataset: Dataset) -> WeightedRandomSampler:
    """Build an inverse-frequency class sampler."""
    if hasattr(dataset, "sample_labels"):
        labels = [int(label) for label in dataset.sample_labels]
    elif hasattr(dataset, "samples"):
        labels = [int(label) for _, label in dataset.samples]
    else:
        raise ValueError("Dataset must expose sample_labels or samples for balanced sampling.")

    if not labels:
        raise ValueError("Cannot build balanced sampler for an empty dataset.")

    class_count: Dict[int, int] = {i: 0 for i in range(NUM_CLASSES)}
    for label in labels:
        class_count[label] += 1

    weights = [1.0 / class_count[label] for label in labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )


def get_dataloaders(
    data_dir: str,
    split_file: str,
    split: str,
    batch_size: int,
    transform_mode: str,
    image_size: int = 224,
    num_workers: int = 4,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    """Build a dataloader for the given split."""
    split_info = load_split_info(split_file)
    dataset = ISIC2019Dataset(
        data_dir=data_dir,
        split_ids=split_info[split],
        transform_mode=transform_mode,
        image_size=image_size,
    )
    if shuffle is None:
        shuffle = (split == "train")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
