"""
Create and save a stratified train/val/test split.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import create_split, load_split_info
from src.utils import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare train/val/test split for ISIC 2019")
    parser.add_argument("--data_dir",    type=str, default="data/raw/ISIC_2019")
    parser.add_argument("--split_file",  type=str, default="data/split_info.json")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio",   type=float, default=0.2)
    parser.add_argument("--seed",        type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    split_info = create_split(
        data_dir=args.data_dir,
        split_file=args.split_file,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print("\nSplit summary:")
    for split, ids in split_info.items():
        print(f"  {split}: {len(ids)} images")


if __name__ == "__main__":
    main()
