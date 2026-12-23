"""
Download MedMNIST+ datasets at the requested resolutions.

The original training/evaluation scripts load the data with download=False,
so the .npz files must exist under data_path before a run starts.

Example:
    python scripts/download_data.py --datasets breastmnist --sizes 28 --root /kaggle/working/data
"""
import argparse
from pathlib import Path

import medmnist
from medmnist import INFO

ALL_SIZES = [28, 64, 128, 224]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True,
                        help="Dataset flags, e.g. breastmnist pneumoniamnist")
    parser.add_argument("--sizes", nargs="+", type=int, default=ALL_SIZES,
                        help="Image sizes to download (28, 64, 128, 224)")
    parser.add_argument("--root", required=True, help="Folder to store the .npz files in")
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    for flag in args.datasets:
        if flag not in INFO:
            raise ValueError(f"Unknown dataset '{flag}'. Options: {sorted(INFO)}")
        data_class = getattr(medmnist, INFO[flag]["python_class"])

        for size in args.sizes:
            if size not in ALL_SIZES:
                raise ValueError(f"Unsupported size {size}. Options: {ALL_SIZES}")
            # One .npz file holds all splits, so a single call downloads everything.
            ds = data_class(split="train", download=True, size=size, root=str(root))
            print(f"{flag:16s} size={size:<4d} train={len(ds)}")


if __name__ == "__main__":
    main()
