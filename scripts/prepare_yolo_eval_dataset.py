#!/usr/bin/env python3
"""Prepare a YOLO train/val/test split and evidence files for evaluation.

This script does not train a model or invent metrics. It checks whether image/label pairs
exist, freezes a deterministic split, copies the paired files into a YOLO dataset layout,
and writes the files needed before running `yolo val`.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Pair:
    stem: str
    image_path: Path
    label_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze a YOLO train/val/test split and write data.yaml."
    )
    parser.add_argument("--images", required=True, type=Path, help="Directory of source images.")
    parser.add_argument("--labels", required=True, type=Path, help="Directory of YOLO .txt labels.")
    parser.add_argument("--output", required=True, type=Path, help="Output YOLO dataset directory.")
    parser.add_argument("--names", default="chestnut", help="Comma-separated class names.")
    parser.add_argument("--train-ratio", default=0.7, type=float)
    parser.add_argument("--val-ratio", default=0.2, type=float)
    parser.add_argument("--test-ratio", default=0.1, type=float)
    parser.add_argument("--seed", default=20260625, type=int)
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="Use symlinks when the dataset is large and stays on the same machine.",
    )
    parser.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="Keep images without labels as empty-label negatives instead of failing.",
    )
    return parser.parse_args()


def collect_files(images_dir: Path, labels_dir: Path, allow_unlabeled: bool) -> tuple[list[Pair], list[Path], list[Path]]:
    images = {
        path.stem: path
        for path in sorted(images_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    }
    labels = {
        path.stem: path
        for path in sorted(labels_dir.rglob("*.txt"))
        if path.is_file()
    }

    missing_labels = [images[stem] for stem in sorted(set(images) - set(labels))]
    orphan_labels = [labels[stem] for stem in sorted(set(labels) - set(images))]

    if missing_labels and not allow_unlabeled:
        sample = "\n".join(str(path) for path in missing_labels[:10])
        raise SystemExit(
            "Images without labels were found. Fix labels or rerun with --allow-unlabeled.\n"
            f"Missing label sample:\n{sample}"
        )

    pairs: list[Pair] = []
    for stem in sorted(images):
        image_path = images[stem]
        label_path = labels.get(stem)
        if label_path is None:
            label_path = Path("__empty_label__") / f"{stem}.txt"
        pairs.append(Pair(stem=stem, image_path=image_path, label_path=label_path))

    return pairs, missing_labels, orphan_labels


def split_pairs(
    pairs: list[Pair],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[Pair]]:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise SystemExit(f"Split ratios must sum to 1.0, got {total:.4f}")
    if len(pairs) < 3:
        raise SystemExit("Need at least 3 image/label pairs to create train/val/test splits.")

    shuffled = pairs[:]
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    train_count = max(1, int(round(n * train_ratio)))
    val_count = max(1, int(round(n * val_ratio)))
    if train_count + val_count >= n:
        val_count = max(1, n - train_count - 1)
    test_count = n - train_count - val_count
    if test_count < 1:
        test_count = 1
        train_count = max(1, n - val_count - test_count)

    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count : train_count + val_count],
        "test": shuffled[train_count + val_count :],
    }


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def write_dataset(splits: dict[str, list[Pair]], output: Path, mode: str, names: list[str]) -> None:
    for split, pairs in splits.items():
        for pair in pairs:
            image_dst = output / "images" / split / pair.image_path.name
            label_dst = output / "labels" / split / f"{pair.stem}.txt"
            link_or_copy(pair.image_path, image_dst, mode)
            if pair.label_path.parts and pair.label_path.parts[0] == "__empty_label__":
                label_dst.parent.mkdir(parents=True, exist_ok=True)
                label_dst.write_text("", encoding="utf-8")
            else:
                link_or_copy(pair.label_path, label_dst, mode)

    names_yaml = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(names))
    data_yaml = (
        f"path: {output.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{names_yaml}\n"
    )
    (output / "data.yaml").write_text(data_yaml, encoding="utf-8")


def write_manifest(
    splits: dict[str, list[Pair]],
    output: Path,
    missing_labels: list[Path],
    orphan_labels: list[Path],
    args: argparse.Namespace,
) -> None:
    manifest_path = output / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "stem", "image", "label"])
        for split, pairs in splits.items():
            for pair in pairs:
                writer.writerow([split, pair.stem, pair.image_path, pair.label_path])

    counts = {split: len(pairs) for split, pairs in splits.items()}
    total = sum(counts.values())
    summary = f"""# YOLO Evaluation Dataset Summary

Generated by `scripts/prepare_yolo_eval_dataset.py`.

## Source

- Images: `{args.images}`
- Labels: `{args.labels}`
- Output: `{args.output}`
- Seed: `{args.seed}`
- Class names: `{args.names}`

## Frozen Split

| Split | Count |
|---|---:|
| train | {counts["train"]} |
| val | {counts["val"]} |
| test | {counts["test"]} |
| total | {total} |

## Data Checks

| Check | Count |
|---|---:|
| Images without labels | {len(missing_labels)} |
| Labels without images | {len(orphan_labels)} |

## Next Commands

```bash
yolo detect val model=/path/to/best.pt data={args.output}/data.yaml split=val imgsz=640
yolo detect val model=/path/to/best.pt data={args.output}/data.yaml split=test imgsz=640
```

If this is a segmentation model, use:

```bash
yolo segment val model=/path/to/best.pt data={args.output}/data.yaml split=val imgsz=640
yolo segment val model=/path/to/best.pt data={args.output}/data.yaml split=test imgsz=640
```

Only update resume metrics after saving the validation/test logs.
"""
    (output / "dataset_summary.md").write_text(summary, encoding="utf-8")


def main() -> None:
    args = parse_args()
    names = [name.strip() for name in args.names.split(",") if name.strip()]
    if not names:
        raise SystemExit("At least one class name is required.")
    if not args.images.is_dir():
        raise SystemExit(f"Images directory does not exist: {args.images}")
    if not args.labels.is_dir():
        raise SystemExit(f"Labels directory does not exist: {args.labels}")

    pairs, missing_labels, orphan_labels = collect_files(args.images, args.labels, args.allow_unlabeled)
    splits = split_pairs(pairs, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
    write_dataset(splits, args.output, args.copy_mode, names)
    write_manifest(splits, args.output, missing_labels, orphan_labels, args)

    print("Prepared YOLO evaluation dataset.")
    print(f"Output: {args.output}")
    print(f"Pairs: {len(pairs)}")
    print(f"Split counts: {', '.join(f'{k}={len(v)}' for k, v in splits.items())}")
    print(f"Manifest: {args.output / 'split_manifest.csv'}")
    print(f"Summary: {args.output / 'dataset_summary.md'}")


if __name__ == "__main__":
    main()
