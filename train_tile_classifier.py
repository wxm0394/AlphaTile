#!/usr/bin/env python3
"""Train a lightweight CNN tile classifier and export it to ONNX + metadata JSON.

Supports normal tiles (1..6), colored special tiles (11..16 line, 21..26 bomb),
rainbow wildcard (30), and immovable obstacles (90..93).

Usage:
    # 1. Create standard numeric class folders under dataset/
    python3 train_tile_classifier.py --init-dataset-skeleton --data-dir dataset

    # 2. Sort tile PNGs (e.g. from tool_extract_tiles.py) into dataset/<class_id>/

    # 3. Train and export ONNX + companion .meta.json
    python3 train_tile_classifier.py \\
        --data-dir dataset \\
        --out-model models/tile_classifier.onnx \\
        --epochs 25 --input-size 48
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tile_classifier import DEFAULT_CLASS_DESCRIPTIONS, center_crop

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def init_dataset_skeleton(data_dir: Path) -> list[Path]:
    """Create standard numeric class folders and a README inside ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for class_id in sorted(DEFAULT_CLASS_DESCRIPTIONS.keys()):
        cdir = data_dir / str(class_id)
        cdir.mkdir(parents=True, exist_ok=True)
        created.append(cdir)

    readme_lines = [
        "# AlphaTile Tile Classification Dataset",
        "",
        "Place cropped tile `.png` images into the corresponding numeric class folder:",
        "",
    ]
    for cid, desc in sorted(DEFAULT_CLASS_DESCRIPTIONS.items()):
        readme_lines.append(f"- `{cid}/`: {desc}")
    readme_lines.extend(
        [
            "",
            "Empty folders are automatically ignored during training.",
            "Train and export to ONNX with:",
            "```bash",
            f"python3 train_tile_classifier.py --data-dir {data_dir} --out-model models/tile_classifier.onnx",
            "```",
        ]
    )
    (data_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    return created


def scan_dataset(data_dir: Path) -> tuple[list[int], list[tuple[Path, int]]]:
    """Scan numeric class folders and return ``(sorted_class_ids, [(img_path, label_idx), ...])``."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs: list[tuple[int, Path]] = []
    for entry in data_dir.iterdir():
        if entry.is_dir() and entry.name.isdigit():
            pngs = sorted(entry.glob("*.png"))
            if pngs:
                class_dirs.append((int(entry.name), entry))

    class_dirs.sort(key=lambda item: item[0])
    if len(class_dirs) < 2:
        raise ValueError(
            f"Need at least 2 non-empty numeric class folders in {data_dir}, found {len(class_dirs)}"
        )

    class_ids = [cid for cid, _ in class_dirs]
    samples: list[tuple[Path, int]] = []
    for label_idx, (_cid, cdir) in enumerate(class_dirs):
        for img_path in sorted(cdir.glob("*.png")):
            samples.append((img_path, label_idx))
    return class_ids, samples


def split_stratified(
    samples: list[tuple[Path, int]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split samples per class so every class is represented in training."""
    rng = random.Random(seed)
    by_label: dict[int, list[tuple[Path, int]]] = {}
    for sample in samples:
        by_label.setdefault(sample[1], []).append(sample)

    train_items: list[tuple[Path, int]] = []
    val_items: list[tuple[Path, int]] = []
    for items in by_label.values():
        items = list(items)
        rng.shuffle(items)
        if len(items) == 1:
            train_items.extend(items)
            continue
        val_count = max(1, int(round(len(items) * val_ratio)))
        if val_count >= len(items):
            val_count = len(items) - 1
        val_items.extend(items[:val_count])
        train_items.extend(items[val_count:])

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def preprocess_tile(
    bgr: np.ndarray,
    *,
    input_size: int,
    crop_ratio: float,
    augment: bool = False,
) -> np.ndarray:
    """Crop, optionally augment (brightness/contrast/shift — no hue shift), and normalize."""
    cropped = center_crop(bgr, crop_ratio)
    img = cv2.resize(cropped, (input_size, input_size), interpolation=cv2.INTER_AREA)

    if augment:
        # Mild brightness/contrast jitter (preserves hue so animal colors never swap)
        alpha = random.uniform(0.88, 1.12)
        beta = random.uniform(-14.0, 14.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        # Small translation jitter (+/- 2px) for slight ROI misalignment
        dx = random.randint(-2, 2)
        dy = random.randint(-2, 2)
        if dx != 0 or dy != 0:
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(
                img,
                mat,
                (input_size, input_size),
                borderMode=cv2.BORDER_REPLICATE,
            )

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    return (chw - mean) / std


def train_and_export(args: argparse.Namespace) -> None:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for training/exporting ONNX models. "
            "Install with: pip install torch onnx onnxruntime"
        ) from exc

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    class_ids, samples = scan_dataset(args.data_dir)
    train_items, val_items = split_stratified(samples, val_ratio=args.val_ratio, seed=args.seed)
    print(
        f"[Dataset] Found {len(samples)} images across {len(class_ids)} classes: {class_ids}"
    )
    print(f"[Dataset] Split: train={len(train_items)}, val={len(val_items)}")

    class TileDataset(Dataset):
        def __init__(self, items: list[tuple[Path, int]], augment: bool) -> None:
            self.items = items
            self.augment = augment

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[Any, int]:
            path, label = self.items[idx]
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read image: {path}")
            tensor = preprocess_tile(
                img,
                input_size=args.input_size,
                crop_ratio=args.crop_ratio,
                augment=self.augment,
            )
            return torch.from_numpy(tensor), label

    class TileCNN(nn.Module):
        """Compact 4-block CNN (~200KB ONNX) optimized for fast CPU batch inference."""

        def __init__(self, num_classes: int) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.Conv2d(96, 128, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=0.2),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: Any) -> Any:
            return self.classifier(self.features(x))

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Train] Using device: {device}")

    train_loader = DataLoader(
        TileDataset(train_items, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = (
        DataLoader(
            TileDataset(val_items, augment=False),
            batch_size=args.batch_size,
            shuffle=False,
        )
        if val_items
        else None
    )

    model = TileCNN(num_classes=len(class_ids)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_acc = -1.0
    best_state: dict[str, Any] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
        scheduler.step()
        avg_loss = total_loss / max(1, len(train_items))

        val_acc = 1.0
        if val_loader is not None:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    preds = model(xb).argmax(dim=1)
                    correct += int((preds == yb).sum().item())
                    total += len(yb)
            val_acc = correct / max(1, total)

        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"[Epoch {epoch:02d}/{args.epochs}] "
                f"train_loss={avg_loss:.4f} val_acc={val_acc:.2%} (best={best_acc:.2%})"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu").eval()

    out_model: Path = args.out_model
    out_model.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, args.input_size, args.input_size)

    torch.onnx.export(
        model,
        dummy_input,
        str(out_model),
        input_names=["tiles"],
        output_names=["logits"],
        dynamic_axes={"tiles": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=17,
    )
    print(f"[Export] Saved ONNX model to {out_model}")

    meta_path = out_model.with_suffix(".meta.json")
    meta = {
        "class_ids": class_ids,
        "class_descriptions": {
            str(cid): DEFAULT_CLASS_DESCRIPTIONS.get(cid, f"class_{cid}") for cid in class_ids
        },
        "input_size": args.input_size,
        "center_crop_ratio": args.crop_ratio,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "best_val_acc": round(best_acc, 4),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Export] Saved metadata to {meta_path}")

    # Verify exported ONNX numerical parity if onnxruntime is installed
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_model), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = model(dummy_input).numpy()
        ort_out = sess.run(None, {"tiles": dummy_input.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[Verify] PyTorch vs ONNXRuntime max_diff={max_diff:.6f}")
    except ImportError:
        print("[Verify] onnxruntime not installed; skipping export parity check.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and export AlphaTile lightweight ONNX tile classifier"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset"),
        help="Root directory containing numeric class folders (default: dataset)",
    )
    parser.add_argument(
        "--out-model",
        type=Path,
        default=Path("models/tile_classifier.onnx"),
        help="Output ONNX model path (default: models/tile_classifier.onnx)",
    )
    parser.add_argument(
        "--init-dataset-skeleton",
        action="store_true",
        help="Create standard numeric class directories (normal, specials, obstacles) and exit",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs (default: 25)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--input-size", type=int, default=48, help="Square input size (default: 48)")
    parser.add_argument(
        "--crop-ratio",
        type=float,
        default=0.85,
        help="Center crop ratio for tile images (default: 0.85)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio per class (default: 0.2)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.init_dataset_skeleton:
        created = init_dataset_skeleton(args.data_dir)
        print(f"[Init] Created {len(created)} class directories in {args.data_dir.resolve()}")
        return
    train_and_export(args)


if __name__ == "__main__":
    main()
