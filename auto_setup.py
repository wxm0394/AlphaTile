#!/usr/bin/env python3
"""Fully automated template library builder using K-means clustering.

This script replaces the manual 's' key workflow:
1. Captures a single frame from the configured stream backend (Scrcpy or ADB)
2. Extracts grid tiles (rows x cols from config.json) using VisionEngine
3. Computes HSV histograms from the configured center_crop_ratio of each tile
4. Filters out black/low-brightness invalid tiles
5. Runs K-means (default K=6) on histogram features
6. Creates templates/1..K directories with the most representative tile per cluster
"""

from __future__ import annotations

import argparse
import shutil
import traceback
from pathlib import Path

import cv2
import numpy as np

from config_loader import load_config
from device_controller import DeviceController
from vision_engine import VisionEngine


def extract_tile_features(
    tiles: list[list[np.ndarray]],
    center_ratio: float = 0.6,
) -> tuple[list[np.ndarray], list[tuple[int, int]], list[np.ndarray]]:
    """Extract HSV histogram features from the center region of each tile."""
    features: list[np.ndarray] = []
    positions: list[tuple[int, int]] = []
    tile_images: list[np.ndarray] = []

    for row_idx, row in enumerate(tiles):
        for col_idx, tile in enumerate(row):
            if tile.ndim != 3 or tile.shape[2] != 3:
                continue

            h, w = tile.shape[:2]
            if h < 10 or w < 10:
                continue

            center_crop = VisionEngine._center_crop(tile, center_ratio)
            hsv = cv2.cvtColor(center_crop, cv2.COLOR_BGR2HSV)
            hist_flat = VisionEngine._compute_hist(center_crop).astype(np.float32)

            v_mean = float(np.mean(hsv[:, :, 2]))
            s_mean = float(np.mean(hsv[:, :, 1]))

            if v_mean < 30 or s_mean < 20:
                print(
                    f"  [Filter] Skipping tile ({row_idx},{col_idx}): "
                    f"V_mean={v_mean:.1f}, S_mean={s_mean:.1f}"
                )
                continue

            features.append(hist_flat)
            positions.append((row_idx, col_idx))
            tile_images.append(tile.copy())

    return features, positions, tile_images


def run_kmeans_clustering(
    features: list[np.ndarray],
    k: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run K-means clustering on histogram features."""
    if len(features) < k:
        raise ValueError(f"Not enough valid tiles ({len(features)}) for K={k} clusters")

    data = np.array(features, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)

    _compactness, labels, centers = cv2.kmeans(
        data, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS
    )

    distances = np.zeros(len(data), dtype=np.float32)
    for i in range(len(data)):
        cluster_id = labels[i][0]
        distances[i] = float(np.linalg.norm(data[i] - centers[cluster_id]))

    return labels.flatten(), centers, distances


def find_representative_tiles(
    labels: np.ndarray,
    distances: np.ndarray,
    positions: list[tuple[int, int]],
    tile_images: list[np.ndarray],
    k: int = 6,
) -> dict[int, tuple[np.ndarray, tuple[int, int]]]:
    """Find the most representative tile (closest to centroid) for each cluster."""
    representatives: dict[int, tuple[np.ndarray, tuple[int, int]]] = {}

    for cluster_id in range(k):
        cluster_indices = np.where(labels == cluster_id)[0]
        if len(cluster_indices) == 0:
            print(f"  [Warning] Cluster {cluster_id} is empty!")
            continue

        best_idx = cluster_indices[np.argmin(distances[cluster_indices])]
        representatives[cluster_id] = (tile_images[best_idx], positions[best_idx])
        print(
            f"  [Cluster {cluster_id}] Representative: tile at {positions[best_idx]}, "
            f"distance={distances[best_idx]:.4f}, cluster_size={len(cluster_indices)}"
        )

    return representatives


def save_templates(
    representatives: dict[int, tuple[np.ndarray, tuple[int, int]]],
    template_dir: Path = Path("templates"),
) -> None:
    """Save representative tiles to templates/1, templates/2, ... directories."""
    template_dir.mkdir(parents=True, exist_ok=True)
    for existing in template_dir.iterdir():
        if existing.is_dir() and existing.name.isdigit():
            shutil.rmtree(existing)

    for cluster_id in sorted(representatives.keys()):
        tile_img, (row, col) = representatives[cluster_id]
        class_id = cluster_id + 1

        class_dir = template_dir / str(class_id)
        class_dir.mkdir(parents=True, exist_ok=True)

        out_path = class_dir / f"template_{class_id}_row{row}_col{col}.png"
        cv2.imwrite(str(out_path), tile_img)
        print(f"  [Saved] Class {class_id} -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build template library automatically via K-means clustering"
    )
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--k", type=int, default=6, help="Number of tile classes (default: 6)")
    parser.add_argument(
        "--templates",
        type=Path,
        default=None,
        help="Override templates output directory from config.json",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "scrcpy", "adb"],
        default=None,
        help="Override stream backend",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("AUTO SETUP: Building template library via K-means clustering")
    print("=" * 60)

    config = load_config(args.config)
    center_ratio = config["vision"]["center_crop_ratio"]
    template_dir = args.templates if args.templates is not None else Path(config["templates"]["dir"])

    print(f"[Config] Board: {config['board']['grid_rows']}x{config['board']['grid_cols']}")
    print(f"[Config] ROI: {config['board']['board_top_left']} -> {config['board']['board_bottom_right']}")
    print(f"[Config] center_crop_ratio: {center_ratio}")

    print("\n[System] Connecting to device...")
    controller = DeviceController(config)
    print(f"[System] Device: {controller.serial}")
    print(f"[System] Resolution: {controller.screen_width}x{controller.screen_height}")

    vision = VisionEngine(config)
    print(f"[Vision] Grid: {vision.rows}x{vision.cols}")
    print(f"[Vision] Cell size: ~{vision._cell_width:.0f}x{vision._cell_height:.0f}px")

    print("\n[Capture] Getting frame from device stream...")
    frame = None
    try:
        for captured_frame in controller.iter_video_frames(fps=5.0, backend=args.backend):
            frame = captured_frame
            break
    finally:
        controller.stop_video_stream()

    if frame is None:
        raise RuntimeError("Failed to capture frame from device")

    print(f"[Capture] Frame shape: {frame.shape}")

    print("\n[Vision] Extracting board and splitting grid...")
    board = vision.extract_board(frame)
    tiles = vision.split_grid(board)
    total_tiles = len(tiles) * len(tiles[0])
    print(f"[Vision] Extracted {len(tiles)}x{len(tiles[0])} = {total_tiles} tiles")

    print(f"\n[Features] Computing HSV histograms (center {center_ratio:.0%})...")
    features, positions, tile_images = extract_tile_features(tiles, center_ratio=center_ratio)
    print(f"[Features] Valid tiles after filtering: {len(features)} / {total_tiles}")

    if len(features) < args.k:
        raise RuntimeError(
            f"Too few valid tiles ({len(features)}) for K={args.k}. Check board ROI and game state."
        )

    print(f"\n[Clustering] Running K-means (K={args.k})...")
    labels, _centers, distances = run_kmeans_clustering(features, k=args.k)

    print("\n[Selection] Finding most representative tile per cluster...")
    representatives = find_representative_tiles(labels, distances, positions, tile_images, k=args.k)

    print("\n[Save] Writing template images...")
    save_templates(representatives, template_dir)

    print("\n" + "=" * 60)
    print("AUTO SETUP COMPLETE!")
    print("=" * 60)
    print(f"Templates created in: {template_dir.resolve()}")
    print("You can now run: python main_bot.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[System] Interrupted by user")
    except Exception as e:
        print(f"\n[Error] {e}")
        traceback.print_exc()
        raise SystemExit(1)