#!/usr/bin/env python3
"""
3D Computer Vision Workshop — PointNet++ Model & Training
=========================================================
Instructor script.  Run after synthetic_generate.py to train the
segmentation model on the clean merged scene.

What it does
------------
  1. Builds a training cloud by running the student pipeline on the
     partial scans (load → merge → remove outliers → voxel-downsample)
  2. Trains a simplified PointNet++ for per-point segmentation
  3. Saves the weights to pointnet_weights.pth

This module also exports
------------------------
  PointNetPlusPlus   – model class  (imported by data_processing.py)
  LABEL_NAMES        – list of class name strings
  NUM_CLASSES        – number of output classes
  LABEL_COLORS       – (C, 3) float32 RGB array, one row per class

Usage
-----
  python pointnet_train.py
  python pointnet_train.py --scans my_scans --epochs 60 --out weights.pth
"""

import argparse
import copy
import json
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.optim as optim

# ──────────────────────────────────────────────────────────────────────────────
# SHARED CONSTANTS  (imported by synthetic_generate.py and data_processing.py)
# ──────────────────────────────────────────────────────────────────────────────

LABEL_NAMES = ["floor", "wall", "ceiling", "table", "chair", "fridge", "sofa"]
NUM_CLASSES  = len(LABEL_NAMES)

LABEL_COLORS = np.array([
    [0.75, 0.75, 0.75],  # 0  floor   – light grey
    [0.90, 0.85, 0.70],  # 1  wall    – beige
    [0.70, 0.85, 0.90],  # 2  ceiling – pale blue
    [0.55, 0.35, 0.15],  # 3  table   – brown
    [0.20, 0.65, 0.25],  # 4  chair   – green
    [0.20, 0.35, 0.80],  # 5  fridge  – blue
    [0.75, 0.25, 0.25],  # 6  sofa    – red
], dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITION
# ──────────────────────────────────────────────────────────────────────────────

class PointNetPlusPlus(nn.Module):
    """
    Workshop-friendly PointNet++ for per-point segmentation.

    Architecture overview
    ---------------------
    ::

        XYZ (N×3)
           │
           ▼
        Shared MLP           ← same weights applied to every point
        (3→64→128→256)         this is the "local feature" branch
           │
           ├──────────────────────────────────────┐
           │                                      │
           ▼                                      ▼
        Global max-pool                    local feat  (N×256)
        (N×256 → 256)
           │
           ▼
        Global MLP (256→512→256)
           │
           ▼
        Broadcast to N points (N×256)
           │
           └──────────────────────────────────────┘
                                    │ cat
                                    ▼
                               N × 512
                                    │
                               Seg head (512→256→128→C)
                                    │
                                    ▼
                               logits  N × C

    Relationship to full PointNet++
    --------------------------------
    The full PointNet++ adds *hierarchical Set-Abstraction* (SA) layers:

      1. Farthest-Point Sampling (FPS) selects K representative "centroids".
      2. Ball-query finds all neighbours within radius r of each centroid.
      3. A mini-PointNet encodes each neighbourhood → K local descriptors.

    Multiple SA levels build a coarse-to-fine feature hierarchy.
    *Feature Propagation* (FP) layers then upsample back to N points via
    distance-weighted interpolation.

    These are omitted here for clarity; the architecture above captures
    the fundamental idea of combining per-point local features with a
    global scene context before making predictions.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()

        # ── shared MLP (applied point-wise; BatchNorm over the N·B axis) ─────
        self.local_mlp = nn.Sequential(
            nn.Linear(3,    64), nn.BatchNorm1d( 64), nn.ReLU(),
            nn.Linear(64,  128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(),
        )

        # ── global feature refinement ─────────────────────────────────────────
        self.global_mlp = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
        )

        # ── segmentation head ─────────────────────────────────────────────────
        # Input: local (256) + global (256) concatenated → 512
        self.seg_head = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        xyz : torch.Tensor, shape [B, N, 3]
            Batch of normalised point clouds.

        Returns
        -------
        logits : torch.Tensor, shape [B, N, num_classes]
            Raw (un-softmaxed) class scores per point.
        """
        B, N, _ = xyz.shape

        # ── local features ────────────────────────────────────────────────────
        # Flatten B×N into a single batch dimension for the linear layers,
        # then reshape back.  BatchNorm1d expects (batch, features).
        local_feat = self.local_mlp(xyz.view(B * N, 3))   # (B·N, 256)
        local_feat = local_feat.view(B, N, 256)            # (B,   N, 256)

        # ── global context ────────────────────────────────────────────────────
        # Max-pool over the point dimension: each scene → one descriptor
        global_feat = local_feat.max(dim=1).values         # (B, 256)
        global_feat = self.global_mlp(global_feat)         # (B, 256)
        # Broadcast back to every point
        global_feat = global_feat.unsqueeze(1).expand(-1, N, -1)  # (B, N, 256)

        # ── per-point segmentation ────────────────────────────────────────────
        combined = torch.cat([local_feat, global_feat], dim=-1)   # (B, N, 512)
        return self.seg_head(combined)                             # (B, N, C)


# ──────────────────────────────────────────────────────────────────────────────
# NORMALISATION  (used here and in data_processing.py)
# ──────────────────────────────────────────────────────────────────────────────

def normalize_points(pts: np.ndarray) -> np.ndarray:
    """
    Centre a point cloud at its centroid and scale to the unit sphere.

    All coordinates end up in [-1, 1], which keeps inputs in a stable
    range for the network regardless of absolute room size.
    """
    pts = pts - pts.mean(axis=0)
    pts = pts / (np.linalg.norm(pts, axis=1).max() + 1e-8)
    return pts.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# DATA AUGMENTATION
# ──────────────────────────────────────────────────────────────────────────────

def _augment(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply small Gaussian jitter to simulate depth-sensor noise.

    Why no rotation?
    ----------------
    For a general dataset, random Z-rotation improves robustness by making
    the model learn rotation-invariant features.  Here, however, we are
    deliberately overfitting to one fixed synthetic scene: the fridge is
    always in the same corner, the sofa always against the same wall, etc.
    Rotating the scene each epoch would move furniture to a different XY
    position every time, preventing the model from learning the position →
    class association it needs.  Jitter is kept because it mirrors the
    actual sensor noise present in the student scan files.
    """
    pts = pts + rng.standard_normal(pts.shape).astype(np.float32) * 0.01
    return pts


# ──────────────────────────────────────────────────────────────────────────────
# STUDENT-PIPELINE CLOUD BUILDER
# ──────────────────────────────────────────────────────────────────────────────

def _make_training_cloud(scan_dir: str) -> tuple:
    """
    Build the training cloud by running the same pipeline students implement:
    load partial scans → merge into world frame → remove outliers →
    voxel-downsample.

    Training on this cloud (rather than merged_clean.ply) ensures that
    normalize_points() sees the same centroid and scale at train time as it
    will at inference time, eliminating boundary mis-classification caused by
    the two clouds having different extents.

    Returns
    -------
    pts    : (N, 3) float32 world-frame XYZ
    labels : (N,)  int64  per-point GT class (majority vote per voxel)
    """
    scan_path = Path(scan_dir)
    with open(scan_path / "camera_poses.json") as f:
        poses = json.load(f)

    merged_pcd    = o3d.geometry.PointCloud()
    merged_labels = []

    for i, pose in enumerate(poses):
        ply = scan_path / f"scan_{i}.ply"
        lbl = scan_path / f"scan_{i}_labels.npy"
        if not ply.exists():
            continue
        pcd = o3d.io.read_point_cloud(str(ply))
        merged_pcd += copy.deepcopy(pcd).transform(np.array(pose))
        merged_labels.append(np.load(str(lbl)))

    merged_labels = np.concatenate(merged_labels)

    # Remove outliers — inlier_idx lets us propagate labels
    _, inlier_idx  = merged_pcd.remove_statistical_outlier(
        nb_neighbors=20, std_ratio=2.0)
    clean_pcd      = merged_pcd.select_by_index(inlier_idx)
    clean_labels   = merged_labels[np.asarray(inlier_idx)]

    # Voxel downsample — trace which original points land in each voxel
    down_pcd, _, voxel_indices = clean_pcd.voxel_down_sample_and_trace(
        0.05,
        clean_pcd.get_min_bound(),
        clean_pcd.get_max_bound(),
    )

    # Majority-vote label per voxel
    down_labels = np.array([
        np.bincount(clean_labels[np.asarray(idx)].astype(np.int64)).argmax()
        for idx in voxel_indices
    ], dtype=np.int64)

    return np.asarray(down_pcd.points, dtype=np.float32), down_labels


# ──────────────────────────────────────────────────────────────────────────────
# TRAINING
# ──────────────────────────────────────────────────────────────────────────────

def train(scan_dir:  str = "scans",
          out_file:  str = "pointnet_weights.pth",
          epochs:    int = 150,
          device:    Optional[str] = None) -> None:
    """
    Train the PointNet++ model on a cloud built with the student pipeline.

    The training cloud is produced by running the same four steps students
    implement (load → merge → remove outliers → voxel-downsample), so
    normalize_points() sees the same centroid and scale at train time as it
    will at inference time.  The full cloud is used every epoch with jitter
    augmentation.  Because training and inference operate on the same
    synthetic geometry, the goal is deliberate overfitting: we expect >95%
    training accuracy by epoch 150.

    Parameters
    ----------
    scan_dir : directory produced by synthetic_generate.py
    out_file : path to save the trained weights (.pth)
    epochs   : number of training epochs
    device   : 'cpu', 'cuda', or None (auto-detect)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # ── build training cloud (mirrors the student pipeline) ───────────────────
    scan_path = Path(scan_dir)
    if not (scan_path / "camera_poses.json").exists():
        raise FileNotFoundError(
            f"'{scan_path / 'camera_poses.json'}' not found.  "
            "Run synthetic_generate.py first.")

    print("Building training cloud from partial scans …")
    all_pts, all_lbl = _make_training_cloud(scan_dir)
    print(f"  {len(all_pts):,} points, {NUM_CLASSES} classes\n")

    unique, counts = np.unique(all_lbl, return_counts=True)
    print("Class distribution in training data:")
    for lbl, cnt in zip(unique, counts):
        print(f"  {LABEL_NAMES[lbl]:10s}  {cnt:6,} pts  ({100*cnt/len(all_lbl):.1f}%)")

    # ── class-balanced loss weights ───────────────────────────────────────────
    # Rare classes (chairs, fridge) would be dominated by floor/wall without
    # weighting.  Inverse-frequency weighting gives each class equal influence.
    freq    = counts / counts.sum()
    weights = torch.tensor(1.0 / (freq + 1e-6), dtype=torch.float32).to(device)
    weights = weights / weights.sum() * NUM_CLASSES   # normalise so mean ≈ 1

    # ── model, optimiser, scheduler ───────────────────────────────────────────
    model     = PointNetPlusPlus(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    rng = np.random.default_rng(0)

    print(f"\nTraining for {epochs} epochs on full cloud ({len(all_pts):,} pts/epoch) …\n")

    model.train()
    for epoch in range(1, epochs + 1):
        # ── full cloud + augmentation ──────────────────────────────────────────
        # No subsampling: every point is seen every epoch.
        # Augmentation still varies the input so the model cannot memorise
        # point indices — it must learn geometry.
        pts = normalize_points(_augment(all_pts, rng))
        lbl = all_lbl

        x = torch.from_numpy(pts).unsqueeze(0).to(device)      # [1, N, 3]
        y = torch.from_numpy(lbl).long().to(device)             # [N]

        logits = model(x).squeeze(0)   # [N, C]
        loss   = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0:
            preds   = logits.argmax(dim=-1)
            acc     = (preds == y).float().mean().item()
            lr_now  = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:3d}/{epochs}  "
                  f"loss={loss.item():.4f}  acc={acc:.3f}  lr={lr_now:.5f}")

    # ── save ──────────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), out_file)
    print(f"\nWeights saved to '{out_file}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PointNet++ on synthetic scene")
    parser.add_argument("--scans",  default="scans",                help="scan directory")
    parser.add_argument("--out",    default="pointnet_weights.pth", help="output weights file")
    parser.add_argument("--epochs", default=150, type=int, help="training epochs")
    parser.add_argument("--device", default=None,          help="cpu / cuda")
    args = parser.parse_args()

    train(scan_dir=args.scans,
          out_file=args.out,
          epochs=args.epochs,
          device=args.device)
