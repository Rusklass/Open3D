#!/usr/bin/env python3
"""
3D Computer Vision Workshop — Student Data Processing Pipeline
==============================================================
Your task is to implement the four functions marked with  ★ TODO ★.
Everything else is provided and should not be modified.

Pipeline stages
---------------
  1. load_point_clouds   ★ TODO ★  – load .ply scan files from disk
  2. merge_point_clouds  ★ TODO ★  – align scans into a common world frame
  3. remove_outliers     ★ TODO ★  – filter noise from the merged cloud
  4. run_segmentation    ★ TODO ★  – run PointNet++ to label every point

Run
---
  python data_processing.py

Prerequisites
-------------
  • Run synthetic_generate.py first  →  creates the scans/ directory
  • Run pointnet_train.py first       →  creates pointnet_weights.pth

Output
------
  scene_result.npz   – merged & labelled point cloud consumed by
                       robot_emulator.py
"""

import copy
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from pointnet_train import (
    LABEL_NAMES,
    LABEL_COLORS,
    NUM_CLASSES,
    PointNetPlusPlus,
    normalize_points,
)

# ──────────────────────────────────────────────────────────────────────────────
# ★ TODO 1 ★ — load_point_clouds
# ──────────────────────────────────────────────────────────────────────────────

def load_point_clouds(scan_dir: str) -> list:
    """
    Load every  scan_*.ply  file from *scan_dir* in sorted order.
    """
    pcds = []
    path = Path(scan_dir)
    
    # Check if the directory exists to avoid errors
    if not path.exists():
        print(f"Error: Directory {scan_dir} not found.")
        return pcds

    # 1. Get all .ply files starting with 'scan_'
    # 2. Sort them numerically/alphabetically
    scan_files = sorted(path.glob("scan_*.ply"))

    for file_path in scan_files:
        # Load the point cloud using Open3D
        pcd = o3d.io.read_point_cloud(str(file_path))
        
        # Verify the cloud isn't empty before adding
        if not pcd.is_empty():
            pcds.append(pcd)
            print(f"Successfully loaded: {file_path.name}")
        else:
            print(f"Warning: {file_path.name} is empty or invalid.")

    return pcds

# ──────────────────────────────────────────────────────────────────────────────
# ★ TODO 2 ★ — merge_point_clouds
# ──────────────────────────────────────────────────────────────────────────────

def merge_point_clouds(pcds: list, camera_poses: list) -> o3d.geometry.PointCloud:
    """
    Transform every scan from its camera-local frame into the shared
    world frame and concatenate all points into one cloud.
    """
    if len(pcds) != len(camera_poses):
        raise ValueError("The number of point clouds must match the number of camera poses.")

    merged = o3d.geometry.PointCloud()

    for pcd, T in zip(pcds, camera_poses):
        # 1. Create a deep copy to avoid modifying the original list in-place
        pcd_temp = copy.deepcopy(pcd)
        
        # 2. Convert T to a numpy array (ensuring it's 4x4)
        transformation_matrix = np.asarray(T)
        
        # 3. Apply the transformation p_world = T @ p_local
        pcd_temp.transform(transformation_matrix)
        
        # 4. Concatenate (the + operator merges the points and colors)
        merged += pcd_temp

    return merged

# ──────────────────────────────────────────────────────────────────────────────
# ★ TODO 3 ★ — remove_outliers
# ──────────────────────────────────────────────────────────────────────────────

def remove_outliers(
    pcd: o3d.geometry.PointCloud,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """
    Remove statistical outliers from a point cloud.
    """
    # 1. Compute the outlier mask
    # cl: the cleaned point cloud (downsampled version)
    # ind: list of indices of the points that are NOT outliers
    cl, ind = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )

    # 2. Select only the points that passed the statistical test
    clean_pcd = pcd.select_by_index(ind)

    # Optional: Log the results for debugging
    num_removed = len(pcd.points) - len(clean_pcd.points)
    print(f"Outlier removal: {num_removed} noise points removed.")

    return clean_pcd

# ──────────────────────────────────────────────────────────────────────────────
# ★ TODO 4 ★ — run_segmentation
# ──────────────────────────────────────────────────────────────────────────────

def run_segmentation(
    pcd: o3d.geometry.PointCloud,
    model: torch.nn.Module,
    device: str = "cpu",
) -> np.ndarray:
    """
    Run the trained PointNet++ model on *pcd* to predict a semantic
    label for every point.
    """
    # 1. Extract (N, 3) NumPy array
    points = np.asarray(pcd.points)
    
    # 2. Normalize (Centers the cloud and scales to unit sphere)
    # This is critical for model performance!
    points_norm = normalize_points(points)
    
    # 3. Prepare Tensor: Shape [1, N, 3] (Batch size 1)
    # PointNet++ usually expects (Batch, Channels, Points) or (Batch, Points, Channels)
    # Based on the prompt instructions, we use [1, N, 3].
    points_tensor = torch.from_numpy(points_norm).float()
    points_tensor = points_tensor.unsqueeze(0).to(device)

    # 4. Model Inference
    model.eval()
    with torch.no_grad():
        # logits shape: [1, N, num_classes]
        logits = model(points_tensor)
        
        # 5. Get labels via argmax
        # We take argmax across the last dimension (classes)
        preds = torch.argmax(logits, dim=-1) # shape: [1, N]
        
    # Move back to CPU and convert to NumPy array of shape (N,)
    labels = preds.squeeze(0).cpu().numpy().astype(np.int64)
    
    print(f"Segmentation complete for {len(labels)} points.")
    return labels

# ──────────────────────────────────────────────────────────────────────────────
# VISUALISATION  (provided — do not modify)
# ──────────────────────────────────────────────────────────────────────────────

def visualise_segmentation(pcd: o3d.geometry.PointCloud,
                            labels: np.ndarray) -> None:
    """Colour each point by its predicted class and open an Open3D viewer."""
    colored = copy.deepcopy(pcd)
    colored.colors = o3d.utility.Vector3dVector(LABEL_COLORS[labels])

    print("\nSegmentation legend:")
    for i, name in enumerate(LABEL_NAMES):
        rgb = (LABEL_COLORS[i] * 255).astype(int)
        print(f"  {i}  {name:10s}  RGB{tuple(rgb)}")

    print("\n[Close the Open3D window to continue …]")
    o3d.visualization.draw_geometries(
        [colored], window_name="Segmentation Result", width=1024, height=768)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE  (provided — do not modify)
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    SCAN_DIR     = "scans"
    WEIGHTS_FILE = "pointnet_weights.pth"
    RESULT_FILE  = "scene_result.npz"
    DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {DEVICE}\n")

    # ── check prerequisites ───────────────────────────────────────────────────
    for required in [Path(SCAN_DIR) / "camera_poses.json",
                     Path(WEIGHTS_FILE)]:
        if not required.exists():
            raise FileNotFoundError(
                f"Required file '{required}' not found.\n"
                "Run synthetic_generate.py and pointnet_train.py first.")

    with open(Path(SCAN_DIR) / "camera_poses.json") as f:
        camera_poses = json.load(f)   # list of 4×4 lists

    # ── Step 1: load ──────────────────────────────────────────────────────────
    print("── Step 1: Loading point clouds …")
    pcds = load_point_clouds(SCAN_DIR)
    print(f"   Loaded {len(pcds)} scans  "
          f"({sum(len(p.points) for p in pcds):,} points total)\n")

    # ── Step 2: merge ─────────────────────────────────────────────────────────
    print("── Step 2: Merging scans into world frame …")
    merged = merge_point_clouds(pcds, camera_poses)
    print(f"   Merged cloud: {len(merged.points):,} points\n")

    # ── Step 3: remove outliers ───────────────────────────────────────────────
    print("── Step 3: Removing outliers …")
    clean = remove_outliers(merged)
    removed = len(merged.points) - len(clean.points)
    print(f"   Removed {removed:,} outliers  →  {len(clean.points):,} points remain\n")

    # ── Step 3b: voxel downsample  (provided) ────────────────────────────────
    # Reduces point count so that segmentation runs quickly on CPU.
    print("── Step 3b: Voxel downsampling …")
    downsampled = clean.voxel_down_sample(voxel_size=0.05)
    print(f"   Downsampled: {len(downsampled.points):,} points\n")

    # ── Step 4: segmentation ──────────────────────────────────────────────────
    print("── Step 4: Loading model & running segmentation …")
    model = PointNetPlusPlus(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS_FILE, map_location=DEVICE))

    labels = run_segmentation(downsampled, model, device=DEVICE)

    unique, counts = np.unique(labels, return_counts=True)
    print("   Class distribution in prediction:")
    for lbl, cnt in zip(unique, counts):
        print(f"     {LABEL_NAMES[lbl]:10s}  {cnt:6,} points")

    # ── save result ───────────────────────────────────────────────────────────
    pts = np.asarray(downsampled.points, dtype=np.float32)
    np.savez(RESULT_FILE, points=pts, labels=labels.astype(np.int32))
    print(f"\nResults saved to '{RESULT_FILE}'")
    print("Next step:  python robot_emulator.py\n")

    # ── optional visualisation ────────────────────────────────────────────────
    ans = input("Open 3-D segmentation viewer? [y/N] ").strip().lower()
    if ans == "y":
        visualise_segmentation(downsampled, labels)


if __name__ == "__main__":
    main()
