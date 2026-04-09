import numpy as np
import open3d as o3d
import torch
import pytest
from pathlib import Path
from data_processing import (
    load_point_clouds,
    merge_point_clouds,
    remove_outliers,
    run_segmentation
)
from pointnet_train import PointNetPlusPlus, NUM_CLASSES

def test_normalize_points():
    from pointnet_train import normalize_points
    pts = np.array([[10, 10, 10], [5, 5, 5]], dtype=np.float32)
    norm = normalize_points(pts)
    
    # Mean should be 0 (roughly)
    assert np.allclose(norm.mean(axis=0), 0, atol=1e-5)
    # Max norm should be 1
    max_norm = np.linalg.norm(norm, axis=1).max()
    assert np.allclose(max_norm, 1.0, atol=1e-5)

def test_merge_point_clouds():
    # Create two simple clouds
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0]], dtype=float))
    
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(np.array([[0, 0, 0]], dtype=float))
    
    # Transformation: Translate 1 unit right along X
    T1 = np.eye(4)
    T2 = np.eye(4)
    T2[0, 3] = 1.0
    
    merged = merge_point_clouds([pcd1, pcd2], [T1, T2])
    
    pts = np.asarray(merged.points)
    assert len(pts) == 2
    # Use axis-wise check to see if rows exist
    assert np.any(np.all(np.isclose(pts, [0, 0, 0], atol=1e-5), axis=1))
    assert np.any(np.all(np.isclose(pts, [1, 0, 0], atol=1e-5), axis=1))

def test_remove_outliers():
    # Create cloud with one far-away point
    pts = np.random.rand(100, 3)
    pts[-1] = [100, 100, 100] # outlier
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    
    # nb_neighbors 20, std_ratio 1.0 should catch the extreme outlier
    cleaned = remove_outliers(pcd, nb_neighbors=20, std_ratio=1.0)
    
    assert len(cleaned.points) < len(pcd.points)
    assert len(cleaned.points) == 99

def test_run_segmentation():
    # Small random cloud
    n_pts = 50
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.random.rand(n_pts, 3))
    
    # Small model with random weights
    model = PointNetPlusPlus(num_classes=NUM_CLASSES)
    
    labels = run_segmentation(pcd, model, device="cpu")
    
    assert isinstance(labels, np.ndarray)
    assert labels.shape == (n_pts,)
    assert labels.dtype == np.int64
    assert np.all(labels >= 0) and np.all(labels < NUM_CLASSES)

def test_load_point_clouds_empty(tmp_path):
    # Test with empty directory
    scan_dir = tmp_path / "scans"
    scan_dir.mkdir()
    
    pcds = load_point_clouds(str(scan_dir))
    assert pcds == []

def test_load_point_clouds_invalid_dir():
    # Test with non-existent directory
    pcds = load_point_clouds("non_existent_folder_xyz")
    assert pcds == []
