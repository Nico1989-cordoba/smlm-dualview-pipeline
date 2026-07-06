#!/usr/bin/env python3
"""
Debug script to verify affine transformation correctness.
"""

import numpy as np
from pathlib import Path
import json

# Paths
cal_dir = Path(r"C:\Users\nicol\OneDrive\Doctorado\Resultados\9.6.2026\cal3D\cal3D_1")
npz_file = cal_dir / "affine_calibration.npz"
json_file = cal_dir / "affine_calibration.json"

print("="*60)
print("AFFINE TRANSFORMATION DEBUG")
print("="*60)

# Load calibration
print("\nLoading calibration...")
data = np.load(npz_file)
affine_matrix = data['affine_matrix']
ref_beads = data['ref_beads']
target_beads = data['target_beads']
matched_pairs = data['matched_pairs']

print(f"Affine matrix shape: {affine_matrix.shape}")
print(f"Affine matrix:\n{affine_matrix}\n")

# Load metadata
with open(json_file, 'r') as f:
    metadata = json.load(f)

print(f"Mean reprojection error: {metadata['mean_reprojection_error']:.3f} px")
print(f"Max reprojection error: {metadata['max_reprojection_error']:.3f} px")
print(f"Number of matched pairs: {metadata['n_matched_pairs']}")

# Test transformation on matched beads
print("\n" + "="*60)
print("TESTING TRANSFORMATION ON MATCHED BEADS")
print("="*60)

A = affine_matrix[:, :2]
b = affine_matrix[:, 2]

# Extract a few matched pairs for inspection
test_indices = list(range(min(5, len(matched_pairs))))

print("\nDirect transformation (target -> ref):")
print("ref_idx | target_idx | target_beads[Y,X] | ref_beads[Y,X] | predicted_ref | error")
print("-" * 80)

errors = []
for idx in test_indices:
    ref_idx, target_idx = matched_pairs[idx]

    target_pt = target_beads[target_idx]  # [Y, X]
    ref_pt = ref_beads[ref_idx]           # [Y, X]

    # Apply transformation: ref = A @ target + b
    # But wait - if target_pt is [Y, X], we need to be careful
    target_homo = np.array([target_pt[0], target_pt[1], 1])
    pred_ref = affine_matrix @ target_homo

    error = np.linalg.norm(pred_ref - ref_pt)
    errors.append(error)

    print(f"{ref_idx:6d} | {target_idx:10d} | [{target_pt[0]:7.1f}, {target_pt[1]:7.1f}] | " +
          f"[{ref_pt[0]:7.1f}, {ref_pt[1]:7.1f}] | [{pred_ref[0]:7.1f}, {pred_ref[1]:7.1f}] | {error:6.3f}")

print(f"\nMean error on test beads: {np.mean(errors):.3f} px")

# Test inverse transformation
print("\n" + "="*60)
print("TESTING INVERSE TRANSFORMATION (ref -> target)")
print("="*60)

try:
    A_inv = np.linalg.inv(A)
    print("Matrix A (2x2):\n", A)
    print("\nMatrix A_inv (2x2):\n", A_inv)
except np.linalg.LinAlgError:
    print("ERROR: Cannot invert matrix A")
    A_inv = None

if A_inv is not None:
    print("\nInverse transformation (ref -> target):")
    print("ref_idx | target_idx | ref_beads[Y,X] | target_beads[Y,X] | predicted_target | error")
    print("-" * 90)

    inv_errors = []
    for idx in test_indices:
        ref_idx, target_idx = matched_pairs[idx]

        ref_pt = ref_beads[ref_idx]
        target_pt = target_beads[target_idx]

        # Inverse: target = A_inv @ (ref - b)
        pred_target = A_inv @ (ref_pt - b)

        error = np.linalg.norm(pred_target - target_pt)
        inv_errors.append(error)

        print(f"{ref_idx:6d} | {target_idx:10d} | [{ref_pt[0]:7.1f}, {ref_pt[1]:7.1f}] | " +
              f"[{target_pt[0]:7.1f}, {target_pt[1]:7.1f}] | [{pred_target[0]:7.1f}, {pred_target[1]:7.1f}] | {error:6.3f}")

    print(f"\nMean inverse error: {np.mean(inv_errors):.3f} px")

# Check crop region
print("\n" + "="*60)
print("CROP REGION INFORMATION")
print("="*60)

crop_info = metadata.get('crop_region', {})
if crop_info:
    print(f"Reference crop: y=[{crop_info['ref_y_min']}, {crop_info['ref_y_max']}], " +
          f"x=[{crop_info['ref_x_min']}, {crop_info['ref_x_max']}]")
    print(f"Target crop: y=[{crop_info['target_y_min']}, {crop_info['target_y_max']}], " +
          f"x=[{crop_info['target_x_min']}, {crop_info['target_x_max']}]")

    # Calculate sizes
    ref_h = crop_info['ref_y_max'] - crop_info['ref_y_min']
    ref_w = crop_info['ref_x_max'] - crop_info['ref_x_min']
    target_h = crop_info['target_y_max'] - crop_info['target_y_min']
    target_w = crop_info['target_x_max'] - crop_info['target_x_min']

    print(f"\nReference crop size: {ref_h} x {ref_w}")
    print(f"Target crop size: {target_h} x {target_w}")
else:
    print("No crop region found")

print("\n" + "="*60)
print("INTERPRETATION")
print("="*60)
print("""
If the inverse errors are small, the matrix is correct.
If the inverse errors are large, there may be an issue with:
1. The coordinate convention (X,Y vs Y,X)
2. The direction of the transformation
3. How the matrix is being applied

Check the error for the first bead (index 0).
If error is large, there's likely a systematic issue.
""")
