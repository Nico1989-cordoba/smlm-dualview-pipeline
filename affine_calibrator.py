#!/usr/bin/env python3
"""
Real bead data affine calibration from dual-view TIFF.
Detects beads in both channels, matches them, and computes affine transformation.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from pathlib import Path
from scipy.ndimage import label, find_objects
from scipy.optimize import curve_fit
from scipy.spatial.distance import cdist
import tifffile
import json
from datetime import datetime
from dataclasses import dataclass
import tkinter as tk
from tkinter import filedialog
import sys


@dataclass
class CalibrationResult:
    """Result of affine calibration."""
    affine_matrix: np.ndarray  # 2x3 matrix
    ref_beads: np.ndarray      # N x 2 coordinates
    target_beads: np.ndarray   # N x 2 coordinates
    matched_pairs: list        # list of (ref_idx, target_idx) tuples
    residuals: np.ndarray      # reprojection errors
    crop_info: dict            # crop boundaries for safe region


def select_file(title: str = "Select File", filetypes: list = None) -> str:
    """Open a file dialog and return the selected file path."""
    if filetypes is None:
        filetypes = [("TIFF files", "*.tif *.tiff *.ome.tif"), ("All files", "*.*")]

    root = tk.Tk()
    root.withdraw()  # Hide the root window
    root.attributes('-topmost', True)  # Bring dialog to front

    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=filetypes,
        initialdir=str(Path.home() / "OneDrive" / "Doctorado" / "Resultados")
    )

    root.destroy()

    if not file_path:
        print("No file selected. Exiting.")
        sys.exit(1)

    return file_path


def load_and_sum_tiff(tiff_path: str) -> np.ndarray:
    """Load TIFF stack and return sum of all frames."""
    print(f"Loading TIFF: {tiff_path}")
    stack = tifffile.imread(tiff_path)

    if stack.ndim == 2:
        # Single frame
        summed = stack.astype(np.float64)
    else:
        # Multiple frames
        summed = np.sum(stack, axis=0).astype(np.float64)

    print(f"  Stack shape: {stack.shape}")
    print(f"  Summed image shape: {summed.shape}")

    return summed


def split_channels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split image in the middle into reference (left) and target (right) channels."""
    h, w = image.shape
    mid = w // 2

    ref = image[:, :mid]
    target = image[:, mid:]

    print(f"  Reference channel: {ref.shape}")
    print(f"  Target channel: {target.shape}")

    return ref, target


def gaussian_2d_elliptic(xy, x0, y0, sigma_x, sigma_y, theta, amplitude, background):
    """2D Elliptic Gaussian for fitting (handles astigmatism).

    Args:
        xy: (x, y) coordinates
        x0, y0: center
        sigma_x, sigma_y: standard deviations along principal axes
        theta: rotation angle in radians
        amplitude: peak height
        background: constant offset
    """
    x, y = xy

    # Rotate coordinates to principal axes
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x_rot = (x - x0) * cos_t + (y - y0) * sin_t
    y_rot = -(x - x0) * sin_t + (y - y0) * cos_t

    # Elliptic Gaussian
    exponent = (x_rot**2 / (2 * sigma_x**2)) + (y_rot**2 / (2 * sigma_y**2))
    return amplitude * np.exp(-exponent) + background


def detect_and_fit_beads(image: np.ndarray, threshold: float = None) -> np.ndarray:
    """
    Detect beads using threshold, then fit elliptic Gaussians for precise centers.
    Handles astigmatic PSFs (elongated beads).

    Returns:
        N x 6 array of bead records: (y, x, sigma_x, sigma_y, amplitude, bg).
        Columns 0-1 (y, x) are used throughout this module for matching and
        display; columns 2-5 are carried along only so downstream exporters
        (e.g. Picasso-HDF5 export for smlm-affine-calibrator) have access to
        the fitted PSF shape and photon proxy without re-fitting.
    """
    if threshold is None:
        threshold = np.percentile(image, 95)

    # Binary image
    binary = image > threshold

    # Label connected components
    labeled, n_objects = label(binary)

    if n_objects == 0:
        return np.array([])

    beads = []

    # Find each bead
    for obj_slice in find_objects(labeled):
        if obj_slice is None:
            continue

        # Extract bead region
        bead_region = image[obj_slice]

        # Skip very small regions
        if bead_region.size < 9:
            continue

        # Rough center from connected component
        y_slice, x_slice = obj_slice
        y0_rough = (y_slice.start + y_slice.stop) // 2
        x0_rough = (x_slice.start + x_slice.stop) // 2

        try:
            # Create mesh for fitting
            y_local = np.arange(bead_region.shape[0])
            x_local = np.arange(bead_region.shape[1])
            xx, yy = np.meshgrid(x_local, y_local)

            # Flatten for fitting
            xy_data = np.array([xx.ravel(), yy.ravel()])
            z_data = bead_region.ravel()

            # Initial guess for elliptic Gaussian
            sigma0 = 1.5
            amp0 = bead_region.max()
            bg0 = bead_region.min()

            # Fit elliptic Gaussian
            popt, _ = curve_fit(
                gaussian_2d_elliptic,
                xy_data,
                z_data,
                p0=[x_local.size/2, y_local.size/2, sigma0, sigma0, 0, amp0, bg0],
                maxfev=2000,
                bounds=([0, 0, 0.3, 0.3, -np.pi, amp0*0.1, -np.inf],
                        [x_local.size, y_local.size, 20, 20, np.pi, amp0*10, bg0*2])
            )

            x_fit, y_fit, sigma_x, sigma_y, theta, amplitude, bg = popt

            # Convert back to global coordinates
            x_global = x_fit + x_slice.start
            y_global = y_fit + y_slice.start

            # Only keep reasonable fits
            if (0.3 < sigma_x < 20 and 0.3 < sigma_y < 20 and amplitude > bg):
                beads.append([y_global, x_global, sigma_x, sigma_y, amplitude, bg])

        except Exception as e:
            # If fit fails, use rough center with placeholder shape/intensity values
            beads.append([y0_rough, x0_rough, 1.5, 1.5,
                         float(bead_region.max()), float(bead_region.min())])

    beads = np.array(beads).reshape(-1, 6)
    return beads


def match_beads_nnd(ref_beads: np.ndarray, target_beads: np.ndarray,
                     max_distance: float = 50.0) -> tuple[list, np.ndarray]:
    """
    Match beads between channels using nearest neighbor distance.

    Returns:
        (matched_pairs, distances) where matched_pairs is list of (ref_idx, target_idx)
    """
    if len(ref_beads) == 0 or len(target_beads) == 0:
        print("  ERROR: No beads to match")
        return [], np.array([])

    # Compute pairwise distances using only the (y, x) position columns —
    # bead records may carry extra columns (sigma_x, sigma_y, amplitude, bg).
    distances = cdist(ref_beads[:, :2], target_beads[:, :2], metric='euclidean')

    matched_pairs = []
    used_target = set()

    # For each ref bead, find nearest target bead
    for ref_idx in range(len(ref_beads)):
        dists = distances[ref_idx, :]

        # Find nearest unclaimed target bead
        sorted_indices = np.argsort(dists)

        for target_idx in sorted_indices:
            if target_idx not in used_target and dists[target_idx] < max_distance:
                matched_pairs.append((ref_idx, target_idx))
                used_target.add(target_idx)
                break

    matched_distances = np.array([distances[r, t] for r, t in matched_pairs])

    print(f"  Matched {len(matched_pairs)} bead pairs")
    if len(matched_distances) > 0:
        print(f"  Mean distance: {matched_distances.mean():.2f} px")
        print(f"  Max distance: {matched_distances.max():.2f} px")

    return matched_pairs, matched_distances


def estimate_affine(ref_beads: np.ndarray, target_beads: np.ndarray,
                    matched_pairs: list) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Estimate affine transformation from matched bead pairs.
    Also calculate the safe crop region based on matched beads.

    Solves: ref = A @ [target.T; 1]  (2x3 matrix)

    Returns:
        (affine_matrix, residuals, crop_info)
    """
    if len(matched_pairs) < 3:
        print("  ERROR: Need at least 3 matched pairs")
        return None, None, None

    # Extract matched coordinates (position columns only: y, x)
    ref_pts = np.array([ref_beads[r, :2] for r, t in matched_pairs])
    target_pts = np.array([target_beads[t, :2] for r, t in matched_pairs])

    # Add homogeneous coordinate to target points
    target_h = np.hstack([target_pts, np.ones((len(target_pts), 1))])

    # Solve least squares: ref_pts = affine_matrix @ target_h.T
    affine, residuals, rank, s = np.linalg.lstsq(target_h, ref_pts, rcond=None)
    affine = affine.T  # Reshape to 2x3

    # Compute reprojection errors
    ref_reprojected = (affine @ target_h.T).T
    errors = np.linalg.norm(ref_pts - ref_reprojected, axis=1)

    print(f"\n  Affine Matrix (2x3):")
    print(f"    {affine}")
    print(f"  Mean reprojection error: {errors.mean():.3f} px")
    print(f"  Max reprojection error: {errors.max():.3f} px")

    # Calculate crop region: transform target beads, then find bbox that contains all beads
    print(f"\n  Calculating crop region from matched beads...")

    # Transform target beads to reference frame using the affine matrix
    target_homo = np.hstack([target_pts, np.ones((len(target_pts), 1))])
    target_transformed = (affine @ target_homo.T).T  # Transform to reference frame

    # Find bounding boxes
    # ref_pts is in [Y, X] format (row, col)
    # target_transformed is in [Y, X] format after transformation

    ref_y = ref_pts[:, 0]
    ref_x = ref_pts[:, 1]
    target_y_transformed = target_transformed[:, 0]
    target_x_transformed = target_transformed[:, 1]

    # Find the intersection of bounding boxes
    y_min = max(int(np.floor(ref_y.min())), int(np.floor(target_y_transformed.min())))
    y_max = min(int(np.ceil(ref_y.max())), int(np.ceil(target_y_transformed.max())))
    x_min = max(int(np.floor(ref_x.min())), int(np.floor(target_x_transformed.min())))
    x_max = min(int(np.ceil(ref_x.max())), int(np.ceil(target_x_transformed.max())))

    # Add margin
    margin = 20
    y_min = max(0, y_min - margin)
    x_min = max(0, x_min - margin)
    y_max = y_max + margin
    x_max = x_max + margin

    # The crop region is the same for both (since we're working in the aligned reference frame)
    crop_info = {
        'y_min': int(y_min),
        'y_max': int(y_max),
        'x_min': int(x_min),
        'x_max': int(x_max),
    }

    print(f"  Crop region: y=[{crop_info['y_min']}, {crop_info['y_max']}], " +
          f"x=[{crop_info['x_min']}, {crop_info['x_max']}]")
    print(f"  Crop size: {crop_info['y_max'] - crop_info['y_min']} x {crop_info['x_max'] - crop_info['x_min']}")

    # Validation check: verify first bead coordinates match after cropping
    if len(matched_pairs) > 0:
        ref_idx, target_idx = matched_pairs[0]
        ref_bead = ref_pts[0]
        target_bead_transformed = target_transformed[0]

        ref_bead_cropped = ref_bead - np.array([crop_info['y_min'], crop_info['x_min']])
        target_bead_cropped = target_bead_transformed - np.array([crop_info['y_min'], crop_info['x_min']])

        diff = np.linalg.norm(ref_bead_cropped - target_bead_cropped)
        print(f"\n  ✓ Validation check (bead #0 after crop):")
        print(f"    Reference: [{ref_bead_cropped[0]:.1f}, {ref_bead_cropped[1]:.1f}]")
        print(f"    Target (transformed): [{target_bead_cropped[0]:.1f}, {target_bead_cropped[1]:.1f}]")
        print(f"    Difference: {diff:.3f} px (should be ~0)")

    return affine, errors, crop_info


def visualize_matching(ref_beads: np.ndarray, target_beads: np.ndarray,
                      matched_pairs: list, ref_image: np.ndarray,
                      target_image: np.ndarray):
    """Visualize bead detection and matching."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Reference channel
    ax = axes[0, 0]
    ax.imshow(ref_image, cmap='gray')
    ax.plot(ref_beads[:, 1], ref_beads[:, 0], 'r+', markersize=10, label='Detected beads')
    ax.set_title(f'Reference Channel - {len(ref_beads)} beads')
    ax.legend()

    # Target channel
    ax = axes[0, 1]
    ax.imshow(target_image, cmap='gray')
    ax.plot(target_beads[:, 1], target_beads[:, 0], 'b+', markersize=10, label='Detected beads')
    ax.set_title(f'Target Channel - {len(target_beads)} beads')
    ax.legend()

    # Matching visualization (reference channel)
    ax = axes[1, 0]
    ax.imshow(ref_image, cmap='gray')
    for ref_idx, target_idx in matched_pairs:
        ref_pt = ref_beads[ref_idx]
        ax.plot(ref_pt[1], ref_pt[0], 'go', markersize=8)
    ax.set_title(f'Matched Beads in Reference - {len(matched_pairs)} pairs')

    # Matching visualization (target channel)
    ax = axes[1, 1]
    ax.imshow(target_image, cmap='gray')
    for ref_idx, target_idx in matched_pairs:
        target_pt = target_beads[target_idx]
        ax.plot(target_pt[1], target_pt[0], 'go', markersize=8)
    ax.set_title(f'Matched Beads in Target - {len(matched_pairs)} pairs')

    plt.tight_layout()
    return fig


def save_calibration(result: CalibrationResult, output_dir: Path):
    """Save calibration results to JSON and NPZ."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as JSON (human readable)
    json_file = output_dir / "affine_calibration.json"
    json_data = {
        "timestamp": datetime.now().isoformat(),
        "affine_matrix": result.affine_matrix.tolist(),
        "n_matched_pairs": len(result.matched_pairs),
        "mean_reprojection_error": float(result.residuals.mean()),
        "max_reprojection_error": float(result.residuals.max()),
        "crop_region": result.crop_info,
    }

    with open(json_file, 'w') as f:
        json.dump(json_data, f, indent=2)

    # Save as NPZ (binary)
    npz_file = output_dir / "affine_calibration.npz"
    np.savez(
        npz_file,
        affine_matrix=result.affine_matrix,
        ref_beads=result.ref_beads,
        target_beads=result.target_beads,
        matched_pairs=np.array(result.matched_pairs),
        residuals=result.residuals,
    )

    # Save crop info separately for easy loading
    crop_json_file = output_dir / "crop_region.json"
    with open(crop_json_file, 'w') as f:
        json.dump(result.crop_info, f, indent=2)

    print(f"\n✓ Calibration saved to:")
    print(f"  {json_file}")
    print(f"  {npz_file}")
    print(f"  {crop_json_file}")

    return json_file, npz_file, crop_json_file


def interactive_threshold_selector(ref: np.ndarray, target: np.ndarray):
    """
    Interactive interface with:
    - Real-time threshold sliders
    - Saturated image display
    - Click to delete individual beads
    - Undo button
    """

    fig = plt.figure(figsize=(16, 8))
    plt.subplots_adjust(bottom=0.28)
    gs = fig.add_gridspec(1, 2, hspace=0.3, wspace=0.25)

    ax_ref_img = fig.add_subplot(gs[0, 0])
    ax_target_img = fig.add_subplot(gs[0, 1])

    # Initial threshold values
    ref_threshold_init = np.percentile(ref, 90)
    target_threshold_init = np.percentile(target, 90)

    # Saturate images for better visualization
    def saturate_image(img, percentile_low=2, percentile_high=98):
        """Normalize image to percentile range for better contrast."""
        vmin = np.percentile(img, percentile_low)
        vmax = np.percentile(img, percentile_high)
        return np.clip((img - vmin) / (vmax - vmin), 0, 1)

    ref_saturated = saturate_image(ref)
    target_saturated = saturate_image(target)

    # Store state
    state = {
        'ref_threshold': ref_threshold_init,
        'target_threshold': target_threshold_init,
        'ref_beads': None,
        'target_beads': None,
        'ref_beads_history': [],
        'target_beads_history': [],
        'selected_bead_ref': None,
        'selected_bead_target': None,
    }

    def detect_and_update():
        """Detect beads with current thresholds."""
        ref_beads = detect_and_fit_beads(ref, threshold=state['ref_threshold'])
        target_beads = detect_and_fit_beads(target, threshold=state['target_threshold'])

        state['ref_beads'] = ref_beads
        state['target_beads'] = target_beads
        state['ref_beads_history'] = []
        state['target_beads_history'] = []
        redraw()

    def redraw():
        """Redraw all plots."""
        # Clear axes
        ax_ref_img.clear()
        ax_target_img.clear()

        ref_beads = state['ref_beads']
        target_beads = state['target_beads']

        # Reference channel (saturated)
        ax_ref_img.imshow(ref_saturated, cmap='gray')
        if len(ref_beads) > 0:
            ax_ref_img.plot(ref_beads[:, 1], ref_beads[:, 0], 'r+', markersize=12, markeredgewidth=2)
        ax_ref_img.set_title(f'Reference Channel - {len(ref_beads)} beads\nThreshold: {state["ref_threshold"]:.1f} | Click to delete beads',
                            fontsize=11, fontweight='bold')
        ax_ref_img.set_xlabel('X (pixels)')
        ax_ref_img.set_ylabel('Y (pixels)')

        # Target channel (saturated)
        ax_target_img.imshow(target_saturated, cmap='gray')
        if len(target_beads) > 0:
            ax_target_img.plot(target_beads[:, 1], target_beads[:, 0], 'b+', markersize=12, markeredgewidth=2)
        ax_target_img.set_title(f'Target Channel - {len(target_beads)} beads\nThreshold: {state["target_threshold"]:.1f} | Click to delete beads',
                               fontsize=11, fontweight='bold')
        ax_target_img.set_xlabel('X (pixels)')
        ax_target_img.set_ylabel('Y (pixels)')

        fig.canvas.draw_idle()

    def on_click_ref(event):
        """Handle clicks on reference image."""
        if event.inaxes != ax_ref_img or state['ref_beads'] is None or len(state['ref_beads']) == 0:
            return

        x_click, y_click = event.xdata, event.ydata

        # Find closest bead to click
        distances = np.sqrt((state['ref_beads'][:, 1] - x_click)**2 +
                           (state['ref_beads'][:, 0] - y_click)**2)
        closest_idx = np.argmin(distances)

        # Only delete if close enough (within 15 pixels)
        if distances[closest_idx] < 15:
            # Save to history for undo
            state['ref_beads_history'].append(state['ref_beads'].copy())
            # Remove bead
            state['ref_beads'] = np.delete(state['ref_beads'], closest_idx, axis=0)
            print(f"  Deleted reference bead. Remaining: {len(state['ref_beads'])}")
            redraw()

    def on_click_target(event):
        """Handle clicks on target image."""
        if event.inaxes != ax_target_img or state['target_beads'] is None or len(state['target_beads']) == 0:
            return

        x_click, y_click = event.xdata, event.ydata

        # Find closest bead to click
        distances = np.sqrt((state['target_beads'][:, 1] - x_click)**2 +
                           (state['target_beads'][:, 0] - y_click)**2)
        closest_idx = np.argmin(distances)

        # Only delete if close enough (within 15 pixels)
        if distances[closest_idx] < 15:
            # Save to history for undo
            state['target_beads_history'].append(state['target_beads'].copy())
            # Remove bead
            state['target_beads'] = np.delete(state['target_beads'], closest_idx, axis=0)
            print(f"  Deleted target bead. Remaining: {len(state['target_beads'])}")
            redraw()

    def on_slider_change(val):
        """Update when sliders change."""
        state['ref_threshold'] = slider_ref_thresh.val
        state['target_threshold'] = slider_target_thresh.val
        detect_and_update()

    def on_undo_ref(event):
        """Undo last deletion in reference."""
        if len(state['ref_beads_history']) > 0:
            state['ref_beads'] = state['ref_beads_history'].pop()
            print(f"  Undo reference. Beads restored: {len(state['ref_beads'])}")
            redraw()
        else:
            print("  No undo history for reference")

    def on_undo_target(event):
        """Undo last deletion in target."""
        if len(state['target_beads_history']) > 0:
            state['target_beads'] = state['target_beads_history'].pop()
            print(f"  Undo target. Beads restored: {len(state['target_beads'])}")
            redraw()
        else:
            print("  No undo history for target")

    # Create sliders
    ax_slider_ref = plt.axes([0.15, 0.20, 0.3, 0.03])
    slider_ref_thresh = Slider(
        ax_slider_ref, 'Ref Threshold',
        ref.min(), ref.max(),
        valinit=ref_threshold_init,
        color='red',
        alpha=0.7
    )
    slider_ref_thresh.on_changed(on_slider_change)

    ax_slider_target = plt.axes([0.55, 0.20, 0.3, 0.03])
    slider_target_thresh = Slider(
        ax_slider_target, 'Target Threshold',
        target.min(), target.max(),
        valinit=target_threshold_init,
        color='blue',
        alpha=0.7
    )
    slider_target_thresh.on_changed(on_slider_change)

    # Create buttons
    ax_undo_ref = plt.axes([0.2, 0.12, 0.12, 0.05])
    btn_undo_ref = Button(ax_undo_ref, 'Undo Ref', color='#ffcccc', hovercolor='#ff9999')
    btn_undo_ref.on_clicked(on_undo_ref)

    ax_undo_target = plt.axes([0.68, 0.12, 0.12, 0.05])
    btn_undo_target = Button(ax_undo_target, 'Undo Target', color='#ccccff', hovercolor='#9999ff')
    btn_undo_target.on_clicked(on_undo_target)

    # Connect mouse events
    fig.canvas.mpl_connect('button_press_event', on_click_ref)
    fig.canvas.mpl_connect('button_press_event', on_click_target)

    # Add instructions
    instructions = (
        'INSTRUCTIONS: Adjust sliders to optimize detection | Click red/blue cross to delete | Use Undo buttons to revert | Close when satisfied'
    )
    fig.text(0.5, 0.02, instructions, ha='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Initial update
    detect_and_update()

    # Show and wait for user to close
    plt.show()

    return (state['ref_threshold'], state['target_threshold'],
            state['ref_beads'], state['target_beads'])


def main():
    # Windows consoles default to a codepage (e.g. cp1252) that cannot encode
    # the checkmarks used in status messages below; force UTF-8 so this never
    # crashes the run regardless of the user's terminal configuration.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("="*60)
    print("AFFINE CALIBRATION FROM REAL BEAD DATA")
    print("="*60)

    # Select TIFF file
    print("\nSelecting TIFF file...")
    tiff_path = select_file(
        title="Select TIFF file for calibration",
        filetypes=[("TIFF files", "*.tif *.tiff *.ome.tif"), ("All files", "*.*")]
    )

    tiff_path = Path(tiff_path)
    output_dir = tiff_path.parent

    print(f"Selected file: {tiff_path.name}")
    print(f"Output directory: {output_dir}")

    # Load and sum frames
    print("\n[1/4] Loading and summing frames...")
    image = load_and_sum_tiff(str(tiff_path))

    # Split channels
    print("\n[2/4] Splitting channels...")
    ref, target = split_channels(image)

    # Interactive threshold adjustment
    print("\n[3/4] Interactive threshold adjustment...")
    print("  Adjust sliders to detect all beads (including astigmatic ones)")
    print("  Close the window when satisfied with the detection")

    ref_threshold, target_threshold, ref_beads, target_beads = interactive_threshold_selector(ref, target)

    print(f"\n  Final parameters:")
    print(f"    Reference threshold: {ref_threshold:.1f}")
    print(f"    Target threshold: {target_threshold:.1f}")
    print(f"    Reference beads: {len(ref_beads)}")
    print(f"    Target beads: {len(target_beads)}")

    if len(ref_beads) == 0 or len(target_beads) == 0:
        print("ERROR: No beads detected. Adjust thresholds and try again.")
        return

    # Match beads
    print("\n[4/4] Matching beads between channels...")
    matched_pairs, distances = match_beads_nnd(ref_beads, target_beads, max_distance=50.0)

    # Estimate affine
    print("\nEstimating affine transformation...")
    affine, residuals, crop_info = estimate_affine(ref_beads, target_beads, matched_pairs)

    if affine is None:
        print("ERROR: Could not estimate affine")
        return

    # Create result object
    result = CalibrationResult(
        affine_matrix=affine,
        ref_beads=ref_beads,
        target_beads=target_beads,
        matched_pairs=matched_pairs,
        residuals=residuals,
        crop_info=crop_info,
    )

    # Visualize matching
    print("\n" + "="*60)
    print("VISUALIZATION - BEAD MATCHING")
    print("="*60)
    fig = visualize_matching(ref_beads, target_beads, matched_pairs, ref, target)
    plt.show()

    # Save calibration
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    save_calibration(result, output_dir)

    print("\n" + "="*60)
    print("DONE!")
    print("="*60)


if __name__ == "__main__":
    main()
