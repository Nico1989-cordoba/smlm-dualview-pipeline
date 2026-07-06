#!/usr/bin/env python3
"""
Hybrid affine calibration: microscopist-grade bead detection + software-grade fit.

Combines two halves that were built independently:

  * Detection (this project, "microscopist" side): interactive GUI over a
    summed bead TIFF, elliptic-Gaussian fitting that tolerates astigmatism
    (cylindrical-lens PSFs), live threshold sliders, click-to-delete of
    false-positive beads. See ``affine_calibrator.py``.

  * Estimation (smlm-affine-calibrator, "software engineer" side): KD-tree
    mutual-NN matching, RANSAC outlier rejection, weighted least-squares
    refit, leave-one-out TRE validation, AIC/BIC model diagnostics. See
    ``C:\\Users\\nicol\\OneDrive\\Doctorado\\Codigo\\smlm-affine-calibrator``.

Flow:
  1. Reuse affine_calibrator's GUI to detect + curate beads in both channels.
  2. Export the curated bead centers as Picasso-format HDF5 (one file per
     channel) -- the input contract smlm-affine-calibrator expects.
  3. Run smlm_affine.calibrate() to get a robust, validated transform.
  4. Convert its (x, y) 3x3 transform into this project's (row, col) 2x3
     convention, and derive a crop_region from the *inlier* pairs only.
  5. Write affine_calibration.npz / crop_region.json / affine_calibration.json
     in the exact format apply_affine_calibration.py already reads -- so the
     big-data streaming applier needs zero changes.

Requires the smlm-affine-calibrator package importable (installed editable):
    python -m pip install -e "<path-to-repo>\\smlm-affine-calibrator"
"""

from __future__ import annotations

import sys
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import h5py
import yaml
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
import affine_calibrator as ac  # noqa: E402  (reuse detection GUI + I/O helpers)


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
# Camera pixel size for this optical setup. Reused from the pre-existing
# calibration/calibration_matrix.json in the 9.6.2026 session (same rig).
DEFAULT_PIXEL_SIZE_NM = 122.0

# smlm-affine-calibrator's RANSAC default (min_inliers=15) targets dense SMLM
# point clouds. Widefield bead fields typically have far fewer beads
# (tens, not thousands), so we default lower and let the user raise it.
DEFAULT_MIN_INLIERS = 8


# ---------------------------------------------------------------------------
# Step 2: export curated bead detections to Picasso-format HDF5
# ---------------------------------------------------------------------------
def write_picasso_hdf5(beads: np.ndarray, path: Path, *, pixel_size_nm: float,
                       width_px: int, height_px: int) -> Path:
    """Write bead centers as a Picasso-Localize-compatible HDF5 + YAML sidecar.

    Args:
        beads: N x 6 array (y, x, sigma_x, sigma_y, amplitude, bg) as produced
            by ``affine_calibrator.detect_and_fit_beads``.
        path: output .hdf5 path.
        pixel_size_nm: camera pixel size, written to the sidecar.
        width_px, height_px: full channel dimensions, written to the sidecar.

    Returns:
        The written path.
    """
    n = beads.shape[0]
    y, x = beads[:, 0], beads[:, 1]
    sigma_x, sigma_y = beads[:, 2], beads[:, 3]
    amplitude, bg = beads[:, 4], beads[:, 5]

    # lpx/lpy feed both the inverse-variance weights in the LS refit AND
    # smlm-affine-calibrator's "auto" RANSAC threshold (~3 * median(lpx+lpy)).
    # These are widefield bead fits summed over many frames, not individual
    # blinking-event localizations, so the textbook lpx = sigma/sqrt(photons)
    # formula (which assumes shot-noise-limited single-frame localizations)
    # would produce sub-0.1px values here given our large summed photon
    # counts -- an unrealistically tight RANSAC threshold that rejects nearly
    # every pair. Using the fitted PSF sigma directly keeps lpx/lpy on the
    # same few-pixel scale as the actual detection uncertainty.
    photons = np.clip(amplitude, 1.0, None)
    lpx = sigma_x
    lpy = sigma_y

    dtype = np.dtype([
        ("frame", "u4"), ("x", "f4"), ("y", "f4"), ("photons", "f4"),
        ("sx", "f4"), ("sy", "f4"), ("bg", "f4"),
        ("lpx", "f4"), ("lpy", "f4"),
        ("ellipticity", "f4"), ("net_gradient", "f4"),
    ])
    locs = np.zeros(n, dtype=dtype)
    locs["frame"] = 0
    locs["x"] = x  # Picasso convention: x = column
    locs["y"] = y  # Picasso convention: y = row
    locs["photons"] = photons
    locs["sx"] = sigma_x
    locs["sy"] = sigma_y
    locs["bg"] = bg
    locs["lpx"] = lpx
    locs["lpy"] = lpy
    locs["ellipticity"] = np.abs(sigma_x - sigma_y) / np.maximum(sigma_x, sigma_y)
    locs["net_gradient"] = amplitude

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("locs", data=locs)

    sidecar = {
        "Width": int(width_px),
        "Height": int(height_px),
        "Pixelsize": float(pixel_size_nm),
        "Frames": 1,
    }
    with path.with_suffix(".yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(sidecar, fh, sort_keys=False)

    return path


# ---------------------------------------------------------------------------
# Step 3: run smlm-affine-calibrator's robust estimator
# ---------------------------------------------------------------------------
def run_smlm_affine_calibration(verde_hdf5: Path, rojo_hdf5: Path, output_dir: Path,
                                min_inliers: int, ransac_threshold_px: float | None = None,
                                coarse: str = "none"):
    """Invoke smlm_affine.calibrate() on the two exported channel HDF5 files.

    Args:
        coarse: ``"none"`` or ``"fft_phase_correlation"``. FFT coarse
            alignment estimates a rough translation before fine KD-tree
            matching. With a few dozen well-separated beads and a SMALL true
            offset between channels, skipping it (default) is fine and
            simpler. But if the channel crop changes (e.g. a wider margin
            kept on one side), the true local-coordinate offset between
            channels can grow enough that nearest-neighbor matching without
            coarse alignment starts pairing the wrong beads -- this was
            observed empirically (RMSE went from <1px to >5px) when the
            crop boundaries were widened. Re-enable coarse alignment in
            that case.

    Returns the library's CalibrationResult (transform in (x, y) convention,
    A = verde/left, B = rojo/right, so ``result.transform`` maps verde -> rojo).
    """
    try:
        from smlm_affine.application.use_cases.calibrate_affine import calibrate
        from smlm_affine.config import AffineConfig
    except ImportError as exc:
        raise RuntimeError(
            "smlm_affine is not importable. Install it once with:\n"
            '  python -m pip install -e "C:\\Users\\nicol\\OneDrive\\Doctorado\\Codigo\\smlm-affine-calibrator"'
        ) from exc

    cfg = AffineConfig()
    cfg.model = "affine"
    # Each detection is already one bead centroid (no blinking events to
    # cluster), so DBSCAN aggregation must be disabled.
    cfg.aggregation.enabled = False
    cfg.matching.coarse = coarse
    cfg.ransac.min_inliers = min_inliers
    if ransac_threshold_px is not None:
        cfg.ransac.threshold_px = ransac_threshold_px
    cfg.output.format = "both"

    print(f"\n  Running smlm-affine-calibrator (RANSAC + KD-tree matching)...")
    print(f"    model={cfg.model}  min_inliers={cfg.ransac.min_inliers}  "
          f"aggregation={cfg.aggregation.enabled}  coarse={cfg.matching.coarse}")

    result = calibrate(
        input_hdf5=verde_hdf5,
        output_dir=output_dir,
        config=cfg,
        secondary_hdf5=rojo_hdf5,
    )
    return result


# ---------------------------------------------------------------------------
# Step 4: convert (x, y) transform -> this project's (row, col) convention
# ---------------------------------------------------------------------------
_SWAP_XY = np.array([[0.0, 1.0], [1.0, 0.0]])  # self-inverse permutation


def smlm_transform_to_our_matrix(transform) -> np.ndarray:
    """Convert an smlm_affine AffineTransform2D (verde -> rojo, x,y columns)
    into our 2x3 matrix acting on (Y, X) that corrects rojo -> verde.

    smlm_affine stores points as columns (x, y) and ``transform`` maps
    verde -> rojo. We need the inverse (rojo -> verde) in (row, col) order,
    which is what apply_affine_calibration.py expects.

    Derivation: if out_xy = A @ in_xy + b (x,y order), and P = [[0,1],[1,0]]
    swaps (x,y) <-> (y,x), then out_yx = (P@A@P) @ in_yx + P@b. Applying this
    with A, b taken from ``transform.inverse()`` gives rojo(row,col) ->
    verde(row,col).
    """
    inv = transform.inverse().matrix  # 3x3 homogeneous, (x, y) columns, rojo->verde
    A_xy = inv[:2, :2]
    b_xy = inv[:2, 2]

    A_yx = _SWAP_XY @ A_xy @ _SWAP_XY
    b_yx = _SWAP_XY @ b_xy

    our_matrix = np.zeros((2, 3), dtype=np.float64)
    our_matrix[:, :2] = A_yx
    our_matrix[:, 2] = b_yx
    return our_matrix


def compute_crop_region_from_inliers(inlier_pairs, transform, margin: int = 20,
                                     ref_shape: tuple[int, int] | None = None) -> dict:
    """Bounding box (in our y/x convention) containing all inlier beads in
    both channels once rojo has been mapped into verde's frame.

    Mirrors affine_calibrator.estimate_affine's crop logic, but uses the
    RANSAC-filtered inlier pairs (higher quality) instead of raw NND matches.

    Args:
        ref_shape: (height, width) of the verde/reference channel the crop
            will be applied to. When given, y_max/x_max are clamped to it --
            without this, a bead near the far edge plus the margin can push
            the crop past the actual frame size. Verde is trimmed by plain
            slicing (silently truncated by numpy), but rojo is resampled via
            map_coordinates (which does NOT truncate, cval-fills instead),
            so an unclamped crop_info produces MISMATCHED output shapes
            between the two channels.
    """
    if not inlier_pairs:
        raise ValueError("No inlier pairs to compute a crop region from")

    verde_xy = np.array([[p.a.x, p.a.y] for p in inlier_pairs])
    rojo_xy = np.array([[p.b.x, p.b.y] for p in inlier_pairs])
    rojo_in_verde_xy = transform.inverse().apply(rojo_xy)

    x_min = max(verde_xy[:, 0].min(), rojo_in_verde_xy[:, 0].min())
    x_max = min(verde_xy[:, 0].max(), rojo_in_verde_xy[:, 0].max())
    y_min = max(verde_xy[:, 1].min(), rojo_in_verde_xy[:, 1].min())
    y_max = min(verde_xy[:, 1].max(), rojo_in_verde_xy[:, 1].max())

    y_min_out = max(0, int(np.floor(y_min)) - margin)
    y_max_out = int(np.ceil(y_max)) + margin
    x_min_out = max(0, int(np.floor(x_min)) - margin)
    x_max_out = int(np.ceil(x_max)) + margin

    if ref_shape is not None:
        height, width = ref_shape
        y_max_out = min(y_max_out, height)
        x_max_out = min(x_max_out, width)

    return {
        "y_min": y_min_out,
        "y_max": y_max_out,
        "x_min": x_min_out,
        "x_max": x_max_out,
    }


# ---------------------------------------------------------------------------
# Step 5: save in the format apply_affine_calibration.py already reads
# ---------------------------------------------------------------------------
def save_compat_calibration(our_matrix: np.ndarray, crop_info: dict, output_dir: Path,
                            calib_result) -> tuple[Path, Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    npz_file = output_dir / "affine_calibration.npz"
    np.savez(npz_file, affine_matrix=our_matrix)

    crop_json_file = output_dir / "crop_region.json"
    with open(crop_json_file, "w") as f:
        json.dump(crop_info, f, indent=2)

    json_file = output_dir / "affine_calibration.json"
    json_data = {
        "timestamp": datetime.now().isoformat(),
        "source": "hybrid_calibrator.py (affine_calibrator detection + smlm-affine-calibrator estimation)",
        "affine_matrix_row_col_convention": our_matrix.tolist(),
        "n_pairs_matched": calib_result.n_pairs,
        "n_inliers": calib_result.n_inliers,
        "rmse_px": calib_result.rmse_px,
        "tre_loo_median_px": calib_result.tre_loo_median_px,
        "tre_loo_p90_px": calib_result.tre_loo_p90_px,
        "aic": calib_result.aic,
        "bic": calib_result.bic,
        "crop_region": crop_info,
    }
    with open(json_file, "w") as f:
        json.dump(json_data, f, indent=2)

    print(f"\n  Calibration saved (apply_affine_calibration.py compatible):")
    print(f"    {npz_file}")
    print(f"    {crop_json_file}")
    print(f"    {json_file}")
    return npz_file, crop_json_file, json_file


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("HYBRID AFFINE CALIBRATION")
    print("  Detection: interactive GUI (this project)")
    print("  Estimation: smlm-affine-calibrator (RANSAC + KD-tree + TRE)")
    print("=" * 60)

    print("\nSelecting TIFF file for calibration...")
    tiff_path = Path(ac.select_file(
        title="Select TIFF file for calibration",
        filetypes=[("TIFF files", "*.tif *.tiff *.ome.tif"), ("All files", "*.*")],
    ))
    output_dir = tiff_path.parent
    print(f"  {tiff_path.name}")

    print("\n[1/5] Loading and summing frames...")
    image = ac.load_and_sum_tiff(str(tiff_path))

    print("\n[2/5] Splitting channels...")
    ref, target = ac.split_channels(image)

    print("\n[3/5] Interactive detection (adjust thresholds, delete false beads)...")
    ref_threshold, target_threshold, ref_beads, target_beads = ac.interactive_threshold_selector(ref, target)
    print(f"  Reference (verde) beads: {len(ref_beads)}")
    print(f"  Target (rojo) beads: {len(target_beads)}")

    if len(ref_beads) < 3 or len(target_beads) < 3:
        print("ERROR: need at least 3 beads per channel. Adjust thresholds and re-run.")
        return

    # Quick NND preview so the user sees a sanity-check pairing before the
    # heavier RANSAC-based estimation runs.
    print("\n  Quick preview of nearest-neighbor pairing (sanity check only)...")
    preview_pairs, preview_dist = ac.match_beads_nnd(ref_beads, target_beads, max_distance=50.0)
    fig = ac.visualize_matching(ref_beads, target_beads, preview_pairs, ref, target)
    plt.show()

    print("\n[4/5] Exporting curated beads to Picasso HDF5...")
    hdf5_dir = output_dir / "hybrid_calibration"
    verde_hdf5 = write_picasso_hdf5(
        ref_beads, hdf5_dir / "channel_verde.hdf5",
        pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
        width_px=ref.shape[1], height_px=ref.shape[0],
    )
    rojo_hdf5 = write_picasso_hdf5(
        target_beads, hdf5_dir / "channel_rojo.hdf5",
        pixel_size_nm=DEFAULT_PIXEL_SIZE_NM,
        width_px=target.shape[1], height_px=target.shape[0],
    )
    print(f"  {verde_hdf5}")
    print(f"  {rojo_hdf5}")

    print("\n[5/5] Running robust estimation (smlm-affine-calibrator)...")
    try:
        result = run_smlm_affine_calibration(
            verde_hdf5, rojo_hdf5, hdf5_dir, min_inliers=DEFAULT_MIN_INLIERS
        )
    except Exception as e:
        print(f"\nERROR during smlm-affine-calibrator estimation: {e}")
        print("Try lowering DEFAULT_MIN_INLIERS at the top of this script, or")
        print("re-run detection with more permissive thresholds to get more beads.")
        return

    print("\n" + "=" * 60)
    print("CALIBRATION QUALITY")
    print("=" * 60)
    print(f"  Model: {result.model_name}")
    print(f"  Pairs (inliers / total): {result.n_inliers} / {result.n_pairs}")
    print(f"  RMSE: {result.rmse_px:.4f} px")
    print(f"  TRE leave-one-out median: {result.tre_loo_median_px:.4f} px")
    print(f"  AIC: {result.aic:.2f}  BIC: {result.bic:.2f}")

    # Convert to our convention and compute the crop region from inliers only.
    our_matrix = smlm_transform_to_our_matrix(result.transform)
    crop_info = compute_crop_region_from_inliers(result.inlier_pairs, result.transform,
                                                 ref_shape=ref.shape)

    print(f"\n  Affine matrix (row,col convention, rojo -> verde):")
    print(f"    {our_matrix}")
    print(f"  Crop region: y=[{crop_info['y_min']}, {crop_info['y_max']}], "
          f"x=[{crop_info['x_min']}, {crop_info['x_max']}]")

    save_compat_calibration(our_matrix, crop_info, output_dir, result)

    print("\n" + "=" * 60)
    print("DONE. Use apply_affine_calibration.py with the affine_calibration.npz")
    print(f"generated at: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
