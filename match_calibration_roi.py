#!/usr/bin/env python3
"""
Re-crop a calibration bead TIFF to match the exact camera ROI of a target
acquisition, using the real hardware ROI recorded by MicroManager -- no
centering assumption needed.

Why this exists
----------------
A calibration TIFF (beads) and a real acquisition are only directly
interchangeable if they share the same camera ROI (same physical patch of the
sensor). When they don't, the channel split position and bead positions are
in different coordinate systems and the matrix/crop_region from one cannot be
applied to the other.

MicroManager records the camera ROI actually used for each acquisition in the
per-frame ``MicroManagerMetadata`` tag, as a string ``"x-y-width-height"``
(sensor-pixel offset + size). This script reads that field from both files,
computes the offset of the target's ROI within the calibration's ROI, and
crops the calibration TIFF (all frames) down to exactly the target's window.

The result is a calibration TIFF that shares the target's exact field of view
-- feed it into affine_calibrator.py / hybrid_calibrator.py as if it had been
acquired directly with that ROI.
"""

from __future__ import annotations

import sys
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile
import tkinter as tk
from tkinter import filedialog


def select_file(title: str, initial_dir: str | None = None) -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title=title,
        filetypes=[("TIFF files", "*.tif *.tiff *.ome.tif"), ("All files", "*.*")],
        initialdir=initial_dir or str(Path.home() / "OneDrive" / "Doctorado" / "Resultados"),
    )
    root.destroy()
    if not path:
        print("No file selected. Exiting.")
        sys.exit(1)
    return path


def read_camera_roi(tiff_path: Path) -> tuple[int, int, int, int]:
    """Read the MicroManager camera ROI from a TIFF's first-frame metadata.

    Returns:
        (x, y, width, height) in full-sensor pixel coordinates.

    Raises:
        ValueError: if the ROI field is missing (non-MicroManager TIFF).
    """
    tf = tifffile.TiffFile(str(tiff_path))
    try:
        mm = tf.pages[0].tags["MicroManagerMetadata"].value
        roi_str = mm["ROI"]
    except KeyError as exc:
        raise ValueError(
            f"No MicroManager ROI metadata found in {tiff_path}. "
            "This tool only works with MicroManager-acquired TIFFs."
        ) from exc
    x, y, w, h = (int(v) for v in roi_str.split("-"))
    return x, y, w, h


def crop_calibration_to_target_roi(
    calibration_tiff: Path, target_tiff: Path, output_path: Path
) -> dict:
    """Crop every frame of ``calibration_tiff`` to the sensor window used by
    ``target_tiff``, using the real ROI offsets recorded by MicroManager.

    Returns:
        A metadata dict describing the crop (also written alongside the output).
    """
    cal_roi = read_camera_roi(calibration_tiff)
    tgt_roi = read_camera_roi(target_tiff)
    cx, cy, cw, ch = cal_roi
    tx, ty, tw, th = tgt_roi

    print(f"Calibration ROI ({calibration_tiff.name}): x={cx} y={cy} w={cw} h={ch}")
    print(f"Target ROI      ({target_tiff.name}): x={tx} y={ty} w={tw} h={th}")

    if not (cx <= tx and tx + tw <= cx + cw and cy <= ty and ty + th <= cy + ch):
        raise ValueError(
            "Target ROI is not fully contained within the calibration ROI -- "
            "cannot crop. Sensor boxes: calibration="
            f"x=[{cx},{cx+cw}) y=[{cy},{cy+ch}); target=x=[{tx},{tx+tw}) y=[{ty},{ty+th})"
        )

    dx = tx - cx
    dy = ty - cy
    print(f"Offset of target ROI within calibration ROI: dx={dx}, dy={dy}")

    stack = tifffile.imread(str(calibration_tiff))
    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]

    cropped = stack[:, dy:dy + th, dx:dx + tw].copy()
    print(f"Cropped shape: {cropped.shape} (expected frames x {th} x {tw})")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(output_path), cropped, compression="deflate")

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "calibration_source": str(calibration_tiff),
        "target_reference": str(target_tiff),
        "calibration_roi_xywh": list(cal_roi),
        "target_roi_xywh": list(tgt_roi),
        "offset_dx_dy": [dx, dy],
        "output_file": str(output_path),
        "output_shape": list(cropped.shape),
    }
    meta_path = output_path.with_name(output_path.stem + "_roi_match_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nWrote: {output_path}")
    print(f"Wrote: {meta_path}")

    return metadata


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("MATCH CALIBRATION TO TARGET CAMERA ROI")
    print("=" * 60)

    print("\nSelect the calibration bead TIFF (e.g. cal3D_1_MMStack.ome.tif,")
    print("the ORIGINAL file, not an already-cropped version)...")
    calibration_tiff = Path(select_file("Select calibration bead TIFF (original, uncropped)"))

    print("\nSelect the target acquisition TIFF (only its metadata is read --")
    print("the first file of a multi-file series is enough)...")
    target_tiff = Path(select_file(
        "Select target acquisition TIFF (metadata only, e.g. the _MMStack.ome.tif)",
        initial_dir=str(calibration_tiff.parent),
    ))

    output_name = f"{calibration_tiff.stem.replace('.ome', '')}_matched_to_{target_tiff.parent.name}.tif"
    output_path = calibration_tiff.parent / output_name

    try:
        crop_calibration_to_target_roi(calibration_tiff, target_tiff, output_path)
    except ValueError as e:
        print(f"\nERROR: {e}")
        return

    print("\n" + "=" * 60)
    print("DONE. Use this file as the calibration input for")
    print("affine_calibrator.py / hybrid_calibrator.py:")
    print(f"  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
