#!/usr/bin/env python3
"""
Headless (non-interactive) invocation of the streaming applier for the real
WT Ad ROI1_1 big-data run: 50,000 frames across 10 MicroManager-split files.

Bypasses the Tkinter file dialogs in apply_affine_calibration.main() -- those
require mouse interaction and cannot run under an automated/background
invocation. Uses the exact same functions (LazyStack, precompute_target_coords,
process_stream, write_metadata) already validated bit-exact against the
per-frame reference implementation on the cal3D_1 calibration file.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import apply_affine_calibration as A

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CALIBRATION_DIR = Path(
    r"C:\Users\nicol\OneDrive\Doctorado\Resultados\9.6.2026\WT Ad\20260609-3DSTORM_addWT_b2spec_41_ROI1_1"
)
CALIBRATION_NPZ = CALIBRATION_DIR / "affine_calibration.npz"
TARGET_TIFF = (
    CALIBRATION_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack.ome.tif"
)

def main():
    print("=" * 60)
    print("STEP 4 (headless): APPLY CALIBRATION TO WT Ad ROI1_1 (50,000 frames)")
    print("=" * 60)
    t_start = time.time()

    affine_matrix, crop_info = A.load_calibration(str(CALIBRATION_NPZ))

    print("\nOpening stack (lazy / disk-backed, spans 10 files)...")
    stack = A.LazyStack(str(TARGET_TIFF))
    print(f"  Frames: {stack.n_frames}, full frame: {stack.height} x {stack.width}, "
          f"dtype: {stack.dtype}, mode: {stack.mode}")

    if stack.n_frames != 50000:
        print(f"WARNING: expected 50000 frames, got {stack.n_frames}. Aborting.")
        stack.close()
        return 1

    output_dir = TARGET_TIFF.parent
    base_name = TARGET_TIFF.stem.replace(".ome", "")
    verde_path = output_dir / f"{base_name}_verde.tif"
    rojo_path = output_dir / f"{base_name}_rojo.tif"

    try:
        out_shape = A.process_stream(stack, affine_matrix, crop_info, verde_path, rojo_path)
        print("\nSaving metadata...")
        A.write_metadata(out_shape, verde_path, rojo_path, str(TARGET_TIFF), str(CALIBRATION_NPZ))
    finally:
        stack.close()

    total_elapsed = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"SUCCESS! Total wall time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"  Verde: {verde_path}")
    print(f"  Rojo:  {rojo_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
