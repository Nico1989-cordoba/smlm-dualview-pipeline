#!/usr/bin/env python3
"""
Final step (headless, big-data): apply the affine calibration to the ALREADY
cropped+split WT Ad ROI1_1 channels (verde_cropped.tif / rojo_cropped.tif,
50,000 frames each) -- no re-splitting of a raw dual-view frame involved,
avoiding the "mid = width // 2" bug entirely.

verde: cropped to crop_region only (no warp).
rojo:  affine-corrected (RANSAC-fit matrix, coarse-alignment enabled) then
       cropped to the same crop_region -- pixel-perfectly co-registered with
       verde.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import apply_affine_calibration as A

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WT_DIR = Path(
    r"C:\Users\nicol\OneDrive\Doctorado\Resultados\9.6.2026\WT Ad\20260609-3DSTORM_addWT_b2spec_41_ROI1_1"
)
CALIBRATION_NPZ = WT_DIR / "affine_calibration.npz"
VERDE_CROPPED = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack_verde_cropped.tif"
ROJO_CROPPED = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack_rojo_cropped.tif"


def main():
    print("=" * 60)
    print("FINAL STEP (headless): apply calibration to pre-split channels")
    print("  WT Ad ROI1_1 -- 50,000 frames per channel")
    print("=" * 60)
    t_start = time.time()

    affine_matrix, crop_info = A.load_calibration(str(CALIBRATION_NPZ))

    print("\nOpening verde_cropped and rojo_cropped (lazy, single BigTIFF each)...")
    verde_stack = A.LazyStack(str(VERDE_CROPPED))
    rojo_stack = A.LazyStack(str(ROJO_CROPPED))
    print(f"  Verde: mode={verde_stack.mode} n_frames={verde_stack.n_frames} "
          f"shape=({verde_stack.height},{verde_stack.width})")
    print(f"  Rojo:  mode={rojo_stack.mode} n_frames={rojo_stack.n_frames} "
          f"shape=({rojo_stack.height},{rojo_stack.width})")

    if verde_stack.n_frames != 50000 or rojo_stack.n_frames != 50000:
        print("WARNING: expected 50000 frames in both channels. Aborting.")
        verde_stack.close()
        rojo_stack.close()
        return 1

    verde_final_path = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack_verde.tif"
    rojo_final_path = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack_rojo.tif"

    try:
        out_shape = A.process_stream_presplit(
            verde_stack, rojo_stack, affine_matrix, crop_info,
            verde_final_path, rojo_final_path,
        )
        print("\nSaving metadata...")
        A.write_metadata(out_shape, verde_final_path, rojo_final_path,
                         f"{VERDE_CROPPED.name} + {ROJO_CROPPED.name}", str(CALIBRATION_NPZ))
    finally:
        verde_stack.close()
        rojo_stack.close()

    total_elapsed = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"SUCCESS! Total wall time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"  Verde (final): {verde_final_path}")
    print(f"  Rojo  (final): {rojo_final_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
