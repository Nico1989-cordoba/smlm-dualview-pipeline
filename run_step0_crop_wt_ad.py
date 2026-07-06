#!/usr/bin/env python3
"""
Step 0 (headless, big-data): remove the black band and split into verde/rojo
for the real WT Ad ROI1_1 raw stack (50,000 frames across 10 MicroManager
files) -- NO affine correction yet. Streaming, constant memory, reuses the
already-validated LazyStack (handles the multi-file MMStack series).

Crop boundaries: cal3D_1_MMStack_crop_metadata.json's crop_left_pixel=332 /
crop_right_pixel=1042 were computed on cal3D_1's ORIGINAL raw frame (1368 px
wide). WT Ad ROI1_1's raw frame is 1344 px wide -- a DIFFERENT camera ROI
(MicroManager ROI offset dx=12 relative to cal3D_1, per the per-frame
MicroManagerMetadata "ROI" field). The pixel indices are translated by that
offset before being applied here: left=332-12=320, right=1042-12=1030.
"""

import sys
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import apply_affine_calibration as A  # reuse LazyStack

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WT_DIR = Path(
    r"C:\Users\nicol\OneDrive\Doctorado\Resultados\9.6.2026\WT Ad\20260609-3DSTORM_addWT_b2spec_41_ROI1_1"
)
RAW_TIFF = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack.ome.tif"
CAL_CROP_METADATA = Path(
    r"C:\Users\nicol\OneDrive\Doctorado\Resultados\9.6.2026\cal3D\cal3D_1\cal3D_1_MMStack_crop_metadata.json"
)

CAL_ROI = (420, 1268, 1368, 316)   # cal3D_1: x, y, w, h (MicroManager ROI field)
WT_ROI = (432, 1284, 1344, 296)    # WT Ad ROI1_1: x, y, w, h


def translate_crop_boundaries() -> tuple[int, int]:
    meta = json.loads(CAL_CROP_METADATA.read_text())
    left_cal = meta["crop_left_pixel"]
    right_cal = meta["crop_right_pixel"]
    dx = WT_ROI[0] - CAL_ROI[0]
    left_wt = left_cal - dx
    right_wt = right_cal - dx
    print(f"  cal3D_1 crop metadata: left={left_cal}, right={right_cal} "
          f"(on {meta['original_shape'][2]}px-wide original frame)")
    print(f"  ROI offset dx = {WT_ROI[0]} - {CAL_ROI[0]} = {dx}")
    print(f"  Translated for WT Ad ({WT_ROI[2]}px-wide raw frame): "
          f"left={left_wt}, right={right_wt}")
    return left_wt, right_wt


def main():
    print("=" * 60)
    print("STEP 0 (headless, big-data): crop black band + split channels")
    print("  WT Ad ROI1_1 -- 50,000 frames, NO affine correction yet")
    print("=" * 60)
    t_start = time.time()

    left, right = translate_crop_boundaries()

    print("\nOpening raw stack (lazy / disk-backed, spans 10 files)...")
    stack = A.LazyStack(str(RAW_TIFF))
    print(f"  Frames: {stack.n_frames}, full frame: {stack.height} x {stack.width}, "
          f"dtype: {stack.dtype}, mode: {stack.mode}")

    if stack.n_frames != 50000:
        print(f"WARNING: expected 50000 frames, got {stack.n_frames}. Aborting.")
        stack.close()
        return 1

    verde_w = left
    rojo_w = stack.width - (right + 1)
    print(f"  Verde (left) width after crop: {verde_w} px  (columns [0, {left}))")
    print(f"  Rojo (right) width after crop: {rojo_w} px  (columns [{right+1}, {stack.width}))")

    verde_path = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack_verde_cropped.tif"
    rojo_path = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_MMStack_rojo_cropped.tif"

    n_frames = stack.n_frames
    out_bytes = n_frames * stack.height * max(verde_w, rojo_w) * 2
    use_bigtiff = out_bytes > 3.8e9
    print(f"  Estimated size per channel: ~{out_bytes/1e9:.2f} GB  (BigTIFF: {use_bigtiff})")

    write_kwargs = dict(photometric="minisblack", contiguous=True, compression=None)

    print("\nStreaming crop + split across all frames...")
    with tifffile.TiffWriter(str(verde_path), bigtiff=use_bigtiff) as vw, \
         tifffile.TiffWriter(str(rojo_path), bigtiff=use_bigtiff) as rw:
        for i in range(n_frames):
            frame = stack.frame(i)
            verde = np.ascontiguousarray(frame[:, :left], dtype=np.uint16)
            rojo = np.ascontiguousarray(frame[:, right + 1:], dtype=np.uint16)
            vw.write(verde, **write_kwargs)
            rw.write(rojo, **write_kwargs)

            if (i + 1) % max(1, n_frames // 20) == 0 or (i + 1) == n_frames:
                elapsed = time.time() - t_start
                rate = (i + 1) / elapsed if elapsed > 0 else 0.0
                remaining = (n_frames - i - 1) / rate if rate > 0 else 0.0
                print(f"  Frame {i + 1:7d}/{n_frames}  ({rate:6.1f} fps, ~{remaining:6.0f}s left)")

    stack.close()

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "source_raw_tiff": str(RAW_TIFF),
        "calibration_crop_metadata_source": str(CAL_CROP_METADATA),
        "cal3D_1_roi_xywh": list(CAL_ROI),
        "wt_ad_roi_xywh": list(WT_ROI),
        "roi_offset_dx": WT_ROI[0] - CAL_ROI[0],
        "cal3D_1_crop_left_pixel": 332,
        "cal3D_1_crop_right_pixel": 1042,
        "wt_ad_crop_left_pixel": left,
        "wt_ad_crop_right_pixel": right,
        "n_frames": n_frames,
        "verde_shape": [n_frames, stack.height, verde_w],
        "rojo_shape": [n_frames, stack.height, rojo_w],
        "verde_file": str(verde_path),
        "rojo_file": str(rojo_path),
    }
    meta_path = WT_DIR / "20260609-3DSTORM_addWT_b2spec_41_ROI1_1_crop_only_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    total_elapsed = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"SUCCESS! Total wall time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"  Verde (cropped only): {verde_path}")
    print(f"  Rojo  (cropped only): {rojo_path}")
    print(f"  Metadata: {meta_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
