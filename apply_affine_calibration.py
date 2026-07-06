#!/usr/bin/env python3
"""
Apply a pre-calculated affine calibration to a raw dual-view TIFF stack.

BIG-DATA / STREAMING VERSION
----------------------------
Designed for stacks of tens of thousands of frames. Key properties:

  * Constant (flat) memory: frames are read one at a time from a disk-backed
    memory-map and written one at a time to the output files. The full stack is
    NEVER held in RAM.
  * The interpolation coordinate map is computed ONCE (it is identical for every
    frame) and reused, instead of being rebuilt per frame.
  * Output is written incrementally with tifffile.TiffWriter (BigTIFF when the
    result would exceed ~4 GB).

Outputs, next to the input file:
  * <base>_verde.tif   left channel (reference), cropped
  * <base>_rojo.tif    right channel (target), affine-corrected + cropped
  * <base>_calibrated_metadata.json
"""

import numpy as np
import tifffile
from pathlib import Path
import json
from datetime import datetime
import tkinter as tk
from tkinter import filedialog
import sys
import time
from scipy.ndimage import map_coordinates

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Compression for the output stacks. None = fastest (raw). Use "zlib" to make
# smaller files at the cost of write/read speed.
OUTPUT_COMPRESSION = None
# Above this estimated output size (bytes) we switch to BigTIFF (classic TIFF
# is limited to 4 GB).
BIGTIFF_THRESHOLD = int(3.8e9)


# ---------------------------------------------------------------------------
# File dialog helpers
# ---------------------------------------------------------------------------
def select_file(title="Select File", filetypes=None, initial_dir=None) -> str:
    """Open a file dialog and return the selected file path (exits if cancelled)."""
    if filetypes is None:
        filetypes = [("All files", "*.*")]

    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    if initial_dir is None:
        initial_dir = str(Path.home() / "OneDrive" / "Doctorado" / "Resultados")

    file_path = filedialog.askopenfilename(
        title=title, filetypes=filetypes, initialdir=initial_dir
    )
    root.destroy()

    if not file_path:
        print("No file selected. Exiting.")
        sys.exit(1)
    return file_path


# ---------------------------------------------------------------------------
# Calibration loading
# ---------------------------------------------------------------------------
def load_calibration(calibration_npz_path: str) -> tuple[np.ndarray, dict]:
    """Load the affine matrix and the crop region saved during calibration."""
    calibration_npz_path = Path(calibration_npz_path)
    if not calibration_npz_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calibration_npz_path}")

    data = np.load(calibration_npz_path)
    affine_matrix = data['affine_matrix']

    # Crop region: prefer the standalone crop_region.json, fall back to the
    # combined calibration JSON.
    crop_json_path = calibration_npz_path.parent / "crop_region.json"
    if crop_json_path.exists():
        with open(crop_json_path, 'r') as f:
            crop_info = json.load(f)
    else:
        json_path = calibration_npz_path.parent / "affine_calibration.json"
        if json_path.exists():
            with open(json_path, 'r') as f:
                crop_info = json.load(f).get('crop_region', {})
        else:
            raise FileNotFoundError("No crop region information found")

    if not all(k in crop_info for k in ('y_min', 'y_max', 'x_min', 'x_max')):
        raise ValueError("Crop region JSON is missing y_min/y_max/x_min/x_max")

    print(f"Loaded calibration from: {calibration_npz_path}")
    print(f"  Affine matrix shape: {affine_matrix.shape}")
    print(f"  Crop region: y=[{crop_info['y_min']}, {crop_info['y_max']}], "
          f"x=[{crop_info['x_min']}, {crop_info['x_max']}]")
    return affine_matrix, crop_info


# ---------------------------------------------------------------------------
# Lazy (disk-backed) stack reader
# ---------------------------------------------------------------------------
class LazyStack:
    """Read a multi-frame TIFF one frame at a time without loading it all.

    Tries a memory-map first (fast, works for single-file uncompressed
    contiguous TIFFs). For MicroManager stacks SPLIT ACROSS MULTIPLE FILES
    (e.g. ``..._MMStack.ome.tif``, ``..._MMStack_1.ome.tif``, ...), indexes by
    each segment file's OWN page count instead.

    Earlier versions of this class used ``tif.series[0].pages`` for the
    multi-file case, which requires tifffile to reconstruct a *combined*
    frame index by re-reading MicroManager's "IndexMap" header from every
    segment file. That reconstruction has been observed to fail
    intermittently in this environment (``ValueError: invalid
    index_header=...`` / ``KeyError: 'IndexMap'``), apparently after heavy
    I/O in the same folder (e.g. writing several GB of output) -- possibly
    OneDrive re-syncing the segment files. When it fails, the file cannot be
    opened at all, which is worse than the earlier bug where ``tif.pages``
    silently truncated the stack to one segment.

    Indexing by per-file page count sidesteps this: it only needs a valid
    TIFF IFD chain within each individual segment file, not a cross-file
    IndexMap, and each segment's TiffFile is kept open for the LazyStack's
    lifetime (no repeated open/close per frame either, avoiding the
    "reading array from closed file" warnings the old approach produced).
    """

    def __init__(self, path: str):
        self._mm = None
        self._tif = None
        self._segment_files = None
        self._seg_offsets = None

        p = Path(path)
        segments = self._find_mmstack_segments(p)

        if segments is None:
            try:
                mm = tifffile.memmap(str(p))
                if mm.ndim == 2:
                    mm = mm[np.newaxis, ...]
                self._mm = mm
                self.n_frames = int(mm.shape[0])
                self.height = int(mm.shape[-2])
                self.width = int(mm.shape[-1])
                self.dtype = mm.dtype
                self.mode = "memmap"
                return
            except Exception:
                pass

            tif = tifffile.TiffFile(str(p))
            self._tif = tif
            self._pages = tif.pages
            self.n_frames = len(self._pages)
            p0 = self._pages[0].asarray()
            self.height = int(p0.shape[-2])
            self.width = int(p0.shape[-1])
            self.dtype = p0.dtype
            self.mode = "pages"
            return

        self._segment_files = [tifffile.TiffFile(str(s)) for s in segments]
        frames_per_segment = [len(tf.pages) for tf in self._segment_files]
        self._seg_offsets = np.cumsum([0] + frames_per_segment)
        self.n_frames = int(self._seg_offsets[-1])
        p0 = self._segment_files[0].pages[0]
        self.height = int(p0.shape[-2])
        self.width = int(p0.shape[-1])
        self.dtype = p0.dtype
        self.mode = "segments"
        print(f"  Note: stack spans {len(segments)} files on disk "
              f"(split MicroManager acquisition) - indexing by per-file page count.")

    @staticmethod
    def _find_mmstack_segments(path: Path):
        """If ``path`` belongs to a MicroManager ``_MMStack`` multi-file
        series, return all segment paths sorted in acquisition order.
        Otherwise return None (treat as a plain single-file TIFF).
        """
        name = path.name
        if "_MMStack" not in name:
            return None
        prefix = name.split("_MMStack")[0]
        candidates = sorted(path.parent.glob(f"{prefix}_MMStack*.ome.tif"))
        # A derived file (e.g. "..._MMStack_verde_cropped.tif") contains
        # "_MMStack" in its name but doesn't itself match the "*.ome.tif"
        # segment glob, so it won't appear in `candidates` -- without this
        # check, opening it here would silently glob up the ORIGINAL raw
        # segment files instead and read garbage (wrong width/content).
        if path.resolve() not in {c.resolve() for c in candidates}:
            return None
        if len(candidates) <= 1:
            return None

        def sort_key(seg_path):
            stem = seg_path.name
            if "_MMStack_" in stem:
                tail = stem.split("_MMStack_")[1].split(".")[0]
                try:
                    return int(tail)
                except ValueError:
                    return -1
            return -1  # the un-suffixed base file sorts first

        candidates.sort(key=sort_key)
        return candidates

    def frame(self, i: int) -> np.ndarray:
        if self.mode == "memmap":
            return np.asarray(self._mm[i])
        if self.mode == "pages":
            return self._pages[i].asarray()
        seg = int(np.searchsorted(self._seg_offsets[1:], i, side="right"))
        local_idx = int(i - self._seg_offsets[seg])
        return self._segment_files[seg].pages[local_idx].asarray()

    def close(self):
        if self._tif is not None:
            self._tif.close()
        if self._segment_files is not None:
            for tf in self._segment_files:
                tf.close()


# ---------------------------------------------------------------------------
# Core: precompute coordinate map (once)
# ---------------------------------------------------------------------------
def precompute_target_coords(affine_matrix: np.ndarray, crop_info: dict):
    """Build the (2, h_crop, w_crop) coordinate array used for interpolation.

    For every output pixel (in the cropped reference frame) it stores the
    corresponding (y, x) location in the target channel. This is IDENTICAL for
    every frame, so we compute it a single time.
    """
    y_min, y_max = crop_info['y_min'], crop_info['y_max']
    x_min, x_max = crop_info['x_min'], crop_info['x_max']
    h_crop, w_crop = y_max - y_min, x_max - x_min

    A = affine_matrix[:, :2]
    b = affine_matrix[:, 2]
    A_inv = np.linalg.inv(A)  # raises if singular -> caught by caller

    yy, xx = np.meshgrid(np.arange(h_crop), np.arange(w_crop), indexing='ij')
    ref = np.stack([(yy + y_min).ravel(), (xx + x_min).ravel()], axis=1) - b
    tgt = (A_inv @ ref.T).T
    y_tgt = tgt[:, 0].reshape(h_crop, w_crop)
    x_tgt = tgt[:, 1].reshape(h_crop, w_crop)

    # float64 coordinates so interpolation rounding exactly matches the
    # validated per-frame implementation (the array is tiny: 2 * h * w).
    coords = np.asarray([y_tgt, x_tgt], dtype=np.float64)
    return coords, (h_crop, w_crop)


# ---------------------------------------------------------------------------
# Streaming pipeline
# ---------------------------------------------------------------------------
def process_stream(stack: LazyStack, affine_matrix: np.ndarray, crop_info: dict,
                   verde_path: Path, rojo_path: Path):
    """Read -> split -> (crop verde / warp+crop rojo) -> write, frame by frame."""
    y_min, y_max = crop_info['y_min'], crop_info['y_max']
    x_min, x_max = crop_info['x_min'], crop_info['x_max']

    coords, (h_crop, w_crop) = precompute_target_coords(affine_matrix, crop_info)

    n_frames = stack.n_frames
    mid = stack.width // 2

    # Decide BigTIFF based on estimated output size (uint16 = 2 bytes/pixel).
    out_bytes = n_frames * h_crop * w_crop * 2
    use_bigtiff = out_bytes > BIGTIFF_THRESHOLD

    print(f"\nProcessing {n_frames} frames  (read mode: {stack.mode})")
    print(f"  Output frame size: {h_crop} x {w_crop}")
    print(f"  Estimated size per channel: {out_bytes / 1e9:.2f} GB  "
          f"(BigTIFF: {use_bigtiff})")

    start = time.time()
    # Contiguous writing (fastest) is only valid without compression; a
    # compressed stack cannot be a contiguous series.
    write_kwargs = dict(photometric='minisblack',
                        contiguous=(OUTPUT_COMPRESSION is None),
                        compression=OUTPUT_COMPRESSION)

    with tifffile.TiffWriter(str(verde_path), bigtiff=use_bigtiff) as vw, \
         tifffile.TiffWriter(str(rojo_path), bigtiff=use_bigtiff) as rw:

        for i in range(n_frames):
            frame = stack.frame(i)

            # Left channel (reference): just crop.
            verde = frame[:, :mid][y_min:y_max, x_min:x_max]

            # Right channel (target): affine-correct via the precomputed map,
            # then it is already cropped to the output size.
            tgt = frame[:, mid:].astype(np.float32, copy=False)
            rojo = map_coordinates(tgt, coords, order=1, cval=0.0, prefilter=False)
            rojo = np.clip(rojo, 0, 65535).astype(np.uint16)

            vw.write(np.ascontiguousarray(verde, dtype=np.uint16), **write_kwargs)
            rw.write(rojo, **write_kwargs)

            if (i + 1) % max(1, n_frames // 20) == 0 or (i + 1) == n_frames:
                elapsed = time.time() - start
                rate = (i + 1) / elapsed if elapsed > 0 else 0.0
                remaining = (n_frames - i - 1) / rate if rate > 0 else 0.0
                print(f"  Frame {i + 1:7d}/{n_frames}  "
                      f"({rate:6.1f} fps, ~{remaining:6.0f}s left)")

    total = time.time() - start
    print(f"\n  Done in {total:.1f}s "
          f"({n_frames / total:.1f} fps average)")
    return (n_frames, h_crop, w_crop)


def process_stream_presplit(verde_stack: LazyStack, rojo_stack: LazyStack,
                            affine_matrix: np.ndarray, crop_info: dict,
                            verde_out_path: Path, rojo_out_path: Path):
    """Read -> (crop verde / warp+crop rojo) -> write, frame by frame.

    Variant of ``process_stream`` for the case where the two channels are
    ALREADY separate per-channel stacks (each frame is a single channel, not
    a dual-view frame to be split down the middle). This avoids the
    ``mid = width // 2`` assumption in ``process_stream``, which is only
    valid when the black band between channels happens to sit exactly at
    the frame's physical midpoint -- not the case whenever the channels were
    pre-cropped with their own (possibly asymmetric) boundaries.

    ``affine_matrix``/``crop_info`` must be expressed in each channel's own
    local pixel coordinates (column 0 = the first column kept in that
    channel's own crop), matching how the calibration was computed.
    """
    if verde_stack.n_frames != rojo_stack.n_frames:
        raise ValueError(
            f"Frame count mismatch: verde has {verde_stack.n_frames}, "
            f"rojo has {rojo_stack.n_frames}"
        )

    y_min, y_max = crop_info['y_min'], crop_info['y_max']
    x_min, x_max = crop_info['x_min'], crop_info['x_max']

    coords, (h_crop, w_crop) = precompute_target_coords(affine_matrix, crop_info)

    n_frames = verde_stack.n_frames
    out_bytes = n_frames * h_crop * w_crop * 2
    use_bigtiff = out_bytes > BIGTIFF_THRESHOLD

    print(f"\nProcessing {n_frames} frames  "
          f"(verde read mode: {verde_stack.mode}, rojo read mode: {rojo_stack.mode})")
    print(f"  Output frame size: {h_crop} x {w_crop}")
    print(f"  Estimated size per channel: {out_bytes / 1e9:.2f} GB  "
          f"(BigTIFF: {use_bigtiff})")

    start = time.time()
    write_kwargs = dict(photometric='minisblack',
                        contiguous=(OUTPUT_COMPRESSION is None),
                        compression=OUTPUT_COMPRESSION)

    with tifffile.TiffWriter(str(verde_out_path), bigtiff=use_bigtiff) as vw, \
         tifffile.TiffWriter(str(rojo_out_path), bigtiff=use_bigtiff) as rw:

        for i in range(n_frames):
            verde_frame = verde_stack.frame(i)
            verde = verde_frame[y_min:y_max, x_min:x_max]

            rojo_frame = rojo_stack.frame(i).astype(np.float32, copy=False)
            rojo = map_coordinates(rojo_frame, coords, order=1, cval=0.0, prefilter=False)
            rojo = np.clip(rojo, 0, 65535).astype(np.uint16)

            vw.write(np.ascontiguousarray(verde, dtype=np.uint16), **write_kwargs)
            rw.write(rojo, **write_kwargs)

            if (i + 1) % max(1, n_frames // 20) == 0 or (i + 1) == n_frames:
                elapsed = time.time() - start
                rate = (i + 1) / elapsed if elapsed > 0 else 0.0
                remaining = (n_frames - i - 1) / rate if rate > 0 else 0.0
                print(f"  Frame {i + 1:7d}/{n_frames}  "
                      f"({rate:6.1f} fps, ~{remaining:6.0f}s left)")

    total = time.time() - start
    print(f"\n  Done in {total:.1f}s "
          f"({n_frames / total:.1f} fps average)")
    return (n_frames, h_crop, w_crop)


def write_metadata(out_shape, verde_path: Path, rojo_path: Path,
                   source_tiff: str, calibration: str):
    n_frames, h_crop, w_crop = out_shape
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'source_tiff': str(source_tiff),
        'calibration_file': str(calibration),
        'n_frames': int(n_frames),
        'frame_shape': [int(h_crop), int(w_crop)],
        'verde_file': str(verde_path),
        'rojo_file': str(rojo_path),
        'compression': OUTPUT_COMPRESSION or "none",
    }
    json_path = rojo_path.parent / f"{rojo_path.stem.replace('_rojo', '')}_calibrated_metadata.json"
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata: {json_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("APPLY AFFINE CALIBRATION TO TIFF STACKS (streaming)")
    print("=" * 60)

    print("\nSelecting calibration file...")
    calibration_npz = select_file(
        title="Select affine_calibration.npz file",
        filetypes=[("NPZ files", "*.npz"), ("All files", "*.*")],
    )
    print(f"  {Path(calibration_npz).name}")

    print("\nSelecting TIFF stack to calibrate...")
    tiff_path = select_file(
        title="Select TIFF stack to calibrate",
        filetypes=[("TIFF files", "*.tif *.tiff *.ome.tif"), ("All files", "*.*")],
        initial_dir=str(Path(calibration_npz).parent),
    )
    print(f"  {Path(tiff_path).name}")

    try:
        affine_matrix, crop_info = load_calibration(calibration_npz)
    except Exception as e:
        print(f"ERROR loading calibration: {e}")
        return

    # Validate the matrix is invertible before touching the (large) data.
    try:
        np.linalg.inv(affine_matrix[:, :2])
    except np.linalg.LinAlgError:
        print("ERROR: affine matrix is singular, cannot invert.")
        return

    print("\nOpening stack (lazy / disk-backed)...")
    stack = LazyStack(tiff_path)
    print(f"  Frames: {stack.n_frames}, full frame: {stack.height} x {stack.width}, "
          f"dtype: {stack.dtype}")

    output_dir = Path(tiff_path).parent
    base_name = Path(tiff_path).stem.replace('.ome', '').replace('_crop_infocus', '')
    verde_path = output_dir / f"{base_name}_verde.tif"
    rojo_path = output_dir / f"{base_name}_rojo.tif"

    try:
        out_shape = process_stream(stack, affine_matrix, crop_info,
                                   verde_path, rojo_path)
        print("\nSaving metadata...")
        write_metadata(out_shape, verde_path, rojo_path, tiff_path, calibration_npz)
    except Exception as e:
        print(f"ERROR during processing: {e}")
        return
    finally:
        stack.close()

    print("\n" + "=" * 60)
    print("SUCCESS! Calibration applied to all frames.")
    print(f"  Verde: {verde_path}")
    print(f"  Rojo:  {rojo_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
