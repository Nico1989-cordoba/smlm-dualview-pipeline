#!/usr/bin/env python3
"""
Apply previously saved crop parameters to multiple TIFF files.
"""

import json
from pathlib import Path
import tifffile
import numpy as np
from datetime import datetime


def load_crop_parameters(metadata_file):
    """Load crop parameters from metadata JSON"""
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)

    left = metadata['crop_left_pixel']
    right = metadata['crop_right_pixel']
    return left, right


def apply_crop_to_file(tiff_path, left, right, output_suffix='_crop'):
    """Apply crop parameters to a TIFF file"""
    print(f"\nProcessing: {tiff_path}")

    # Load TIFF
    stack = tifffile.imread(tiff_path)

    if stack.ndim == 2:
        stack = np.expand_dims(stack, axis=0)

    n_frames, height, width = stack.shape
    print(f"  Original shape: {stack.shape}")

    # Check if crop is valid
    if right >= width:
        print(f"  ERROR: Right boundary ({right}) >= image width ({width})")
        return False

    # Apply crop
    cropped = np.concatenate([
        stack[:, :, :left],
        stack[:, :, right+1:]
    ], axis=2)

    print(f"  Cropped shape: {cropped.shape}")

    # Save
    output_path = tiff_path.parent / f"{tiff_path.stem}{output_suffix}.tif"
    print(f"  Saving to: {output_path}")
    tifffile.imwrite(str(output_path), cropped, compression='deflate')

    # Save metadata for this file
    metadata = {
        'source_file': str(tiff_path),
        'cropped_file': str(output_path),
        'original_shape': list(stack.shape),
        'cropped_shape': list(cropped.shape),
        'crop_left_pixel': int(left),
        'crop_right_pixel': int(right),
        'crop_description': f'Removed pixels {left} to {right} (inclusive) from width',
        'removed_pixels': int(right - left + 1),
        'timestamp': datetime.now().isoformat(),
        'space_saved_percent': round(100 * (1 - cropped.size / stack.size), 2)
    }

    metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  Metadata saved to: {metadata_path}")
    return True


def main():
    """Main function - configure these paths"""

    # Path to the metadata file from the first crop (contains the crop parameters)
    metadata_source = r"C:\Users\nicol\OneDrive\Doctorado\Resultados\9.6.2026\cal3D\cal3D_1\cal3D_1_MMStack_crop_metadata.json"

    # List of TIFF files to crop with the same parameters
    files_to_crop = [
        # Add your file paths here, e.g.:
        # r"C:\path\to\file1.tif",
        # r"C:\path\to\file2.tif",
    ]

    if not Path(metadata_source).exists():
        print(f"ERROR: Metadata file not found: {metadata_source}")
        print("\nFirst, run crop_tiff_tool.py to generate metadata from your reference file.")
        return

    # Load crop parameters
    left, right = load_crop_parameters(metadata_source)
    print(f"Loaded crop parameters from: {metadata_source}")
    print(f"  Left pixel: {left}")
    print(f"  Right pixel: {right}")

    if not files_to_crop:
        print("\nNo files to crop. Edit this script and add file paths to 'files_to_crop' list.")
        return

    # Apply to each file
    print("\n" + "="*60)
    print("Applying crop to files...")
    print("="*60)

    success_count = 0
    for file_path in files_to_crop:
        try:
            if apply_crop_to_file(Path(file_path), left, right):
                success_count += 1
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "="*60)
    print(f"Complete! Successfully cropped {success_count}/{len(files_to_crop)} files")
    print("="*60)


if __name__ == '__main__':
    main()
