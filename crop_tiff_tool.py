#!/usr/bin/env python3
"""
Interactive TIFF cropping tool for removing black pixels from multi-frame stacks.
Allows user to select left and right boundaries to crop horizontally across all frames.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from pathlib import Path
import json
from datetime import datetime
import tifffile
import sys
import tkinter as tk
from tkinter import filedialog, messagebox

def select_file(title: str = "Select File", filetypes: list = None, initial_dir: str = None) -> str:
    """Open a file dialog and return the selected file path."""
    if filetypes is None:
        filetypes = [("All files", "*.*")]

    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    if initial_dir is None:
        initial_dir = str(Path.home() / "OneDrive" / "Doctorado" / "Resultados")

    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=filetypes,
        initialdir=initial_dir
    )

    root.destroy()

    if not file_path:
        return None

    return file_path


def load_crop_metadata(metadata_path: str) -> dict:
    """Load crop metadata from JSON file."""
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        return metadata
    except Exception as e:
        print(f"Error loading metadata: {e}")
        return None


def auto_detect_crop_boundaries(image: np.ndarray, margin_px: int = 5) -> tuple[int, int]:
    """Automatically detect the black band between the two channels from the
    horizontal intensity profile, instead of a manual click.

    Finds the intensity peak in each half of the column-wise mean profile,
    then expands outward from each peak until the signal drops below a low
    threshold -- the gap between those two edges is the black band.

    Args:
        image: 2D frame (e.g. a summed/averaged calibration frame).
        margin_px: extra pixels trimmed into each channel side, to avoid
            keeping any faint bleed-through from the gap.

    Returns:
        (left, right): column indices of the black band to remove (inclusive),
        with the same semantics as ``TiffCropperGUI.apply_crop(left, right)``.

    Raises:
        ValueError: if the detected boundaries are inconsistent (e.g. no
            visible gap), so a caller never silently crops a real signal.
    """
    h, w = image.shape
    col_profile = np.mean(image, axis=0)
    mid = w // 2
    left_half = col_profile[:mid]
    right_half = col_profile[mid:]

    left_max_idx = int(np.argmax(left_half))
    right_max_idx = mid + int(np.argmax(right_half))

    threshold = col_profile.min() + 0.1 * (col_profile.max() - col_profile.min())

    ch1_x1 = left_max_idx
    while ch1_x1 < w - 1 and col_profile[ch1_x1] > threshold:
        ch1_x1 += 1

    ch2_x0 = right_max_idx
    while ch2_x0 > 0 and col_profile[ch2_x0] > threshold:
        ch2_x0 -= 1

    left = min(w - 1, ch1_x1 + margin_px)
    right = max(0, ch2_x0 - margin_px)

    if left >= right:
        raise ValueError(
            f"Auto-detected crop boundaries invalid (left={left} >= right={right}); "
            "the black band may be too narrow, absent, or the image too noisy. "
            "Use the interactive GUI (main()) instead."
        )

    return left, right


class TiffCropperGUI:
    def __init__(self, tiff_path):
        self.tiff_path = Path(tiff_path)
        self.fig = None
        self.ax = None
        self.im_display = None
        self.left_pixel = None
        self.right_pixel = None
        self.left_line = None
        self.right_line = None

        # Load TIFF
        print(f"Loading TIFF: {self.tiff_path}")
        self.stack = tifffile.imread(self.tiff_path)

        if self.stack.ndim == 2:
            # Single frame
            self.stack = np.expand_dims(self.stack, axis=0)

        self.n_frames, self.height, self.width = self.stack.shape
        print(f"TIFF shape: {self.stack.shape} (frames, height, width)")

        self.first_frame = self.stack[0]
        self.setup_gui()

    def setup_gui(self):
        """Setup matplotlib figure and axes"""
        self.fig, self.ax = plt.subplots(figsize=(14, 8))

        # Display first frame
        self.im_display = self.ax.imshow(self.first_frame, cmap='gray', aspect='auto')
        self.ax.set_title('Click to set left boundary, then right boundary\n(You can also adjust lines by dragging)',
                         fontsize=12, fontweight='bold')
        self.ax.set_xlabel('Pixel column')
        self.ax.set_ylabel('Pixel row')

        plt.colorbar(self.im_display, ax=self.ax, label='Intensity')

        # Connect mouse events
        self.cid_click = self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.cid_motion = self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)

        self.fig.text(0.5, 0.02, 'Left click to set boundaries | Right click to reset | Close window when done',
                     ha='center', fontsize=10, style='italic')

        plt.tight_layout()
        plt.show()

    def on_click(self, event):
        """Handle mouse click events"""
        if event.inaxes != self.ax:
            return

        if event.button == 3:  # Right click - reset
            self.left_pixel = None
            self.right_pixel = None
            self.update_lines()
            print("Reset boundaries")
            return

        if event.button != 1:  # Only left click
            return

        x = int(event.xdata)

        if self.left_pixel is None:
            self.left_pixel = x
            print(f"Left boundary set at pixel: {self.left_pixel}")
            self.update_lines()
        elif self.right_pixel is None:
            if x <= self.left_pixel:
                print(f"Right boundary must be > left boundary ({self.left_pixel})")
                return
            self.right_pixel = x
            print(f"Right boundary set at pixel: {self.right_pixel}")
            print(f"\nCrop region: pixels {self.left_pixel} to {self.right_pixel} will be REMOVED")
            print(f"Remaining width: {self.width - (self.right_pixel - self.left_pixel + 1)} pixels")
            self.update_lines()

    def on_motion(self, event):
        """Handle mouse motion for line dragging"""
        if event.inaxes != self.ax or not hasattr(event, 'xdata'):
            return

    def update_lines(self):
        """Update vertical lines showing crop boundaries"""
        # Remove old lines
        if self.left_line:
            self.left_line.remove()
        if self.right_line:
            self.right_line.remove()

        # Draw new lines
        if self.left_pixel is not None:
            self.left_line = self.ax.axvline(x=self.left_pixel, color='red', linestyle='--', linewidth=2, label='Left')

        if self.right_pixel is not None:
            self.right_line = self.ax.axvline(x=self.right_pixel, color='blue', linestyle='--', linewidth=2, label='Right')

        if self.left_pixel is not None or self.right_pixel is not None:
            self.ax.legend(loc='upper right')

        self.fig.canvas.draw_idle()

    def get_crop_boundaries(self):
        """Get and validate crop boundaries"""
        if self.left_pixel is None or self.right_pixel is None:
            print("\nError: Must set both left and right boundaries")
            return None

        if self.left_pixel >= self.right_pixel:
            print("\nError: Left boundary must be less than right boundary")
            return None

        return self.left_pixel, self.right_pixel

    def apply_crop(self, left, right):
        """Apply crop to all frames in the stack"""
        print(f"\nApplying crop to all {self.n_frames} frames...")

        # Extract the region to keep (everything except between left and right)
        cropped = np.concatenate([
            self.stack[:, :, :left],  # Keep left part
            self.stack[:, :, right+1:]  # Keep right part
        ], axis=2)

        print(f"Original shape: {self.stack.shape}")
        print(f"Cropped shape: {cropped.shape}")
        print(f"Space saved: {100 * (1 - cropped.size / self.stack.size):.1f}%")

        return cropped

    def save_results(self, cropped_stack, left, right):
        """Save cropped TIFF and metadata"""
        # Prepare output paths
        stem = self.tiff_path.stem.replace('.ome', '')
        output_dir = self.tiff_path.parent

        tiff_output = output_dir / f"{stem}_crop.tif"
        metadata_output = output_dir / f"{stem}_crop_metadata.json"

        # Save cropped TIFF
        print(f"\nSaving cropped TIFF to: {tiff_output}")
        tifffile.imwrite(str(tiff_output), cropped_stack, compression='deflate')

        # Save metadata
        metadata = {
            'original_file': str(self.tiff_path),
            'original_shape': list(self.stack.shape),
            'cropped_shape': list(cropped_stack.shape),
            'crop_left_pixel': int(left),
            'crop_right_pixel': int(right),
            'crop_description': f'Removed pixels {left} to {right} (inclusive) from width',
            'removed_pixels': int(right - left + 1),
            'timestamp': datetime.now().isoformat(),
            'space_saved_percent': round(100 * (1 - cropped_stack.size / self.stack.size), 2)
        }

        with open(metadata_output, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Metadata saved to: {metadata_output}")
        print("\n" + "="*60)
        print("SUCCESS! Crop complete.")
        print("="*60)
        print(f"Original file: {self.tiff_path}")
        print(f"Cropped file: {tiff_output}")
        print(f"Metadata: {metadata_output}")
        print(f"\nCrop parameters (for other files):")
        print(f"  Left pixel: {left}")
        print(f"  Right pixel: {right}")
        print("="*60)

        return tiff_output, metadata_output


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("="*60)
    print("TIFF CROPPER - Interactive Black Pixel Removal")
    print("="*60)

    # Select TIFF file
    print("\nSelecting TIFF file to crop...")
    tiff_path = select_file(
        title="Select TIFF file to crop",
        filetypes=[("TIFF files", "*.tif *.tiff *.ome.tif"), ("All files", "*.*")],
        initial_dir=str(Path.home() / "OneDrive" / "Doctorado" / "Resultados")
    )

    if tiff_path is None:
        print("No file selected. Exiting.")
        return

    print(f"Selected file: {Path(tiff_path).name}")

    # Ask if user wants to load previous crop metadata
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)

    load_metadata = messagebox.askyesno(
        "Load Previous Crop?",
        "Do you want to load crop parameters from a previous file?\n\n" +
        "Yes: Load metadata and use those crop values\n" +
        "No: Use interactive sliders"
    )

    root.destroy()

    # Initialize cropper
    cropper = TiffCropperGUI(tiff_path)

    # If user wants to load metadata
    if load_metadata:
        print("\nSelecting metadata file...")
        metadata_path = select_file(
            title="Select crop metadata file (*_crop_metadata.json)",
            filetypes=[("JSON files", "*_crop_metadata.json"), ("All files", "*.*")],
            initial_dir=str(Path(tiff_path).parent)
        )

        if metadata_path:
            metadata = load_crop_metadata(metadata_path)
            if metadata and 'crop_left_pixel' in metadata and 'crop_right_pixel' in metadata:
                left = metadata['crop_left_pixel']
                right = metadata['crop_right_pixel']
                print(f"✓ Loaded crop parameters from metadata:")
                print(f"  Left pixel: {left}")
                print(f"  Right pixel: {right}")

                # Apply crop directly without UI
                cropped = cropper.apply_crop(left, right)
                cropper.save_results(cropped, left, right)
                return
            else:
                print("ERROR: Invalid metadata file format")

    # Get boundaries from user interaction (UI)
    print("\nOpening interactive threshold adjustment...")
    boundaries = cropper.get_crop_boundaries()
    if boundaries is None:
        print("\nCancelled or error. Exiting.")
        return

    left, right = boundaries

    # Apply crop and save
    cropped = cropper.apply_crop(left, right)
    cropper.save_results(cropped, left, right)


if __name__ == '__main__':
    main()
