#!/usr/bin/env python3
"""Visualize one spectrogram patch with its YOLO bounding-box annotations.

Expected YOLO label format (one box per line):
    class_id x_center y_center width height

Coordinates are normalized to [0, 1]. The visualizer follows the SauimBox
patch convention: 3 seconds horizontally and 0..16 kHz vertically, with high
frequencies at the top of the spectrogram.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


PATCH_DURATION_SECONDS = 3.0
SAMPLE_RATE = 32_000
NYQUIST_HZ = SAMPLE_RATE / 2.0
CLASS_NAMES = {0: "sauim_call"}
BOX_COLOR = "lime"


def read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read YOLO rows as (class_id, x_center, y_center, width, height)."""
    if not label_path.is_file():
        raise FileNotFoundError(f"YOLO label file not found: {label_path}")

    boxes: list[tuple[int, float, float, float, float]] = []
    with label_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            fields = line.split()
            if len(fields) != 5:
                raise ValueError(
                    f"Invalid YOLO annotation at {label_path}:{line_number}: "
                    f"expected 5 values, found {len(fields)}"
                )

            try:
                class_value = float(fields[0])
                x_center, y_center, width, height = map(float, fields[1:])
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric YOLO annotation at {label_path}:{line_number}"
                ) from exc

            values = (class_value, x_center, y_center, width, height)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"Non-finite value in YOLO annotation at "
                    f"{label_path}:{line_number}"
                )
            if class_value < 0 or not class_value.is_integer():
                raise ValueError(
                    f"Class ID must be a non-negative integer at "
                    f"{label_path}:{line_number}"
                )
            if width <= 0 or height <= 0:
                raise ValueError(
                    f"Box width and height must be positive at "
                    f"{label_path}:{line_number}"
                )

            # YOLO coordinates should be normalized. Allow tiny rounding error,
            # then clip the box to the image boundary for plotting.
            eps = 1e-5
            if any(value < -eps or value > 1.0 + eps for value in (x_center, y_center, width, height)):
                raise ValueError(
                    f"YOLO coordinates must be normalized to [0, 1] at "
                    f"{label_path}:{line_number}: {fields[1:]}"
                )

            x_center = min(1.0, max(0.0, x_center))
            y_center = min(1.0, max(0.0, y_center))
            width = min(1.0, max(0.0, width))
            height = min(1.0, max(0.0, height))
            boxes.append((int(class_value), x_center, y_center, width, height))

    return boxes


def visualize_patch(
    patch_path: Path,
    label_path: Path,
    output_image: str | None = None,
    output_dir: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Display or save a spectrogram plot with YOLO boxes overlaid."""
    if not patch_path.is_file():
        raise FileNotFoundError(f"Spectrogram patch not found: {patch_path}")

    with Image.open(patch_path) as image_file:
        image = image_file.convert("RGB")

    image_width, image_height = image.size
    boxes = read_yolo_labels(label_path)

    if output_dir is None:
        output_dir = Path.cwd()

    # Keep --output-image as a filename; --output-dir controls its location.
    if output_image is None:
        output_image = f"{patch_path.stem}_overlay.png"
    output_image_path = Path(output_image)
    if output_image_path.name != output_image or output_image_path.is_absolute():
        raise ValueError(
            "--output-image must be a filename only; use --output-dir to choose the directory."
        )
    output_path = output_dir / output_image_path

    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
    ax.imshow(image, origin="upper", interpolation="nearest")

    # imshow(origin='upper') uses image-edge coordinates from -0.5 to N-0.5.
    # The YOLO coordinates describe edges in normalized image coordinates.
    for box_index, (class_id, x_center, y_center, width, height) in enumerate(boxes, start=1):
        x0_norm = max(0.0, x_center - width / 2.0)
        y0_norm = max(0.0, y_center - height / 2.0)
        x1_norm = min(1.0, x_center + width / 2.0)
        y1_norm = min(1.0, y_center + height / 2.0)

        x0 = -0.5 + x0_norm * image_width
        y0 = -0.5 + y0_norm * image_height
        box_width = (x1_norm - x0_norm) * image_width
        box_height = (y1_norm - y0_norm) * image_height

        rect = Rectangle(
            (x0, y0),
            box_width,
            box_height,
            linewidth=1.8,
            edgecolor=BOX_COLOR,
            facecolor="none",
        )
        ax.add_patch(rect)

        class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")
        ax.text(
            x0 + 2,
            max(-0.5, y0 - 3),
            class_name,
            color="black",
            fontsize=9,
            fontweight="bold",
            va="bottom",
            ha="left",
            bbox={"facecolor": BOX_COLOR, "edgecolor": "none", "alpha": 0.9, "pad": 2},
        )

    # Label the pixel axes in physical units: time left-to-right, frequency
    # high-to-low from top to bottom, matching the generator's flipud().
    time_ticks = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    ax.set_xticks([-0.5 + (t / PATCH_DURATION_SECONDS) * image_width for t in time_ticks])
    ax.set_xticklabels([f"{t:g}" for t in time_ticks])

    frequency_ticks = [16_000, 12_000, 8_000, 4_000, 0]
    ax.set_yticks([-0.5 + (1.0 - f / NYQUIST_HZ) * image_height for f in frequency_ticks])
    ax.set_yticklabels([f"{f / 1000:g}" for f in frequency_ticks])

    ax.set_xlim(-0.5, image_width - 0.5)
    ax.set_ylim(image_height - 0.5, -0.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")

    print(f"Patch:       {patch_path}")
    print(f"Annotations: {label_path}")
    print(f"Image size:  {image_width} x {image_height}")
    print(f"Boxes:       {len(boxes)}")

    if show:
        # Display-only mode: do not write a PNG file.
        plt.show()
        print("Plot displayed (not saved).")
        saved_path = None
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        print(f"Plot saved:  {output_path}")
        saved_path = output_path

    plt.close(fig)
    return saved_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot one SauimBox spectrogram patch with its YOLO bounding boxes."
    )
    parser.add_argument("patch", type=Path, help="Spectrogram patch image (PNG/JPG).")
    parser.add_argument("labels", type=Path, help="Corresponding YOLO annotation TXT file; can be empty.")
    parser.add_argument(
        "--output-image",
        default=None,
        help="Output PNG filename (default: <patch_name>_overlay.png).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory where the overlay PNG is saved (default: current directory).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot in a graphical window without saving a PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    visualize_patch(
        patch_path=args.patch,
        label_path=args.labels,
        output_image=args.output_image,
        output_dir=args.output_dir,
        show=args.show,
    )


if __name__ == "__main__":
    main()
