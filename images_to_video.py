#!/usr/bin/env python3
"""
Combine all images in a folder into a video.
Images are sorted numerically by the number in the filename (e.g. 5.png, 10.png, 15.png).
Uses OpenCV (cv2); no ffmpeg required.
"""

import argparse
import re
import sys
from pathlib import Path
from typing import List

import cv2


def natural_sort_key(path: Path) -> tuple:
    """Sort key: extract numbers from filename for numeric order (5, 10, 15, not 10, 15, 5)."""
    name = path.stem
    numbers = re.findall(r"\d+", name)
    if numbers:
        return (int(numbers[0]), name)
    return (0, name)


def get_sorted_images(folder: Path, extensions: tuple = (".png", ".jpg", ".jpeg", ".bmp")) -> List[Path]:
    """Return image paths in the folder, sorted numerically by filename."""
    paths = []
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in extensions:
            paths.append(p)
    return sorted(paths, key=natural_sort_key)


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine images in a folder into a video")
    parser.add_argument(
        "images_dir",
        nargs="?",
        default="/home/aryamanr/simlingo_tome/eval_results/Bench2Drive/simlingo/bench2drive/1/viz/009RouteScenario_2082_rep0_Town12_OppositeVehicleRunningRedLight_1_22_03_15_17_19_48/debug_viz/simlingo/iter_013.ckpt/_2026_03_15_17_20_51/images",
        help="Folder containing images",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output video path (default: <images_dir>/output.mp4)",
    )
    parser.add_argument(
        "-f", "--fps",
        type=float,
        default=10.0,
        help="Frames per second (default: 10)",
    )
    args = parser.parse_args()

    folder = Path(args.images_dir).resolve()
    if not folder.is_dir():
        print(f"Error: not a directory: {folder}", file=sys.stderr)
        return 1

    images = get_sorted_images(folder)
    if not images:
        print(f"Error: no images found in {folder}", file=sys.stderr)
        return 1

    out_path = Path(args.output).resolve() if args.output else folder / "output.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = args.fps

    # Get size from first frame
    first = cv2.imread(str(images[0]))
    if first is None:
        print(f"Error: could not read image {images[0]}", file=sys.stderr)
        return 1
    h, w = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Warning: skipped (unreadable): {path}", file=sys.stderr)
            continue
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)

    writer.release()
    print(f"Wrote {len(images)} frames to {out_path} ({fps} fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
