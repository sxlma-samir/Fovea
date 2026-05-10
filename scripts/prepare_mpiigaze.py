import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np


#lightweight data structure to hold onto samples, has the imagge path and its gaze coordinate on the x-axis :>
@dataclass
class Sample:
    image_path: Path
    gaze_x: float

#validate the image and catch any problems
def validate_image(path: Path) -> bool:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return False
        
        #convert to image
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img is not None and img.size > 0
    except Exception:
        return False


#find the folder that has the target images
def find_original_folder(mpii_root: Path) -> Path:
    candidates = [p for p in mpii_root.rglob("Original") if p.is_dir() and p.name.lower() == "original"]
    if not candidates:
        raise FileNotFoundError("'original' wasn't found, try another path~'")
    
    #return shortest one
    return sorted(candidates, key=lambda p: len(p.parts))[0]

#find the coordinates from the image annotation line :3
def parse_xy_from_annotation_line(line: str) -> Optional[tuple[float, float]]:
    parts = line.strip().split()
    if not parts:
        return None
    try:
        values = [float(t) for t in parts]
    except ValueError:
        return None
    
    # according to MPIIGaze, x is dim25 and y is dim26
    if len(values) <= 25:
        return None
    return float(values[24]), float(values[25])

#populate samples via the ds
def collect_samples(original_root: Path) -> List[Sample]:
    samples: List[Sample] = []

    #look through the folders and build the path for the annotation texts
    for person_dir in sorted(
        p for p in original_root.iterdir() 
        if p.is_dir() and p.name.startswith("p")):
        for day_dir in sorted(p for p in person_dir.iterdir() if p.is_dir() and p.name.startswith("day")):
            annotation = day_dir / "annotation.txt"
            if not annotation.exists():
                continue
            
            #split lines and put them into text
            lines = annotation.read_text(encoding="utf-8", errors="ignore").splitlines()
            for i, line in enumerate(lines):
                xy = parse_xy_from_annotation_line(line)
                if xy is None:
                    continue
                x, _ = xy

                #img path
                image_path = day_dir / f"{i + 1:04d}.jpg"
                if not image_path.exists():
                    continue
                if not validate_image(image_path):
                    continue

                samples.append(Sample(image_path=image_path, gaze_x=x))
    return samples


def collect_samples_round_robin(original_root: Path) -> List[Sample]:
    samples: List[Sample] = []

    person_dirs = sorted(p for p in original_root.iterdir() if p.is_dir() and p.name.startswith("p"))
    person_days: List[List[Path]] = [
        sorted(p for p in person_dir.iterdir() if p.is_dir() and p.name.startswith("day")) for person_dir in person_dirs
    ]
    max_days = max((len(days) for days in person_days), default=0)

    for day_idx in range(max_days):
        for days in person_days:
            if day_idx >= len(days):
                continue
            day_dir = days[day_idx]
            annotation = day_dir / "annotation.txt"
            if not annotation.exists():
                continue

            lines = annotation.read_text(encoding="utf-8", errors="ignore").splitlines()
            for i, line in enumerate(lines):
                xy = parse_xy_from_annotation_line(line)
                if xy is None:
                    continue
                x, _ = xy

                image_path = day_dir / f"{i + 1:04d}.jpg"
                if not image_path.exists():
                    continue
                if not validate_image(image_path):
                    continue

                samples.append(Sample(image_path=image_path, gaze_x=x))

    return samples


def class_from_x(x: float, x1: float, x2: float) -> str:
    if x <= x1:
        return "left"
    if x >= x2:
        return "right"
    return "ignore"


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mpii-root", 
        type=str, 
        default="data/raw", 
        help="Root that contains MPIIGaze files.")
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw/mpiigaze_left_right",
        help="where the classified left/right images are headed",
    )

    parser.add_argument(
        "--max-per-class",
        type=int,
        default=5000,
        help="cap per class",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove existing output dir before writing new files.",
    )
    args = parser.parse_args()

    mpii_root = Path(args.mpii_root)
    output_dir = Path(args.output_dir)
    original_root = find_original_folder(mpii_root)
    print(f"Using MPIIGaze original pics: {original_root}")

    #samples = collect_samples(original_root)
    samples = collect_samples_round_robin(original_root)
    if not samples:
        raise RuntimeError("womp womp")

    #get the x percentile from data
    x_values = np.array([s.gaze_x for s in samples], dtype=np.float32)
    x1 = float(np.quantile(x_values, 1.0 / 3.0))
    x2 = float(np.quantile(x_values, 2.0 / 3.0))

    #info yareit pls work ba2a
    print(f"Collected samples: {len(samples)}")
    print(f"x quantiles: q1={x1:.6f}, q2={x2:.6f}")

    if args.clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    for c in ["left", "right"]:
        (output_dir / c).mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {"left": 0, "right": 0}
    ignored_middle = 0
    max_per_class = int(args.max_per_class)
    for s in samples:
        cls = class_from_x(s.gaze_x, x1, x2)
        if cls == "ignore":
            ignored_middle += 1
            continue
        if max_per_class > 0 and counts[cls] >= max_per_class:
            continue

        #uhhh recheck this one later
        # Keep identity/day information in filename to avoid collisions.
        dst_name = f"{s.image_path.parents[1].name}_{s.image_path.parent.name}_{s.image_path.name}"
        dst = output_dir / cls / dst_name
        shutil.copy2(s.image_path, dst)
        counts[cls] += 1

    total_kept = counts["left"] + counts["right"]

    #lets not repeat mistakes (ha)+
    if total_kept < 1000:
        raise RuntimeError(
            f"Prepared only {total_kept} images (<1000). Increase --max-per-class or check dataset extraction."
        )

    print(f"Ignored middle-third samples: {ignored_middle}")
    print("Class counts:", counts)
    print(f"Prepared dataset at: {output_dir}")


if __name__ == "__main__":
    main()