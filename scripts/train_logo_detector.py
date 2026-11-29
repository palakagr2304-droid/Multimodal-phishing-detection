"""Train the Member 1 YOLO logo detector after the dataset is prepared.

This script intentionally refuses to start when the dataset folders are empty.
It does not download data by itself; Ultralytics may download the base model
when training is explicitly started.
"""

from __future__ import annotations

import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "brand_logos" / "data.yaml"


def validate_dataset(data_root: Path) -> None:
    """Fail early unless both splits contain images and matching labels."""

    for split in ("train", "val"):
        image_dir = data_root / "images" / split
        label_dir = data_root / "labels" / split
        images = {path.stem for path in image_dir.glob("*") if path.is_file()}
        labels = {path.stem for path in label_dir.glob("*.txt") if path.is_file()}

        if not images:
            raise RuntimeError(f"No images found in {image_dir}")
        missing_labels = images - labels
        if missing_labels:
            examples = ", ".join(sorted(missing_labels)[:5])
            raise RuntimeError(f"Missing labels for {split} images: {examples}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    data_file = args.data.resolve()
    data_root = data_file.parent
    try:
        validate_dataset(data_root)
    except RuntimeError as error:
        parser.error(str(error))

    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(PROJECT_ROOT / "runs"),
        name="brand_logo_detector",
    )


if __name__ == "__main__":
    main()
