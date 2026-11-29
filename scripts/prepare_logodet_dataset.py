"""Extract selected LogoDet-3K classes and convert VOC XML to YOLO labels.

The source archive is kept untouched. By default this command fails when one
or more requested classes are absent, preventing an accidentally incomplete
training dataset. Use --allow-missing only when an explicit partial dataset
is useful for inspection.
"""

from __future__ import annotations

import argparse
import io
import random
import zipfile
from pathlib import Path
from xml.etree import ElementTree


def read_classes(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_annotation(xml_bytes: bytes, class_to_id: dict[str, int]) -> tuple[str, str]:
    root = ElementTree.fromstring(xml_bytes)
    filename = root.findtext("filename")
    size = root.find("size")
    if not filename or size is None:
        raise ValueError("annotation is missing filename or image size")

    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError("annotation has invalid image dimensions")

    labels: list[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in class_to_id:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = float(box.findtext("xmin", "0"))
        ymin = float(box.findtext("ymin", "0"))
        xmax = float(box.findtext("xmax", "0"))
        ymax = float(box.findtext("ymax", "0"))
        box_width = max(0.0, min(xmax, width) - max(xmin, 0.0))
        box_height = max(0.0, min(ymax, height) - max(ymin, 0.0))
        if box_width == 0 or box_height == 0:
            continue
        center_x = (max(xmin, 0.0) + min(xmax, width)) / 2 / width
        center_y = (max(ymin, 0.0) + min(ymax, height)) / 2 / height
        labels.append(
            f"{class_to_id[name]} {center_x:.6f} {center_y:.6f} "
            f"{box_width / width:.6f} {box_height / height:.6f}"
        )
    return filename, "\n".join(labels)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/LogoDet-3K.zip"))
    parser.add_argument("--classes", type=Path, default=Path("data/brand_logos/classes.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/brand_logos"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    classes = read_classes(args.classes)
    class_to_id = {name: index for index, name in enumerate(classes)}
    prefix_by_class = {f"/{name}/": name for name in classes}
    image_entries: list[tuple[str, str, str]] = []

    with zipfile.ZipFile(args.archive) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or not entry.filename.lower().endswith(".xml"):
                continue
            matched_class = next(
                (name for marker, name in prefix_by_class.items() if marker in f"/{entry.filename}"),
                None,
            )
            if matched_class is None:
                continue
            image_name, label_text = parse_annotation(archive.read(entry), class_to_id)
            image_name = Path(image_name).name
            image_path = str(Path(entry.filename).with_name(image_name)).replace("\\", "/")
            image_entries.append((matched_class, image_path, label_text))

        present = {item[0] for item in image_entries}
        missing = [name for name in classes if name not in present]
        if missing and not args.allow_missing:
            raise SystemExit("Missing requested classes: " + ", ".join(missing))

        rng = random.Random(args.seed)
        rng.shuffle(image_entries)
        split_at = int(len(image_entries) * (1 - args.validation_ratio))

        for split, entries in (("train", image_entries[:split_at]), ("val", image_entries[split_at:])):
            image_dir = args.output / "images" / split
            label_dir = args.output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            for brand, source_image_path, label_text in entries:
                destination_name = f"{brand}_{Path(source_image_path).name}"
                destination_image = image_dir / destination_name
                destination_label = label_dir / f"{destination_image.stem}.txt"
                destination_image.write_bytes(archive.read(source_image_path))
                destination_label.write_text(label_text + "\n", encoding="utf-8")

    print(f"Prepared {len(image_entries)} annotated images")
    print("Present classes: " + ", ".join(sorted({item[0] for item in image_entries})))
    if missing:
        print("Missing classes: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
