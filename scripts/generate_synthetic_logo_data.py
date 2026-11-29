"""Generate labeled wordmark examples for classes absent from LogoDet-3K.

These images are a training fallback for the learning prototype, not a
replacement for real webpage screenshots. Each image contains one brand name
rendered as a wordmark with a known bounding box.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", type=Path, default=Path("data/brand_logos/classes.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/brand_logos"))
    parser.add_argument("--per-class", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    classes = [line.strip() for line in args.classes.read_text(encoding="utf-8").splitlines() if line.strip()]
    class_ids = {name: index for index, name in enumerate(classes)}
    font_path = Path("C:/Windows/Fonts/arialbd.ttf")
    if not font_path.exists():
        font_path = Path("C:/Windows/Fonts/segoeuib.ttf")
    rng = random.Random(args.seed)

    for brand in classes:
        # Apple has real LogoDet-3K examples already.
        if brand == "Apple":
            continue
        for index in range(args.per_class):
            split = "val" if index % 5 == 0 else "train"
            image_dir = args.output / "images" / split
            label_dir = args.output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)

            width, height = 640, 360
            background = tuple(rng.randint(225, 250) for _ in range(3))
            image = Image.new("RGB", (width, height), background)
            draw = ImageDraw.Draw(image)
            card_x = rng.randint(35, 180)
            card_y = rng.randint(45, 125)
            font_size = rng.randint(32, 74)
            font = ImageFont.truetype(str(font_path), font_size)
            bbox = draw.textbbox((0, 0), brand, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            card_width = min(width - card_x - 25, max(text_width + 70, 260))
            card_height = min(height - card_y - 25, max(text_height + 90, 150))
            draw.rounded_rectangle(
                (card_x, card_y, card_x + card_width, card_y + card_height),
                radius=18,
                fill=(255, 255, 255),
                outline=(190, 195, 205),
                width=2,
            )
            text_x = card_x + (card_width - text_width) // 2
            text_y = card_y + (card_height - text_height) // 2 - bbox[1]
            color = tuple(rng.randint(20, 90) for _ in range(3))
            draw.text((text_x, text_y), brand, font=font, fill=color)

            filename = f"synthetic_{brand.lower()}_{index:04d}.jpg"
            image.save(image_dir / filename, quality=92)
            center_x = (text_x + text_width / 2) / width
            center_y = (text_y + text_height / 2) / height
            label = (
                f"{class_ids[brand]} {center_x:.6f} {center_y:.6f} "
                f"{text_width / width:.6f} {text_height / height:.6f}\n"
            )
            (label_dir / f"{Path(filename).stem}.txt").write_text(label, encoding="utf-8")

    print("Generated synthetic fallback examples for missing non-Apple classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
