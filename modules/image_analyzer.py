"""Local logo detection for the Member 1 visual pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from functools import lru_cache

from PIL import Image


DEFAULT_CLASSES_PATH = Path("data/brand_logos/classes.txt")
DEFAULT_MODEL_PATH = Path("models/brand_logo_detector.int8.onnx")


def load_class_names(classes_path: str | Path = DEFAULT_CLASSES_PATH) -> list[str]:
    """Load non-empty logo class names in their YOLO class-id order."""

    path = Path(classes_path)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_image(image_path: str | Path) -> dict[str, Any]:
    """Read image metadata locally without network access or model inference."""

    path = Path(image_path)
    with Image.open(path) as image:
        image.verify()

    with Image.open(path) as image:
        return {
            "path": str(path),
            "format": image.format,
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
        }


def analyze_image(
    image_path: str | Path,
    *,
    model_path: str | Path | None = DEFAULT_MODEL_PATH,
    classes_path: str | Path = DEFAULT_CLASSES_PATH,
    confidence: float = 0.25,
) -> dict[str, Any]:
    """Validate an image and optionally run the local YOLO/ONNX detector."""

    metadata = validate_image(image_path)
    classes = load_class_names(classes_path)
    model_file = Path(model_path) if model_path else None
    model_available = bool(model_file and model_file.is_file())
    detections: list[dict[str, Any]] = []

    if model_available:
        model = _load_model(str(model_file.resolve()))
        if model is not None:
            prediction = model.predict(source=str(image_path), conf=confidence, verbose=False)[0]
            for box in prediction.boxes:
                class_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                coordinates = [round(float(value), 2) for value in box.xyxy[0].tolist()]
                brand = classes[class_id] if class_id < len(classes) else str(class_id)
                detections.append(
                    {
                        "brand_detected": brand,
                        "confidence": round(score, 4),
                        "bbox": coordinates,
                        "class_id": class_id,
                    }
                )
        else:
            model_available = False

    best = max(detections, key=lambda item: item["confidence"], default=None)

    return {
        "brand_detected": best["brand_detected"] if best else None,
        "confidence": best["confidence"] if best else None,
        "bbox": best["bbox"] if best else None,
        "detections": detections,
        "classes": classes,
        "image": metadata,
        "model_path": str(model_file) if model_file else None,
        "model_status": "ready" if model_available else "not_loaded",
    }


@lru_cache(maxsize=2)
def _load_model(model_path: str):
    """Load a YOLO or ONNX model once per process."""
    try:
        from ultralytics import YOLO
        return YOLO(model_path)
    except (ImportError, Exception):
        return None
