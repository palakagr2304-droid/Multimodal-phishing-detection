"""Local logo detection for the Member 1 visual pipeline."""

from __future__ import annotations

import os
import re
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image

from modules.email_analyzer import analyze_ocr_text


DEFAULT_CLASSES_PATH = Path("data/brand_logos/classes.txt")
DEFAULT_MODEL_PATH = Path("models/brand_logo_detector.int8.onnx")

_LOGIN_FORM_OCR_PATTERN = re.compile(
    r"\b(sign\s*in|log\s*in|login|password|passcode|username|email\s*address|"
    r"verify\s*(your\s*)?(account|identity|password)|confirm\s*(your\s*)?credentials|"
    r"two-factor|one-time\s*password|otp|forgot\s*password|continue\s*to|authenticate)\b",
    re.IGNORECASE,
)

_WINDOWS_TESSERACT_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")),
)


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


def _configure_tesseract(pytesseract_mod: Any) -> None:
    """Point pytesseract at an installed tesseract executable when not on PATH."""
    target_cfg = getattr(pytesseract_mod, "pytesseract", None)
    if target_cfg is None:
        return
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        target_cfg.tesseract_cmd = env_cmd
        return
    if shutil.which("tesseract"):
        return
    for candidate in _WINDOWS_TESSERACT_CANDIDATES:
        if candidate.is_file():
            target_cfg.tesseract_cmd = str(candidate)
            return


def extract_text_from_image(image_path: str | Path) -> dict[str, Any]:
    """Extract visible text from a screenshot using Tesseract OCR (with graceful fallback)."""
    extracted_text = ""
    ocr_engine = "unavailable"
    ocr_available = False
    ocr_error: str | None = None

    try:
        import pytesseract

        _configure_tesseract(pytesseract)
        with Image.open(image_path) as image:
            extracted_text = (pytesseract.image_to_string(image) or "").strip()
        ocr_available = True
        ocr_engine = "tesseract"
    except Exception as exc:
        ocr_error = str(exc)

    if not ocr_available:
        try:
            import easyocr  # type: ignore

            reader = _get_easyocr_reader(easyocr)
            lines = reader.readtext(str(image_path), detail=0)
            extracted_text = "\n".join(str(line).strip() for line in lines if str(line).strip())
            ocr_available = True
            ocr_engine = "easyocr"
            ocr_error = None
        except Exception:
            pass

    if not ocr_available:
        empty_ocr = analyze_ocr_text("")
        return {
            "ocr_available": False,
            "ocr_engine": "unavailable",
            "ocr_error": ocr_error or "No OCR engine binary available.",
            "extracted_text": "",
            "ocr_analysis": empty_ocr,
            "login_cues_detected": [],
            "has_login_form_cues": None,
        }

    cues: list[str] = []
    for match in _LOGIN_FORM_OCR_PATTERN.finditer(extracted_text):
        cue = " ".join(match.group(0).casefold().split())
        if cue not in cues:
            cues.append(cue)

    ocr_analysis = analyze_ocr_text(extracted_text)

    return {
        "ocr_available": True,
        "ocr_engine": ocr_engine,
        "ocr_error": None,
        "extracted_text": extracted_text,
        "ocr_analysis": ocr_analysis,
        "login_cues_detected": cues,
        "has_login_form_cues": bool(cues),
    }


def inspect_visual_login_cues(image_path: str | Path) -> dict[str, Any]:
    """Run local OCR when available to check whether the screenshot depicts a login form."""
    result = extract_text_from_image(image_path)
    return {
        "ocr_available": result["ocr_available"],
        "ocr_engine": result["ocr_engine"],
        "ocr_error": result["ocr_error"],
        "extracted_text": result["extracted_text"],
        "ocr_analysis": result["ocr_analysis"],
        "login_cues_detected": result["login_cues_detected"],
        "has_login_form_cues": result["has_login_form_cues"],
    }


@lru_cache(maxsize=1)
def _get_easyocr_reader(easyocr_mod: Any):
    return easyocr_mod.Reader(["en"], gpu=False, verbose=False)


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
    visual_cues = inspect_visual_login_cues(image_path)

    return {
        "brand_detected": best["brand_detected"] if best else None,
        "confidence": best["confidence"] if best else None,
        "bbox": best["bbox"] if best else None,
        "detections": detections,
        "classes": classes,
        "image": metadata,
        "model_path": str(model_file) if model_file else None,
        "model_status": "ready" if model_available else "not_loaded",
        "ocr_available": visual_cues["ocr_available"],
        "ocr_engine": visual_cues["ocr_engine"],
        "ocr_error": visual_cues["ocr_error"],
        "extracted_text": visual_cues["extracted_text"],
        "ocr_analysis": visual_cues["ocr_analysis"],
        "login_cues_detected": visual_cues["login_cues_detected"],
        "has_login_form_cues": visual_cues["has_login_form_cues"],
    }


@lru_cache(maxsize=2)
def _load_model(model_path: str):
    """Load a YOLO or ONNX model once per process."""
    try:
        from ultralytics import YOLO
        return YOLO(model_path)
    except (ImportError, Exception):
        return None
