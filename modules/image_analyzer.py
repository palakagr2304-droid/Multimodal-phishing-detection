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
from modules.url_analyzer import extract_brand_mentions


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
            from rapidocr_onnxruntime import RapidOCR

            ocr = _get_rapidocr_engine(RapidOCR)
            result_lines, _ = ocr(str(image_path))
            if result_lines:
                extracted_text = "\n".join(
                    str(item[1]).strip() for item in result_lines if len(item) >= 2 and str(item[1]).strip()
                )
            ocr_available = True
            ocr_engine = "rapidocr"
            ocr_error = None
        except Exception:
            pass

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
        empty_ocr["ocr_brand_mentions"] = []
        return {
            "ocr_available": False,
            "ocr_engine": "unavailable",
            "ocr_error": ocr_error or "No OCR engine binary available.",
            "extracted_text": "",
            "ocr_analysis": empty_ocr,
            "ocr_brand_mentions": [],
            "login_cues_detected": [],
            "has_login_form_cues": None,
        }

    cues: list[str] = []
    for match in _LOGIN_FORM_OCR_PATTERN.finditer(extracted_text):
        cue = " ".join(match.group(0).casefold().split())
        if cue not in cues:
            cues.append(cue)

    ocr_analysis = analyze_ocr_text(extracted_text)
    ocr_brands = extract_brand_mentions(extracted_text)
    ocr_analysis["ocr_brand_mentions"] = ocr_brands

    return {
        "ocr_available": True,
        "ocr_engine": ocr_engine,
        "ocr_error": None,
        "extracted_text": extracted_text,
        "ocr_analysis": ocr_analysis,
        "ocr_brand_mentions": ocr_brands,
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
        "ocr_brand_mentions": result["ocr_brand_mentions"],
        "login_cues_detected": result["login_cues_detected"],
        "has_login_form_cues": result["has_login_form_cues"],
    }


@lru_cache(maxsize=1)
def _get_rapidocr_engine(rapidocr_cls: Any):
    return rapidocr_cls()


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
        detections = _run_yolo_inference(
            image_path=image_path,
            model_file=model_file,
            classes=classes,
            confidence=confidence,
        )
        if detections is None:
            detections = []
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
        "ocr_brand_mentions": visual_cues["ocr_brand_mentions"],
        "login_cues_detected": visual_cues["login_cues_detected"],
        "has_login_form_cues": visual_cues["has_login_form_cues"],
    }


def _run_yolo_inference(
    *,
    image_path: str | Path,
    model_file: Path,
    classes: list[str],
    confidence: float,
) -> list[dict[str, Any]] | None:
    """Run logo detection using ultralytics if available, else pure onnxruntime."""
    resolved = str(model_file.resolve())
    model = _load_model(resolved)
    if model is not None:
        detections: list[dict[str, Any]] = []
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
        return detections

    if model_file.suffix.lower() != ".onnx":
        return None
    return _predict_onnx_yolo(
        image_path=image_path,
        model_path=resolved,
        classes=classes,
        confidence=confidence,
    )


@lru_cache(maxsize=2)
def _load_onnx_session(model_path: str):
    """Load an ONNX Runtime InferenceSession once per process."""
    try:
        import onnxruntime as ort

        return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def _nms_boxes(boxes: Any, scores: Any, iou_threshold: float = 0.45) -> list[int]:
    """Pure-NumPy non-maximum suppression returning kept indices."""
    import numpy as np

    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep


def _predict_onnx_yolo(
    *,
    image_path: str | Path,
    model_path: str,
    classes: list[str],
    confidence: float,
    iou_threshold: float = 0.45,
) -> list[dict[str, Any]] | None:
    """Run YOLOv8 ONNX inference with letterboxing and NMS using onnxruntime + NumPy."""
    session = _load_onnx_session(model_path)
    if session is None:
        return None

    import numpy as np

    input_meta = session.get_inputs()[0]
    input_shape = input_meta.shape
    target_h = int(input_shape[2]) if len(input_shape) >= 4 and isinstance(input_shape[2], int) else 320
    target_w = int(input_shape[3]) if len(input_shape) >= 4 and isinstance(input_shape[3], int) else 320

    with Image.open(image_path) as raw_img:
        rgb_img = raw_img.convert("RGB")
        orig_w, orig_h = rgb_img.size

        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = rgb_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

        pad_x = (target_w - new_w) / 2.0
        pad_y = (target_h - new_h) / 2.0
        canvas = Image.new("RGB", (target_w, target_h), (114, 114, 114))
        canvas.paste(resized, (int(round(pad_x)), int(round(pad_y))))

    tensor = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

    outputs = session.run(None, {input_meta.name: tensor})[0]
    preds = np.squeeze(outputs, axis=0)
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T  # [anchors, 4 + num_classes]

    if preds.ndim != 2 or preds.shape[1] <= 4:
        return []

    class_probs = preds[:, 4:]
    class_ids = np.argmax(class_probs, axis=1)
    scores = class_probs[np.arange(len(preds)), class_ids]

    mask = scores >= float(confidence)
    if not np.any(mask):
        return []

    filtered_boxes = preds[mask, :4]
    filtered_scores = scores[mask]
    filtered_classes = class_ids[mask]

    cx = filtered_boxes[:, 0]
    cy = filtered_boxes[:, 1]
    bw = filtered_boxes[:, 2]
    bh = filtered_boxes[:, 3]

    x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))
    xyxy = np.stack([x1, y1, x2, y2], axis=1)

    detections: list[dict[str, Any]] = []
    for cls_id in np.unique(filtered_classes):
        cls_mask = filtered_classes == cls_id
        cls_boxes = xyxy[cls_mask]
        cls_scores = filtered_scores[cls_mask]
        for idx in _nms_boxes(cls_boxes, cls_scores, iou_threshold=iou_threshold):
            box = cls_boxes[idx]
            score = float(cls_scores[idx])
            cid = int(cls_id)
            brand = classes[cid] if cid < len(classes) else str(cid)
            detections.append(
                {
                    "brand_detected": brand,
                    "confidence": round(score, 4),
                    "bbox": [round(float(v), 2) for v in box.tolist()],
                    "class_id": cid,
                }
            )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return detections


@lru_cache(maxsize=2)
def _load_model(model_path: str):
    """Load a YOLO or ONNX model once per process."""
    try:
        from ultralytics import YOLO
        return YOLO(model_path)
    except (ImportError, Exception):
        return None
