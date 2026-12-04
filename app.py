"""SpoofZero — Full-Screen AI SOC Command Center (Streamlit)."""

from __future__ import annotations

import asyncio
import base64
import html
import io
import json
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import altair as alt
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

import backend as _backend_mod
from backend import (
    capture_url_screenshot,
    extract_scam_keywords,
    resolve_test_samples_path,
    run_multimodal_pipeline,
)
from modules.image_analyzer import load_class_names
from modules.url_analyzer import get_trusted_brand_domains

DEFAULT_API_URL = os.getenv("PHISHING_API_URL", "http://localhost:8000")

# Official 3-color palette:
# Sage Green (#ABB5A2), Deep Olive (#5E6855), Soft Cream (#F2EFEA)
PALETTE = {
    "sage": "#ABB5A2",
    "olive": "#5E6855",
    "cream": "#F2EFEA",
}

_CATEGORY_STYLES: dict[str, tuple[str, str, str]] = {
    "urgency": ("#FEE2E2", "#B91C1C", "Urgency"),
    "harvesting": ("#FFEDD5", "#C2410C", "Credential Harvesting"),
    "authority": ("#FEF3C7", "#92400E", "Authority Impersonation"),
}

_SIDEBAR_PAGES = (
    ("Dashboard", "📊"),
    ("Command Center", "🛡️"),
    ("Threat Intelligence", "🧠"),
    ("Scan History", "🕒"),
    ("Reports", "📄"),
    ("Deep Scan", "🔍"),
    ("Settings", "⚙️"),
)

_RISK_COLORS: dict[str, tuple[str, str, str]] = {
    "CRITICAL": ("#B91C1C", "#DC2626", "#FFFFFF"),
    "HIGH": ("#EA580C", "#FFEDD5", "#9A3412"),
    "MEDIUM": ("#D97706", "#FEF3C7", "#92400E"),
    "LOW": ("#2E7D32", "#DCFCE7", "#166534"),
}


def classify_alert_style(
    risk_level: str,
    overall_verdict: str,
    unverified_login_portal: bool = False,
    classification_label: Optional[str] = None,
) -> dict[str, str]:
    """Map fusion risk level and verdict to Green -> Amber -> Orange -> Crimson Red alert styling."""
    level = (risk_level or "").upper()
    verdict = (overall_verdict or "").upper()

    if level == "CRITICAL":
        title = classification_label or f"CRITICAL RISK — {verdict or 'PHISHING'} ({level})"
        return {
            "tone": "red",
            "title": title,
            "bg": "#FEF2F2",
            "border": "#DC2626",
            "text": "#991B1B",
        }
    if level == "HIGH" or verdict == "PHISHING":
        if classification_label:
            title = classification_label
        elif unverified_login_portal:
            title = f"HIGH RISK — Unverified Credential Harvesting Portal ({verdict or 'SUSPICIOUS'})"
        else:
            title = f"HIGH RISK — {verdict or 'PHISHING'} ({level or 'HIGH'})"
        return {
            "tone": "red",
            "title": title,
            "bg": "#FFF7ED",
            "border": "#EA580C",
            "text": "#9A3412",
        }
    if level == "MEDIUM" or verdict == "SUSPICIOUS":
        if classification_label:
            title = classification_label
        elif unverified_login_portal:
            title = f"SUSPICIOUS — Unverified Credential Harvesting Portal ({level or 'MEDIUM'})"
        else:
            title = f"SUSPICIOUS — {verdict or 'SUSPICIOUS'} ({level or 'MEDIUM'})"
        return {
            "tone": "yellow",
            "title": title,
            "bg": "#FFFBEB",
            "border": "#D97706",
            "text": "#92400E",
        }
    return {
        "tone": "green",
        "title": classification_label or f"SAFE — {verdict or 'BENIGN'} ({level or 'LOW'})",
        "bg": "#F0FDF4",
        "border": "#2E7D32",
        "text": "#166534",
    }


def draw_detections_on_image(
    image: Image.Image,
    detections: list[dict[str, Any]],
    domain_match: Optional[bool] = None,
) -> Image.Image:
    """Draw YOLOv8 bounding boxes and brand confidence labels onto a copy of the screenshot."""
    annotated = image.convert("RGB").copy()
    if not detections:
        return annotated

    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    line_width = max(3, min(annotated.size) // 180)

    if domain_match is False:
        box_color = "#DC2626"
        text_fill = "#FFFFFF"
    elif domain_match is True:
        box_color = "#2E7D32"
        text_fill = "#FFFFFF"
    else:
        box_color = "#D97706"
        text_fill = "#FFFFFF"

    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox]
        brand = det.get("brand_detected", "Brand")
        conf = det.get("confidence")
        label = f"{brand} ({conf:.0%})" if isinstance(conf, (int, float)) else str(brand)

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=line_width)

        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad = 4
        label_top = max(0.0, y1 - text_h - (2 * pad))
        draw.rectangle(
            [x1, label_top, x1 + text_w + (2 * pad), label_top + text_h + (2 * pad)],
            fill=box_color,
        )
        draw.text((x1 + pad, label_top + pad), label, fill=text_fill, font=font)

    return annotated


def render_highlighted_email_html(
    text: str,
    matched_keywords: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Render HTML-safe email text with highlighted social engineering keyword spans."""
    if not text or not text.strip():
        return "<em style='color:rgba(94, 104, 85, 0.72);'>No email text provided.</em>"

    spans = matched_keywords if matched_keywords is not None else extract_scam_keywords(text)
    if not spans:
        return f"<div style='white-space: pre-wrap; line-height: 1.65; color: #5E6855;'>{html.escape(text)}</div>"

    parts: list[str] = []
    cursor = 0
    for span in sorted(spans, key=lambda item: item["start"]):
        start = max(cursor, int(span["start"]))
        end = min(len(text), int(span["end"]))
        if start >= end:
            continue
        if start > cursor:
            parts.append(html.escape(text[cursor:start]))

        category = span.get("category", "urgency")
        bg_color, fg_color, label = _CATEGORY_STYLES.get(
            category, ("rgba(171, 181, 162, 0.42)", "#5E6855", "Suspicious")
        )
        segment = html.escape(text[start:end])
        parts.append(
            f"<mark title='{html.escape(label)}' "
            f"style='background-color: {bg_color}; color: {fg_color}; "
            f"padding: 2px 5px; border-radius: 5px; font-weight: 600;'>"
            f"{segment}</mark>"
        )
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return f"<div style='white-space: pre-wrap; line-height: 1.65; color: #5E6855;'>{''.join(parts)}</div>"


def _load_samples() -> list[dict[str, Any]]:
    samples_path = resolve_test_samples_path()
    if samples_path is None:
        return []
    try:
        return json.loads(samples_path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _local_system_integrity() -> dict[str, Any]:
    """Build local AI subsystem integrity summary without requiring backend v2 helpers."""
    backend_fn = getattr(_backend_mod, "get_system_integrity", None)
    if callable(backend_fn):
        return backend_fn()

    yolo_ready = Path("models/brand_logo_detector.int8.onnx").is_file()
    distilbert_onnx = Path("models/email_classifier_int8.onnx").is_file()
    distilbert_ready = distilbert_onnx or Path("models/distilbert_phishing").is_dir()

    ocr_status = "Missing"
    ocr_ready = False
    try:
        import rapidocr_onnxruntime  # noqa: F401
        ocr_ready = True
        ocr_status = "Ready (RapidOCR)"
    except Exception:
        try:
            import pytesseract  # noqa: F401
            ocr_ready = True
            ocr_status = "Ready (Tesseract)"
        except Exception:
            try:
                import easyocr  # noqa: F401
                ocr_ready = True
                ocr_status = "Ready (EasyOCR)"
            except Exception:
                pass

    ollama_online = False
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=0.4)
        ollama_online = resp.status_code == 200
    except Exception:
        ollama_online = False

    return {
        "fastapi_status": "Online",
        "yolov8_ready": yolo_ready,
        "yolov8_status": "Loaded (INT8 ONNX)" if yolo_ready else "Model File Missing",
        "distilbert_onnx_ready": distilbert_ready,
        "distilbert_status": "Loaded (INT8 ONNX)" if distilbert_onnx else ("Loaded" if distilbert_ready else "Heuristic Fallback Active"),
        "ocr_ready": ocr_ready,
        "ocr_status": ocr_status,
        "ollama_online": ollama_online,
        "ollama_status": "Connected (Ollama)" if ollama_online else "Expert Triage Fallback",
        "overall_system_status": "Operational" if yolo_ready else "Degraded",
    }


def _enrich_scan_result(result: dict[str, Any]) -> dict[str, Any]:
    """Ensure scan display metadata exists when connected to a minimal backend."""
    url_info = result.get("url_analysis") or {}
    ocr_info = result.get("ocr_analysis") or {}
    email_info = result.get("email_analysis") or {}
    risk_level = str(result.get("risk_level", "LOW")).upper()
    url_score = float(url_info.get("score", 0.0) or 0.0)
    urgency_score = float(result.get("urgency_score", 0.0) or 0.0)
    ocr_urgency = float(ocr_info.get("ocr_urgency_score", 0.0) or 0.0)
    is_spoofed = result.get("brand_verification_status") == "BRAND_SPOOFING_SUSPECTED" or result.get("domain_match") is False
    is_portal = bool(result.get("unverified_login_portal", False))

    if "threat_score" not in result:
        peak = max(int(round(url_score)), int(round(urgency_score * 100)), int(round(ocr_urgency * 100)))
        if risk_level == "CRITICAL":
            score = min(100, max(90 if is_spoofed else 85, peak))
        elif risk_level == "HIGH":
            score = min(89, max(75 if is_portal else 70, peak))
        elif risk_level == "MEDIUM":
            score = min(69, max(45, peak))
        else:
            score = min(34, max(0, int(round(max(url_score * 0.6, urgency_score * 40, ocr_urgency * 40)))))
        result["threat_score"] = score

    if not result.get("recommended_action"):
        if risk_level == "CRITICAL" or is_spoofed:
            result["recommended_action"] = "Block the destination domain, quarantine the message, and warn users not to enter credentials."
        elif risk_level == "HIGH":
            result["recommended_action"] = "Restrict access until domain ownership and login authenticity are verified out-of-band."
        elif risk_level == "MEDIUM":
            result["recommended_action"] = "Hold for analyst review before allowing credential submissions."
        else:
            result["recommended_action"] = "No immediate containment required; maintain standard security monitoring."

    records = st.session_state.setdefault("scan_history_records", [])
    if not result.get("scan_id"):
        result["scan_id"] = f"SCN-{len(records) + 1:04d}"
    if not result.get("scanned_at"):
        result["scanned_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if is_spoofed:
        dtype = "Brand Spoofing"
    elif is_portal:
        dtype = "Unverified Login Portal"
    elif ocr_info.get("risk_indicators"):
        dtype = "OCR Credential Phishing"
    elif email_info.get("is_phishing_text") or result.get("is_phishing_text"):
        dtype = "NLP Social Engineering"
    elif url_score >= 25:
        dtype = "Suspicious URL"
    else:
        dtype = "Verified / Clean"

    if not any(r.get("scan_id") == result["scan_id"] for r in records):
        records.insert(
            0,
            {
                "scan_id": result["scan_id"],
                "scanned_at": result["scanned_at"],
                "url": url_info.get("url") or "",
                "domain": url_info.get("registered_domain") or url_info.get("hostname") or "N/A",
                "claimed_brand": result.get("claimed_brand"),
                "detected_brand": result.get("brand_detected"),
                "detection_type": dtype,
                "threat_score": result["threat_score"],
                "risk_level": risk_level,
                "overall_verdict": result.get("overall_verdict", "BENIGN"),
                "classification_label": result.get("classification_label"),
                "scan_status": "Completed",
                "report": result,
            },
        )
    return result


def _get_scan_record(scan_id: str) -> Optional[dict[str, Any]]:
    backend_fn = getattr(_backend_mod, "get_scan_by_id", None)
    if callable(backend_fn):
        found = backend_fn(scan_id)
        if found:
            return found
    for rec in st.session_state.get("scan_history_records", []):
        if rec.get("scan_id") == scan_id:
            return rec.get("report") or rec
    return None


def _fetch_integrity(api_url: str, use_api: bool) -> tuple[dict[str, Any], bool]:
    """Fetch real backend & model integrity from FastAPI /health or locally."""
    if use_api:
        try:
            resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=0.8)
            if resp.status_code == 200:
                payload = resp.json()
                integrity = payload.get("integrity") or _local_system_integrity()
                integrity["fastapi_status"] = "Connected"
                return integrity, True
        except Exception:
            pass
    integrity = _local_system_integrity()
    integrity["fastapi_status"] = "Standalone Local Mode"
    return integrity, False


def _fetch_history(api_url: str, use_api: bool, search: str = "", limit: int = 200) -> list[dict[str, Any]]:
    """Load scan history from FastAPI /history, backend SQLite helper, or session history."""
    if use_api:
        try:
            resp = requests.get(
                f"{api_url.rstrip('/')}/history",
                params={"limit": limit, "search": search},
                timeout=1.5,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
    backend_fn = getattr(_backend_mod, "list_scan_history", None)
    if callable(backend_fn):
        return backend_fn(limit=limit, search=search)
    records = list(st.session_state.get("scan_history_records", []))
    q = search.strip().lower()
    if q:
        records = [
            r for r in records
            if q in str(r.get("scan_id", "")).lower()
            or q in str(r.get("url", "")).lower()
            or q in str(r.get("domain", "")).lower()
            or q in str(r.get("claimed_brand", "") or "").lower()
            or q in str(r.get("detected_brand", "") or "").lower()
        ]
    return records[:limit]


def _call_backend_or_local(
    *,
    api_url: str,
    use_api: bool,
    email_text: str,
    url: str,
    sender_email: str,
    claimed_brand: str,
    uploaded_file: Any,
    capture_screenshot: bool,
    confidence: float,
) -> tuple[dict[str, Any], str]:
    """Send analysis to FastAPI backend or fall back to local pipeline execution."""
    if use_api:
        endpoint = f"{api_url.rstrip('/')}/analyze"
        data = {
            "email_text": email_text,
            "url": url,
            "sender_email": sender_email,
            "claimed_brand": claimed_brand,
            "capture_screenshot": str(capture_screenshot).lower(),
            "confidence": str(confidence),
        }
        files = None
        if uploaded_file is not None:
            uploaded_file.seek(0)
            files = {
                "screenshot": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "image/png",
                )
            }
        try:
            response = requests.post(endpoint, data=data, files=files, timeout=30)
            if response.status_code == 200:
                return _enrich_scan_result(response.json()), f"FastAPI Backend ({endpoint})"
            raise RuntimeError(f"API error {response.status_code}: {response.text}")
        except requests.RequestException:
            pass

    temp_path: Optional[Path] = None
    captured_b64: Optional[str] = None
    capture_error: Optional[str] = None
    try:
        if uploaded_file is not None:
            suffix = Path(uploaded_file.name or "upload.png").suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_path = Path(tmp_file.name)
        elif capture_screenshot and url.strip():
            temp_path, capture_error = asyncio.run(capture_url_screenshot(url))
            if temp_path is not None and temp_path.is_file():
                captured_b64 = base64.b64encode(temp_path.read_bytes()).decode("ascii")

        result = run_multimodal_pipeline(
            email_text=email_text,
            url=url,
            sender_email=sender_email or None,
            claimed_brand=claimed_brand or None,
            image_path=temp_path,
            confidence=confidence,
            captured_screenshot_base64=captured_b64,
            capture_error=capture_error,
        )
        return _enrich_scan_result(result), "Standalone Local Pipeline"
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _inject_soc_theme() -> None:
    """Apply full-screen Sage Green (#ABB5A2), Deep Olive (#5E6855), and Soft Cream (#F2EFEA) theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
            background:
                radial-gradient(circle at 92% 8%, rgba(171, 181, 162, 0.22), transparent 36%),
                radial-gradient(circle at 18% 88%, rgba(171, 181, 162, 0.16), transparent 42%),
                #F2EFEA !important;
            color: #5E6855 !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
            overflow-x: hidden !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
        }
        [data-testid="stToolbar"], [data-testid="stDecoration"] {
            display: none !important;
        }
        .stMainBlockContainer, [data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            width: 100% !important;
            margin: 0 !important;
            padding: 1.35rem 2rem 2.25rem 2rem !important;
            min-height: 100vh !important;
            background: #F2EFEA !important;
        }
        /* Fixed Deep Forest Pine Green left sidebar with crisp white text and mint-emerald accents */
        section[data-testid="stSidebar"] {
            width: 268px !important;
            min-width: 268px !important;
            max-width: 268px !important;
            background: #15261D !important;
            border-right: 1px solid #2B4637 !important;
            box-shadow: 4px 0 24px rgba(21, 38, 29, 0.28) !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding: 1.15rem 0.95rem 1rem 0.95rem !important;
            background: #15261D !important;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div {
            color: #F8FAFC;
        }
        [data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        @media (max-width: 900px) {
            section[data-testid="stSidebar"] {
                width: 230px !important;
                min-width: 230px !important;
            }
            .stMainBlockContainer, [data-testid="stMainBlockContainer"] {
                padding: 0.9rem 1rem 1.5rem 1rem !important;
            }
        }
        h1, h2, h3, h4, p, span, label, div, li {
            color: #5E6855;
        }
        [data-testid="stCaptionContainer"] p {
            color: rgba(94, 104, 85, 0.78) !important;
        }
        .sz-card {
            background: #F2EFEA;
            border: 1px solid rgba(94, 104, 85, 0.24);
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 8px 22px rgba(94, 104, 85, 0.08), 0 2px 6px rgba(171, 181, 162, 0.18);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease;
            height: 100%;
        }
        .sz-card:hover {
            transform: translateY(-2px);
            border-color: #ABB5A2;
            box-shadow: 0 12px 28px rgba(171, 181, 162, 0.32);
        }
        .sz-kpi-label {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: rgba(94, 104, 85, 0.76);
            margin-bottom: 8px;
        }
        .sz-kpi-value {
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1.15;
            color: #5E6855;
            margin-bottom: 6px;
        }
        .sz-kpi-sub {
            font-size: 0.82rem;
            color: rgba(94, 104, 85, 0.78);
        }
        .sz-panel-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #5E6855;
            letter-spacing: 0.01em;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .sz-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .sz-row-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 9px 12px;
            margin-bottom: 8px;
            border-radius: 10px;
            background: rgba(171, 181, 162, 0.20);
            border: 1px solid rgba(94, 104, 85, 0.18);
            font-size: 0.85rem;
            transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.18s ease;
        }
        .sz-row-item:hover {
            border-color: #5E6855;
            background: rgba(171, 181, 162, 0.34);
        }
        .sz-dot {
            display: inline-block;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            margin-right: 8px;
        }
        .sz-sidebar-section {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #86A394 !important;
            margin: 12px 0 6px 4px;
        }
        .sz-status-box {
            background: #1A2E23;
            border: 1px solid #2B4637;
            border-radius: 12px;
            padding: 10px 12px;
            margin: 10px 0;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.18);
        }
        .sz-profile-box {
            background: #1A2E23;
            border: 1px solid #2B4637;
            border-radius: 12px;
            padding: 10px 12px;
            margin-bottom: 8px;
        }
        div.stButton > button, div.stDownloadButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            border: 1px solid #5E6855 !important;
            transition: all 0.18s ease !important;
        }
        /* Main-area primary buttons: Deep Olive with Soft Cream text */
        div.stButton > button[kind="primary"] {
            background: #5E6855 !important;
            border: 1px solid #5E6855 !important;
            color: #F2EFEA !important;
            box-shadow: 0 4px 14px rgba(94, 104, 85, 0.25) !important;
        }
        div.stButton > button[kind="primary"] p,
        div.stButton > button[kind="primary"] span {
            color: #F2EFEA !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #ABB5A2 !important;
            border-color: #5E6855 !important;
            color: #5E6855 !important;
            box-shadow: 0 6px 18px rgba(171, 181, 162, 0.36) !important;
        }
        div.stButton > button[kind="primary"]:hover p,
        div.stButton > button[kind="primary"]:hover span {
            color: #5E6855 !important;
        }
        /* Targeted override ONLY for New Deep Scan / Go to Deep Scan shortcut buttons */
        [class*="st-key-header_deep_scan"] button,
        [class*="st-key-empty_deep_scan"] button {
            background: #059669 !important;
            border: 1px solid #059669 !important;
            border-radius: 8px !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(5, 150, 105, 0.25) !important;
        }
        [class*="st-key-header_deep_scan"] button p,
        [class*="st-key-header_deep_scan"] button span,
        [class*="st-key-empty_deep_scan"] button p,
        [class*="st-key-empty_deep_scan"] button span {
            color: #FFFFFF !important;
        }
        [class*="st-key-header_deep_scan"] button:hover,
        [class*="st-key-empty_deep_scan"] button:hover {
            background: #047857 !important;
            border-color: #047857 !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 10px rgba(5, 150, 105, 0.35) !important;
        }
        [class*="st-key-header_deep_scan"] button:hover p,
        [class*="st-key-header_deep_scan"] button:hover span,
        [class*="st-key-empty_deep_scan"] button:hover p,
        [class*="st-key-empty_deep_scan"] button:hover span {
            color: #FFFFFF !important;
        }
        /* Main-area secondary & download buttons: Sage Green tint with Deep Olive text */
        div.stButton > button[kind="secondary"], div.stDownloadButton > button {
            background: rgba(171, 181, 162, 0.28) !important;
            border: 1px solid #ABB5A2 !important;
            color: #5E6855 !important;
        }
        div.stButton > button[kind="secondary"] p,
        div.stButton > button[kind="secondary"] span,
        div.stDownloadButton > button p,
        div.stDownloadButton > button span {
            color: #5E6855 !important;
        }
        div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {
            background: #ABB5A2 !important;
            border-color: #5E6855 !important;
            color: #5E6855 !important;
        }
        /* Sidebar buttons: Forest Pine (#15261D) base, Dark Pine (#1E3328) hover, Emerald-Pine (#21382C) active tab */
        section[data-testid="stSidebar"] div.stButton > button {
            justify-content: flex-start !important;
            padding: 0.52rem 0.85rem !important;
            font-size: 0.88rem !important;
            border-radius: 10px !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"],
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] {
            background: #21382C !important;
            border: 1px solid rgba(52, 211, 153, 0.25) !important;
            border-left: 3px solid #34D399 !important;
            color: #34D399 !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.18) !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] p,
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] span,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] p,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"] span {
            color: #34D399 !important;
            font-weight: 700 !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-primary"]:hover {
            background: #1E3328 !important;
            color: #34D399 !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"],
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] {
            background: transparent !important;
            border: 1px solid rgba(134, 163, 148, 0.22) !important;
            color: #F8FAFC !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] p,
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"] span,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] p,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"] span {
            color: #F8FAFC !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
            background: #1E3328 !important;
            border-color: #2B4637 !important;
            color: #F8FAFC !important;
        }
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover p,
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover span,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover p,
        section[data-testid="stSidebar"] div.stButton > button[data-testid="stBaseButton-secondary"]:hover span {
            color: #F8FAFC !important;
        }
        .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
            background-color: #F2EFEA !important;
            color: #5E6855 !important;
            -webkit-text-fill-color: #5E6855 !important;
            border: 1px solid rgba(94, 104, 85, 0.35) !important;
            border-radius: 10px !important;
        }
        .stTextInput input:disabled, .stTextArea textarea:disabled {
            background-color: #F2EFEA !important;
            color: #5E6855 !important;
            -webkit-text-fill-color: #5E6855 !important;
            opacity: 1 !important;
        }
        .stTextInput input::placeholder, .stTextArea textarea::placeholder {
            color: rgba(94, 104, 85, 0.58) !important;
        }
        .stTextInput input:focus, .stTextArea textarea:focus {
            border-color: #5E6855 !important;
            box-shadow: 0 0 0 1px #5E6855 !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #F2EFEA !important;
            border: 1.5px dashed #5E6855 !important;
            border-radius: 12px !important;
        }
        [data-testid="stExpander"] {
            background-color: #F2EFEA !important;
            border: 1px solid rgba(94, 104, 85, 0.25) !important;
            border-radius: 12px !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(94, 104, 85, 0.28) !important;
            border-radius: 14px !important;
            overflow: hidden !important;
            background: #F2EFEA !important;
        }
        [data-testid="stAlert"], [data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {
            background-color: rgba(171, 181, 162, 0.22) !important;
            border: 1px solid #5E6855 !important;
            border-radius: 12px !important;
            color: #5E6855 !important;
        }
        [data-testid="stAlert"] p, [data-testid="stAlert"] li, [data-testid="stAlert"] strong {
            color: #5E6855 !important;
        }
        [data-testid="stProgress"] > div > div > div > div {
            background-color: #5E6855 !important;
        }
        [data-testid="stProgress"] > div > div > div {
            background-color: rgba(171, 181, 162, 0.45) !important;
        }
        [data-baseweb="slider"] div[role="slider"] {
            background-color: #5E6855 !important;
            border-color: #5E6855 !important;
        }
        code {
            font-family: 'JetBrains Mono', monospace !important;
            background: rgba(171, 181, 162, 0.30) !important;
            color: #5E6855 !important;
            padding: 1px 6px !important;
            border-radius: 5px !important;
            border: 1px solid rgba(94, 104, 85, 0.22);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _shield_svg_html() -> str:
    return (
        "<div style='display:flex;align-items:center;gap:11px;padding:4px 2px 10px 2px;'>"
        "<div style='width:40px;height:40px;border-radius:12px;"
        "background:#1A2E23;border:1px solid #34D399;display:flex;"
        "align-items:center;justify-content:center;box-shadow:0 4px 14px rgba(52,211,153,0.22);'>"
        "<svg width='23' height='23' viewBox='0 0 24 24' fill='rgba(52,211,153,0.18)' stroke='#34D399' "
        "stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/>"
        "<path d='m9 12 2 2 4-4' fill='none' stroke='#34D399' stroke-width='2.3'/>"
        "</svg></div>"
        "<div>"
        "<div style='font-size:1.18rem;font-weight:800;letter-spacing:-0.02em;color:#F8FAFC;line-height:1.1;'>SpoofZero</div>"
        "<div style='font-size:0.68rem;font-weight:700;letter-spacing:0.13em;color:#86A394;'>AI SOC COMMAND</div>"
        "</div></div>"
    )


def _risk_pill_html(level: str, label: Optional[str] = None) -> str:
    upper = (level or "LOW").upper()
    fg, bg, text_color = _RISK_COLORS.get(upper, _RISK_COLORS["LOW"])
    shown = html.escape(label or upper)
    return (
        f"<span class='sz-pill' style='color:{text_color};background:{bg};"
        f"border:1px solid {fg};'>{shown}</span>"
    )


def _render_left_sidebar(integrity: dict[str, Any], api_online: bool) -> None:
    """Render the exclusive fixed left sidebar navigation, status, profile, and logout."""
    with st.sidebar:
        st.markdown(_shield_svg_html(), unsafe_allow_html=True)
        st.markdown("<div class='sz-sidebar-section'>Navigation</div>", unsafe_allow_html=True)

        active = st.session_state["active_page"]
        for page_name, icon in _SIDEBAR_PAGES:
            is_active = active == page_name
            if st.button(
                f"{icon}  {page_name}",
                key=f"sidebar_nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = page_name
                st.rerun()

        st.markdown("<div class='sz-sidebar-section'>System Telemetry</div>", unsafe_allow_html=True)
        sys_ok = integrity.get("overall_system_status") == "Operational"
        dot_color = "#10B981" if sys_ok else "#F59E0B"
        border_color = "#2B4637" if sys_ok else "#F59E0B"
        status_title = "SYSTEM ONLINE" if sys_ok else "DEGRADED MODE"
        api_note = "FastAPI Connected" if api_online else "Standalone Pipeline"
        st.markdown(
            f"<div class='sz-status-box' style='border-color:{border_color};'>"
            f"<div style='display:flex;align-items:center;justify-content:space-between;'>"
            f"<span style='font-size:0.78rem;font-weight:700;color:#F8FAFC;'>"
            f"<span class='sz-dot' style='background:{dot_color};'></span>{status_title}"
            f"</span>"
            f"<span style='font-size:0.7rem;color:#86A394;'>v1.0</span>"
            f"</div>"
            f"<div style='font-size:0.75rem;color:#F8FAFC;opacity:0.88;margin-top:4px;'>{html.escape(api_note)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='sz-sidebar-section'>Operator</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='sz-profile-box'>"
            "<div style='display:flex;align-items:center;gap:10px;'>"
            "<div style='width:34px;height:34px;border-radius:50%;background:#21382C;"
            "border:1px solid #34D399;display:flex;align-items:center;justify-content:center;"
            "font-weight:800;font-size:0.85rem;color:#34D399;'>SZ</div>"
            "<div>"
            "<div style='font-size:0.86rem;font-weight:700;color:#F8FAFC;'>SOC Analyst</div>"
            "<div style='font-size:0.72rem;color:#86A394;'>Tier-2 Threat Responder</div>"
            "</div></div></div>",
            unsafe_allow_html=True,
        )

        if st.button("🚪  Logout", key="sidebar_logout", type="secondary", use_container_width=True):
            st.session_state["logged_out"] = True
            for k in ("last_result", "last_mode", "last_email", "last_image_bytes", "selected_report_id"):
                st.session_state.pop(k, None)
            st.rerun()


def _render_page_header(title: str, subtitle: str, show_search: bool = False) -> None:
    """Render a compact editorial page header (without any navigation tabs) and optional search filter."""
    if show_search:
        h1_col, h2_col, h3_col = st.columns([2.6, 1.3, 0.9], vertical_alignment="center")
        with h1_col:
            st.markdown(
                f"<div style='font-size:1.5rem;font-weight:800;color:#5E6855;letter-spacing:-0.01em;'>{html.escape(title)}</div>"
                f"<div style='font-size:0.86rem;color:rgba(94,104,85,0.78);margin-bottom:10px;'>{html.escape(subtitle)}</div>",
                unsafe_allow_html=True,
            )
        with h2_col:
            st.text_input(
                "Search scans",
                key="global_search",
                label_visibility="collapsed",
                placeholder="Search scan ID, domain, or brand...",
            )
        with h3_col:
            if st.button(
                "🔍 New Deep Scan",
                key=f"header_deep_scan_{title}",
                type="primary",
                use_container_width=True,
                help="Switch to Deep Scan to analyze an email, URL, or webpage screenshot.",
            ):
                st.session_state["active_page"] = "Deep Scan"
                st.rerun()
    else:
        st.markdown(
            f"<div style='font-size:1.5rem;font-weight:800;color:#5E6855;letter-spacing:-0.01em;'>{html.escape(title)}</div>"
            f"<div style='font-size:0.86rem;color:rgba(94,104,85,0.78);margin-bottom:12px;'>{html.escape(subtitle)}</div>",
            unsafe_allow_html=True,
        )


def _compute_global_threat_status(scans: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Derive actual overall threat status from stored scan records."""
    if not scans:
        return "NO SCANS", "LOW", "Run a scan to establish threat posture"

    recent = scans[:10]
    levels = [str(item.get("risk_level", "LOW")).upper() for item in recent]
    if "CRITICAL" in levels:
        count = levels.count("CRITICAL")
        return "CRITICAL", "CRITICAL", f"{count} critical event(s) in last {len(recent)} scans"
    if "HIGH" in levels:
        count = levels.count("HIGH")
        return "ELEVATED", "HIGH", f"{count} high-risk threat(s) in last {len(recent)} scans"
    if "MEDIUM" in levels:
        count = levels.count("MEDIUM")
        return "GUARDED", "MEDIUM", f"{count} suspicious portal(s) flagged"
    return "NOMINAL", "LOW", f"All {len(recent)} recent scan(s) verified benign"


def _compute_period_delta(scans: list[dict[str, Any]]) -> str:
    """Compute scan volume change vs previous 24h window only if prior-window scans exist."""
    if not scans:
        return "No historical baseline yet"

    now = datetime.now()
    last_24h = 0
    prev_24h = 0
    for item in scans:
        raw_ts = item.get("scanned_at")
        if not raw_ts:
            continue
        try:
            dt = datetime.strptime(str(raw_ts), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        age = now - dt
        if age <= timedelta(hours=24):
            last_24h += 1
        elif age <= timedelta(hours=48):
            prev_24h += 1

    if prev_24h == 0:
        return f"{last_24h} scan(s) in current window"
    diff = last_24h - prev_24h
    sign = "+" if diff >= 0 else ""
    pct = (diff / prev_24h) * 100
    return f"{sign}{diff} ({sign}{pct:.0f}%) vs prior 24h"


def _render_dashboard_overview(
    *,
    api_url: str,
    use_api: bool,
    search_query: str,
    page_title: str,
    page_subtitle: str,
) -> None:
    """Render full-screen Soft Cream, Sage Green, and Deep Olive SOC Dashboard / Command Center."""
    _render_page_header(page_title, page_subtitle, show_search=True)

    all_scans = _fetch_history(api_url, use_api, search="", limit=300)
    filtered_scans = (
        _fetch_history(api_url, use_api, search=search_query, limit=300)
        if search_query.strip()
        else all_scans
    )
    integrity, api_online = _fetch_integrity(api_url, use_api)

    total_scans = len(all_scans)
    phishing_scans = sum(1 for s in all_scans if s.get("overall_verdict") == "PHISHING")
    critical_scans = sum(1 for s in all_scans if s.get("risk_level") == "CRITICAL")
    safe_scans = sum(1 for s in all_scans if s.get("overall_verdict") == "BENIGN")
    global_label, global_level, global_sub = _compute_global_threat_status(all_scans)
    delta_text = _compute_period_delta(all_scans)

    # TOP STATISTICS CARDS (4 Horizontal Cards)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-kpi-label'>Global Threat Level</div>"
            f"<div class='sz-kpi-value'>{html.escape(global_label)}</div>"
            f"<div>{_risk_pill_html(global_level, global_level)} "
            f"<span class='sz-kpi-sub' style='margin-left:6px;'>{html.escape(global_sub)}</span></div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-kpi-label'>Total Scans</div>"
            f"<div class='sz-kpi-value' style='color:#5E6855;'>{total_scans}</div>"
            f"<div class='sz-kpi-sub'>{html.escape(delta_text)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c3:
        threat_val_color = "#DC2626" if phishing_scans > 0 else "#5E6855"
        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-kpi-label'>Threats Detected</div>"
            f"<div class='sz-kpi-value' style='color:{threat_val_color};'>{phishing_scans}</div>"
            f"<div class='sz-kpi-sub'>{_risk_pill_html('CRITICAL' if critical_scans else 'HIGH', f'{critical_scans} Critical')}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c4:
        safe_pct = f"{(safe_scans / total_scans) * 100:.0f}% of total" if total_scans else "Awaiting scan data"
        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-kpi-label'>Safe Websites</div>"
            f"<div class='sz-kpi-value' style='color:#2E7D32;'>{safe_scans}</div>"
            f"<div>{_risk_pill_html('LOW', safe_pct)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # MAIN DASHBOARD GRID (3 Panels)
    p1, p2, p3 = st.columns([1.05, 1.5, 1.15])

    # PANEL 1: AI System Integrity
    with p1:
        overall_ok = integrity.get("overall_system_status") == "Operational"
        overall_pill = (
            "<span class='sz-pill' style='color:#5E6855;background:rgba(171,181,162,0.38);border:1px solid #ABB5A2;'>OPERATIONAL</span>"
            if overall_ok
            else "<span class='sz-pill' style='color:#F2EFEA;background:#5E6855;border:1px solid #5E6855;'>DEGRADED</span>"
        )
        rows = [
            ("FastAPI Backend", integrity["fastapi_status"], "#22C55E" if api_online else "#D97706"),
            ("YOLOv8 Logo Model", integrity["yolov8_status"], "#22C55E" if integrity["yolov8_ready"] else "#DC2626"),
            ("DistilBERT NLP", integrity["distilbert_status"], "#22C55E" if integrity["distilbert_onnx_ready"] else "#D97706"),
            ("OCR Engine", integrity["ocr_status"], "#22C55E" if integrity["ocr_ready"] else "#D97706"),
            ("Ollama AI Narrator", integrity["ollama_status"], "#22C55E" if integrity.get("ollama_online") else "#5E6855"),
        ]
        rows_html = "".join(
            f"<div class='sz-row-item'>"
            f"<span><span class='sz-dot' style='background:{dot};'></span>{html.escape(name)}</span>"
            f"<span style='color:#5E6855;font-weight:600;font-size:0.8rem;'>{html.escape(status)}</span>"
            f"</div>"
            for name, status, dot in rows
        )
        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-panel-title'><span>AI System Integrity</span>{overall_pill}</div>"
            f"{rows_html}"
            f"</div>",
            unsafe_allow_html=True,
        )

    # PANEL 2: Predictive Threat Analytics
    with p2:
        st.markdown(
            "<div class='sz-card' style='padding-bottom:10px;'>"
            "<div class='sz-panel-title'><span>Predictive Threat Analytics</span>"
            "<span class='sz-pill' style='color:#5E6855;background:rgba(171,181,162,0.34);border:1px solid #ABB5A2;'>TELEMETRY</span></div>",
            unsafe_allow_html=True,
        )
        if not all_scans:
            st.info("No scan history available yet. Run a scan via **Deep Scan** in the sidebar to chart Safe, Suspicious, and Phishing trends.")
        else:
            ordered = list(reversed(all_scans[:60]))
            chart_rows: list[dict[str, Any]] = []
            for idx, item in enumerate(ordered, start=1):
                verdict = item.get("overall_verdict", "BENIGN")
                category = "Phishing" if verdict == "PHISHING" else ("Suspicious" if verdict == "SUSPICIOUS" else "Safe")
                chart_rows.append(
                    {
                        "Scan": f"#{idx}",
                        "Category": category,
                        "Threat Score": int(item.get("threat_score", 0)),
                        "Domain": item.get("domain", ""),
                    }
                )
            df_chart = pd.DataFrame(chart_rows)
            bars = (
                alt.Chart(df_chart)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=16)
                .encode(
                    x=alt.X(
                        "Scan:N",
                        sort=list(df_chart["Scan"]),
                        title=None,
                        axis=alt.Axis(labelColor="#5E6855", ticks=False),
                    ),
                    y=alt.Y(
                        "Threat Score:Q",
                        scale=alt.Scale(domain=[0, 100]),
                        title="Threat Score",
                        axis=alt.Axis(
                            labelColor="#5E6855",
                            titleColor="#5E6855",
                            gridColor="rgba(94, 104, 85, 0.16)",
                        ),
                    ),
                    color=alt.Color(
                        "Category:N",
                        scale=alt.Scale(
                            domain=["Safe", "Suspicious", "Phishing"],
                            range=["#2E7D32", "#D97706", "#DC2626"],
                        ),
                        legend=alt.Legend(orient="top", labelColor="#5E6855", title=None),
                    ),
                    tooltip=["Scan", "Domain", "Category", "Threat Score"],
                )
            )
            trend = (
                alt.Chart(df_chart)
                .mark_line(
                    color="#5E6855",
                    strokeWidth=2,
                    point=alt.OverlayMarkDef(color="#5E6855", fill="#ABB5A2", size=48),
                )
                .encode(
                    x=alt.X("Scan:N", sort=list(df_chart["Scan"])),
                    y="Threat Score:Q",
                )
            )
            layered = (
                alt.layer(bars, trend)
                .properties(height=230, background="rgba(171, 181, 162, 0.12)")
                .configure_view(stroke="rgba(94, 104, 85, 0.18)", fill="rgba(171, 181, 162, 0.10)")
            )
            st.altair_chart(layered, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # PANEL 3: Live Threat Monitoring & Recent Events
    with p3:
        url_flag_count = sum(
            len(((s.get("report") or {}).get("url_analysis") or {}).get("indicators") or [])
            for s in all_scans
        )
        spoof_alerts = sum(
            1
            for s in all_scans
            if ((s.get("report") or {}).get("brand_verification_status") == "BRAND_SPOOFING_SUSPECTED")
            or ((s.get("report") or {}).get("domain_match") is False)
        )
        portal_alerts = sum(
            1 for s in all_scans if (s.get("report") or {}).get("unverified_login_portal")
        )

        event_rows = ""
        for ev in all_scans[:4]:
            ev_level = str(ev.get("risk_level", "LOW")).upper()
            ev_color = _RISK_COLORS.get(ev_level, _RISK_COLORS["LOW"])[0]
            event_rows += (
                f"<div class='sz-row-item'>"
                f"<div style='overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:65%;'>"
                f"<span class='sz-dot' style='background:{ev_color};'></span>"
                f"<strong>{html.escape(str(ev.get('domain', 'N/A')))}</strong>"
                f"<div style='font-size:0.74rem;color:rgba(94,104,85,0.78);margin-left:16px;'>"
                f"{html.escape(str(ev.get('detection_type', '')))} · {html.escape(str(ev.get('scanned_at', '')))}"
                f"</div></div>"
                f"{_risk_pill_html(ev_level)}"
                f"</div>"
            )
        if not event_rows:
            event_rows = "<div style='color:rgba(94,104,85,0.75);font-size:0.84rem;padding:12px 0;'>No threat events recorded yet.</div>"

        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-panel-title'><span>Live Threat Monitoring</span>"
            f"<span class='sz-pill' style='color:#5E6855;background:rgba(171,181,162,0.34);border:1px solid #ABB5A2;'>RECENT EVENTS</span></div>"
            f"<div class='sz-row-item'><span>URL Risk Indicators</span><strong style='color:#5E6855;'>{url_flag_count}</strong></div>"
            f"<div class='sz-row-item'><span>Brand Spoofing Alerts</span><strong style='color:#5E6855;'>{spoof_alerts}</strong></div>"
            f"<div class='sz-row-item'><span>Unverified Login Portals</span><strong style='color:#5E6855;'>{portal_alerts}</strong></div>"
            f"<div style='font-size:0.76rem;color:rgba(94,104,85,0.76);text-transform:uppercase;letter-spacing:0.06em;margin:10px 0 6px 0;font-weight:700;'>Recent Events</div>"
            f"{event_rows}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # CONNECTED ASSETS AND RECENT SCANS (Full-width Table)
    st.markdown(
        "<div class='sz-panel-title' style='margin-bottom:8px;'>"
        "<span>Connected Assets &amp; Recent Scans</span>"
        "<span class='sz-kpi-sub'>Real persisted analysis records</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    if not filtered_scans:
        st.info("No matching scan records found. Click **New Deep Scan** below (or **Deep Scan** in the sidebar) to analyze an email, URL, or screenshot.")
        if st.button("🔍 Go to Deep Scan", key=f"empty_deep_scan_{page_title}", type="primary"):
            st.session_state["active_page"] = "Deep Scan"
            st.rerun()
    else:
        table_rows = [
            {
                "Scan ID": item.get("scan_id", ""),
                "URL / Domain": item.get("domain") or item.get("url") or "N/A",
                "Claimed Brand": item.get("claimed_brand") or item.get("detected_brand") or "—",
                "Detection Type": item.get("detection_type", ""),
                "Threat Score": f"{item.get('threat_score', 0)} / 100",
                "Threat Level": item.get("risk_level", "LOW"),
                "Scan Status": item.get("scan_status", "Completed"),
            }
            for item in filtered_scans[:25]
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


def _render_analysis_result(result: dict[str, Any], raw_image_bytes: Optional[bytes], email_text: str) -> None:
    """Render the 7-card Analysis Result view after Threat Analysis."""
    vision = result.get("vision") or {}
    url_info = result.get("url_analysis") or {}
    email_info = result.get("email_analysis") or {}
    ocr_info = result.get("ocr_analysis") or {}
    brand_ver = result.get("brand_verification") or (url_info.get("brand_verification") or {})
    portal_info = result.get("login_portal_detection") or {}

    unverified_portal = bool(result.get("unverified_login_portal", False))
    threat_score = int(result.get("threat_score", 0))
    risk_level = str(result.get("risk_level", "LOW")).upper()
    recommended_action = result.get("recommended_action") or "Review detected indicators before proceeding."

    alert_style = classify_alert_style(
        risk_level,
        result.get("overall_verdict", ""),
        unverified_login_portal=unverified_portal,
        classification_label=result.get("classification_label"),
    )

    st.markdown(
        f"<div style='background:{alert_style['bg']};border:1px solid {alert_style['border']};"
        f"border-left:6px solid {alert_style['border']};border-radius:14px;padding:18px 22px;margin:12px 0 18px 0;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px;'>"
        f"<span style='font-size:1.15rem;font-weight:800;color:{alert_style['text']};'>{html.escape(alert_style['title'])}</span>"
        f"<span style='font-size:0.9rem;font-weight:700;color:{alert_style['text']};'>Threat Score: {threat_score} / 100 &nbsp;·&nbsp; Classification: {html.escape(risk_level)}</span>"
        f"</div>"
        f"<div style='font-size:0.98rem;line-height:1.6;color:{alert_style['text']};margin-bottom:10px;'>{html.escape(result.get('threat_summary', ''))}</div>"
        f"<div style='font-size:0.86rem;color:{alert_style['text']};'><strong>Recommended Action:</strong> {html.escape(recommended_action)}</div>"
        f"<div style='font-size:0.78rem;color:rgba(94,104,85,0.85);margin-top:8px;'>"
        f"Scan ID: <code>{html.escape(str(result.get('scan_id', 'Live')))}</code> &nbsp;|&nbsp; "
        f"AI Engine: <code>{html.escape(str(result.get('ai_engine', 'unknown')))}</code></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.subheader("1. Email Analysis")
        urgency_score = float(result.get("urgency_score", 0.0))
        st.progress(min(1.0, max(0.0, urgency_score)), text=f"NLP Urgency Score: {urgency_score:.2f} / 1.00")
        cues = email_info.get("detected_cues") or []
        latency = email_info.get("latency_ms")
        meta = []
        if latency is not None:
            meta.append(f"Latency: **{latency} ms**")
        if cues:
            meta.append("Cues: " + ", ".join(f"`{c}`" for c in sorted(cues)))
        if meta:
            st.markdown(" | ".join(meta))
        st.caption("Highlight Legend: Red = Urgency | Orange = Credential Harvesting | Amber = Authority Impersonation")
        highlighted_html = render_highlighted_email_html(email_text, email_info.get("matched_keywords"))
        st.markdown(
            f"<div style='border:1px solid rgba(94,104,85,0.24);border-radius:10px;padding:12px;background:#F2EFEA;'>{highlighted_html}</div>",
            unsafe_allow_html=True,
        )

    with r1_c2:
        st.subheader("2. URL Analysis")
        st.markdown(
            f"- **Hostname:** `{url_info.get('hostname') or 'N/A'}`\n"
            f"- **Registered Domain:** `{url_info.get('registered_domain') or 'N/A'}`\n"
            f"- **URL Risk Score:** `{url_info.get('score', 0)} / 100`\n"
            f"- **Auth URL Keywords:** `{', '.join(url_info.get('auth_keywords') or []) or 'None'}`"
        )
        indicators = url_info.get("indicators") or []
        if indicators:
            st.markdown("**Detected URL Indicators:**")
            for item in indicators:
                st.markdown(f"- {item}")

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.subheader("3. YOLOv8 Logo Detection")
        img_bytes = raw_image_bytes
        if img_bytes is None and vision.get("captured_screenshot_base64"):
            img_bytes = base64.b64decode(vision["captured_screenshot_base64"])
        if img_bytes is not None:
            pil_image = Image.open(io.BytesIO(img_bytes))
            detections = vision.get("detections") or []
            annotated = draw_detections_on_image(
                pil_image, detections, domain_match=result.get("domain_match")
            )
            st.image(
                annotated,
                caption=(
                    f"YOLOv8 Detections ({len(detections)} found)"
                    if detections
                    else "No popular logo detected above sensitivity threshold"
                ),
                use_container_width=True,
            )
            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True, hide_index=True)
            ocr_brands = vision.get("ocr_brand_mentions") or ocr_info.get("ocr_brand_mentions") or []
            ui_boxes = vision.get("ui_form_boxes_detected", ocr_info.get("ui_form_boxes_detected", 0))
            st.caption(
                f"OCR Brand Mentions: `{', '.join(ocr_brands) if ocr_brands else 'None'}` | "
                f"UI Form Boxes: `{ui_boxes}`"
            )
        else:
            st.info(vision.get("capture_error") or "No screenshot uploaded for this scan.")

    with r2_c2:
        st.subheader("4. OCR Text Extraction")
        ocr_label = ocr_info.get("ocr_result_label", "EMPTY")
        ocr_text = (ocr_info.get("extracted_text") or "").strip()
        ocr_risks = ocr_info.get("risk_indicators") or []
        detected_fields = ocr_info.get("detected_fields") or vision.get("detected_fields") or []
        detected_buttons = ocr_info.get("detected_buttons") or vision.get("detected_buttons") or []

        if not ocr_info.get("ocr_available") and img_bytes is not None:
            st.info("OCR engine is unavailable locally (install `rapidocr-onnxruntime` or Tesseract OCR to extract screenshot text).")
            if ocr_info.get("ocr_error"):
                st.caption(f"Details: {ocr_info['ocr_error']}")
        elif ocr_text:
            st.caption(f"Engine: `{ocr_info.get('ocr_engine', 'unknown')}` | Result: **{ocr_label}**")
            st.text_area("Extracted Screenshot Text", value=ocr_text, height=130, disabled=True, key=f"ocr_txt_{result.get('scan_id', 'live')}")
            st.markdown(
                f"- **Detected Input Fields:** `{', '.join(detected_fields) or 'None'}`\n"
                f"- **Detected Action Buttons:** `{', '.join(detected_buttons) or 'None'}`"
            )
            if ocr_risks:
                st.warning("**Detected OCR Risk Indicators:**\n" + "\n".join(f"- {r}" for r in ocr_risks))
            else:
                st.success("No suspicious urgency or credential phrases detected in OCR text.")
        else:
            st.info("No OCR text extracted from screenshot.")
            if detected_fields or detected_buttons:
                st.markdown(
                    f"- **Detected Input Fields:** `{', '.join(detected_fields) or 'None'}`\n"
                    f"- **Detected Action Buttons:** `{', '.join(detected_buttons) or 'None'}`"
                )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    r3_c1, r3_c2, r3_c3 = st.columns(3)
    with r3_c1:
        st.subheader("5. Claimed Brand Verification")
        bv_status = brand_ver.get("status", "NOT_PROVIDED")
        bv_brand = brand_ver.get("effective_brand") or "None"
        bv_domain = brand_ver.get("registered_domain") or url_info.get("registered_domain") or "N/A"
        bv_reason = brand_ver.get("reason") or "No claimed or detected brand provided."
        official = brand_ver.get("official_domains") or url_info.get("official_domains") or []

        if bv_status == "BRAND_SPOOFING_SUSPECTED":
            st.error(f"**CRITICAL / BRAND SPOOFING SUSPECTED**\n\n- **Brand:** {bv_brand}\n- **Domain:** `{bv_domain}`\n- **Reason:** {bv_reason}")
        elif bv_status == "VERIFIED":
            st.success(f"**VERIFIED OFFICIAL DOMAIN**\n\n- **Brand:** {bv_brand}\n- **Domain:** `{bv_domain}`\n- **Reason:** {bv_reason}")
        elif bv_status == "UNVERIFIED_BRAND":
            st.warning(f"**UNVERIFIED BRAND**\n\n- **Claimed Brand:** {bv_brand}\n- **Domain:** `{bv_domain}`\n- **Reason:** {bv_reason}")
        else:
            st.info(bv_reason)
        if official:
            st.caption(f"Official domains: `{', '.join(official)}`")

    with r3_c2:
        st.subheader("6. Unverified Login Portal Detection")
        portal_reasons = portal_info.get("reasons") or result.get("portal_reasons") or []
        portal_fields = portal_info.get("detected_fields") or ocr_info.get("detected_fields") or []
        portal_buttons = portal_info.get("detected_buttons") or ocr_info.get("detected_buttons") or []
        if portal_info.get("detected") or unverified_portal:
            portal_header = (
                portal_info.get("warning")
                or f"{result.get('risk_level', 'HIGH')} RISK / SUSPICIOUS: Unverified Credential Harvesting Portal"
            )
            st.warning(
                f"**{portal_header}**\n\n"
                "A login portal screenshot was submitted for an unverified domain."
            )
        else:
            st.success("No unverified credential-harvesting portal detected.")
        st.markdown(
            f"- **Screenshot Uploaded:** `{'Yes' if portal_info.get('has_screenshot', img_bytes is not None) else 'No'}`\n"
            f"- **Auth URL Terms:** `{', '.join(portal_info.get('auth_keywords') or []) or 'None'}`\n"
            f"- **Visual Login Cues:** `{', '.join(portal_info.get('login_cues_detected') or []) or 'None'}`\n"
            f"- **Detected Input Fields:** `{', '.join(portal_fields) or 'None'}`\n"
            f"- **Detected Action Buttons:** `{', '.join(portal_buttons) or 'None'}`"
        )
        if portal_reasons:
            st.markdown("**Detection Reasons:**\n" + "\n".join(f"- {reason}" for reason in portal_reasons))

    with r3_c3:
        st.subheader("7. Fusion Engine Assessment")
        verdict_str = str(result.get("overall_verdict", "BENIGN")).upper()
        st.markdown(
            f"<div style='background:{alert_style['bg']};border:1.5px solid {alert_style['border']};"
            f"border-left:5px solid {alert_style['border']};border-radius:12px;padding:14px 16px;margin-bottom:10px;"
            f"box-shadow:0 6px 18px rgba(94,104,85,0.10);'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:6px;flex-wrap:wrap;'>"
            f"<span style='font-size:0.78rem;font-weight:800;letter-spacing:0.06em;text-transform:uppercase;color:{alert_style['text']};'>Final Verdict</span>"
            f"{_risk_pill_html(risk_level, f'{verdict_str} · {risk_level}')}"
            f"</div>"
            f"<div style='font-size:1.55rem;font-weight:800;color:{alert_style['text']};line-height:1.15;margin-bottom:10px;'>"
            f"{threat_score} <span style='font-size:0.88rem;font-weight:600;opacity:0.82;'>/ 100 Threat Score</span>"
            f"</div>"
            f"<div style='font-size:0.85rem;color:{alert_style['text']};line-height:1.6;'>"
            f"<div><strong>Threat Classification:</strong> {html.escape(risk_level)}</div>"
            f"<div><strong>Overall Verdict:</strong> {html.escape(verdict_str)}</div>"
            f"<div><strong>AI Narrator:</strong> <code>{html.escape(str(result.get('ai_engine', 'unknown')))}</code></div>"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.info(f"**Recommended Action:** {recommended_action}")


def _render_threat_analysis_page(api_url: str, use_api: bool, capture_screenshot: bool) -> None:
    """Render the Deep Scan / Threat Analysis submission form and live 7-card Analysis Result."""
    _render_page_header(
        "Deep Scan — Multimodal Threat Analysis",
        "Inspect suspicious emails, URLs, claimed brands, and landing-page screenshots with YOLOv8, OCR, DistilBERT, and Fusion AI.",
    )

    samples = _load_samples()
    if samples:
        s_col1, s_col2 = st.columns([3, 1], vertical_alignment="bottom")
        sample_map = {s["scenario"]: s for s in samples}
        with s_col1:
            chosen = st.selectbox("Load Sample Scenario", list(sample_map.keys()), key="sample_select")
        with s_col2:
            if st.button("Load Sample", use_container_width=True):
                selected = sample_map[chosen]
                vis = selected.get("simulated_member1_vision") or {}
                st.session_state["email_input"] = selected.get("email_text", "")
                st.session_state["url_input"] = vis.get("target_url") or ""
                st.session_state["claimed_brand_input"] = vis.get("brand_detected") or ""
                st.session_state["sender_input"] = ""
                st.rerun()

    col_left, col_right = st.columns([3, 2])
    with col_left:
        email_text = st.text_area(
            "Email or Message Text",
            key="email_input",
            height=195,
            placeholder="Paste the suspicious email or message content here...",
        )
        sub1, sub2 = st.columns(2)
        with sub1:
            url = st.text_input(
                "Suspicious URL",
                key="url_input",
                placeholder="https://secure-paypal-login-example.com/auth",
            )
        with sub2:
            sender_email = st.text_input(
                "Sender Email (Optional)",
                key="sender_input",
                placeholder="security-alert@example.com",
            )

    with col_right:
        uploaded_file = st.file_uploader(
            "Upload Webpage Screenshot",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            key=f"uploader_{st.session_state['uploader_key']}",
            help="Drag and drop or browse a landing-page screenshot for YOLOv8 + OCR inspection.",
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded Screenshot Preview", use_container_width=True)

        claimed_brand = st.text_input(
            "Brand Claimed on Page",
            key="claimed_brand_input",
            placeholder="e.g. Google, Microsoft, PayPal, Bank of America, NexaPay",
            help="Optional brand name claimed by the webpage or email.",
        )

        confidence_pct = st.slider(
            "🎯 Logo Detection Sensitivity",
            min_value=5,
            max_value=95,
            value=25,
            step=5,
            format="%d%%",
            help="Minimum AI certainty required to detect a brand logo. Lower values catch small/blurry logos; higher values suppress false positives.",
        )
        confidence = round(confidence_pct / 100.0, 2)

        if confidence <= 0.15:
            st.markdown(
                "<div style='background:#FFFBEB;border:1px solid #D97706;border-left:4px solid #D97706;"
                "border-radius:8px;padding:7px 10px;font-size:0.79rem;color:#92400E;margin-bottom:6px;'>"
                "<strong>🔍 High Sensitivity (5%–15%):</strong> Catches small, faint, or cropped logos; may increase false matches on noisy pages."
                "</div>",
                unsafe_allow_html=True,
            )
        elif confidence >= 0.60:
            st.markdown(
                "<div style='background:#F0FDF4;border:1px solid #2E7D32;border-left:4px solid #2E7D32;"
                "border-radius:8px;padding:7px 10px;font-size:0.79rem;color:#166534;margin-bottom:6px;'>"
                "<strong>🛡️ Strict Mode (60%–95%):</strong> Only flags high-certainty official brand logos; minimizes false alarms."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='background:rgba(171,181,162,0.25);border:1px solid #5E6855;border-left:4px solid #5E6855;"
                "border-radius:8px;padding:7px 10px;font-size:0.79rem;color:#5E6855;margin-bottom:6px;'>"
                "<strong>⚖️ Balanced Mode (20%–55%, Recommended):</strong> Optimal default threshold balancing recall and precision."
                "</div>",
                unsafe_allow_html=True,
            )
        st.caption("Modes: **High Sensitivity** (≤15%) · **Balanced** (20%–55%) · **Strict** (≥60%)")

    def reset_inputs() -> None:
        st.session_state["email_input"] = ""
        st.session_state["url_input"] = ""
        st.session_state["sender_input"] = ""
        st.session_state["claimed_brand_input"] = ""
        st.session_state["uploader_key"] += 1
        st.session_state.pop("last_result", None)
        st.session_state.pop("last_mode", None)
        st.session_state.pop("last_email", None)
        st.session_state.pop("last_image_bytes", None)

    b1, b2 = st.columns([3, 1])
    with b1:
        analyze_clicked = st.button("Analyze Threat", type="primary", use_container_width=True)
    with b2:
        st.button("Clear", on_click=reset_inputs, use_container_width=True)

    if analyze_clicked:
        if not email_text.strip() and not url.strip() and uploaded_file is None:
            st.warning("Please enter email text, a URL, or upload a webpage screenshot to analyze.")
        else:
            with st.spinner("Running YOLOv8, OCR, DistilBERT, URL verification, and Fusion Engine..."):
                try:
                    result, mode = _call_backend_or_local(
                        api_url=api_url,
                        use_api=use_api,
                        email_text=email_text,
                        url=url,
                        sender_email=sender_email,
                        claimed_brand=claimed_brand,
                        uploaded_file=uploaded_file,
                        capture_screenshot=capture_screenshot,
                        confidence=confidence,
                    )
                    st.session_state["last_result"] = result
                    st.session_state["last_mode"] = mode
                    st.session_state["last_email"] = email_text
                    st.session_state["last_image_bytes"] = (
                        uploaded_file.getvalue() if uploaded_file is not None else None
                    )
                    st.session_state["selected_report_id"] = result.get("scan_id")
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

    result = st.session_state.get("last_result")
    if result:
        st.markdown("<hr style='border:none;border-top:1px solid rgba(94,104,85,0.22);margin:16px 0;'/>", unsafe_allow_html=True)
        st.caption(f"Execution source: {st.session_state.get('last_mode', 'Unknown')}")
        _render_analysis_result(
            result,
            st.session_state.get("last_image_bytes"),
            st.session_state.get("last_email", ""),
        )


def _render_threat_intelligence_page(api_url: str, use_api: bool) -> None:
    """Display monitored brands, trusted domain catalog, and observed threat statistics."""
    _render_page_header(
        "Threat Intelligence",
        "Trusted brand-domain catalog, monitored YOLOv8 logos, authentication patterns, and observed detections.",
    )

    trusted = get_trusted_brand_domains()
    yolo_brands = load_class_names()
    scans = _fetch_history(api_url, use_api, limit=300)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Trusted Brand-Domain Database")
        catalog_rows = [
            {
                "Brand": brand.title(),
                "Official Domains": ", ".join(domains),
                "YOLOv8 Visual Support": "Yes" if brand.casefold() in {b.casefold() for b in yolo_brands} else "OCR + Claimed Brand",
            }
            for brand, domains in sorted(trusted.items())
        ]
        st.dataframe(pd.DataFrame(catalog_rows), use_container_width=True, hide_index=True)

    with c2:
        st.subheader("Observed Threat Patterns (From Actual Scans)")
        if not scans:
            st.info("No scans recorded yet. Observed threat pattern breakdown will appear after running scans.")
        else:
            counts: dict[str, int] = {}
            for s in scans:
                dtype = str(s.get("detection_type", "Other"))
                counts[dtype] = counts.get(dtype, 0) + 1
            df_counts = pd.DataFrame(
                [{"Detection Type": k, "Count": v} for k, v in sorted(counts.items(), key=lambda x: -x[1])]
            )
            chart = (
                alt.Chart(df_counts)
                .mark_bar(cornerRadiusEnd=5, color="#5E6855")
                .encode(
                    x=alt.X(
                        "Count:Q",
                        axis=alt.Axis(labelColor="#5E6855", gridColor="rgba(94, 104, 85, 0.16)"),
                    ),
                    y=alt.Y("Detection Type:N", sort="-x", axis=alt.Axis(labelColor="#5E6855")),
                    tooltip=["Detection Type", "Count"],
                )
                .properties(height=220, background="rgba(171, 181, 162, 0.12)")
                .configure_view(stroke="rgba(94, 104, 85, 0.18)", fill="rgba(171, 181, 162, 0.10)")
            )
            st.altair_chart(chart, use_container_width=True)

        st.markdown("**Monitored Auth URL Keywords**")
        st.markdown("`/login`, `/secure`, `/verify`, `/update`, `/auth`, `signin`, `account`, `password`, `portal`")
        st.markdown("**Monitored OCR Phishing Indicators**")
        st.markdown(
            "`Verify your password`, `Account suspended`, `Urgent action required`, "
            "`Confirm your credentials`, `Update your account`, `Click here to verify`"
        )


def _render_scan_history_page(api_url: str, use_api: bool, search_query: str) -> None:
    """Display persisted Scan History with filter and inspect actions."""
    _render_page_header(
        "Scan History",
        "Audit log of persisted phishing, brand spoofing, and benign scan records.",
        show_search=True,
    )

    f1, f2 = st.columns([1.2, 2.8])
    with f1:
        level_filter = st.selectbox("Filter by Threat Level", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
    with f2:
        local_filter = st.text_input("Filter URL / Brand / Scan ID", value=search_query, key="history_filter_box")

    scans = _fetch_history(api_url, use_api, search=local_filter, limit=250)
    if level_filter != "ALL":
        scans = [s for s in scans if str(s.get("risk_level", "")).upper() == level_filter]

    if not scans:
        st.info("No stored scan records match your filter. Run a scan on the **Deep Scan** page to create persistent records.")
        return

    df_hist = pd.DataFrame(
        [
            {
                "Scan ID": item.get("scan_id", ""),
                "Date & Time": item.get("scanned_at", ""),
                "URL": item.get("url", ""),
                "Brand": item.get("claimed_brand") or item.get("detected_brand") or "—",
                "Threat Level": item.get("risk_level", "LOW"),
                "Threat Score": item.get("threat_score", 0),
                "Detection Result": item.get("classification_label") or item.get("overall_verdict", ""),
            }
            for item in scans
        ]
    )
    st.dataframe(df_hist, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    scan_ids = [item["scan_id"] for item in scans]
    sel_col, btn_col1, btn_col2 = st.columns([2.5, 1.2, 1.2], vertical_alignment="bottom")
    with sel_col:
        selected_id = st.selectbox("Select Scan to Inspect", scan_ids, key="history_inspect_select")
    with btn_col1:
        if st.button("Open in Deep Scan", use_container_width=True):
            record = _get_scan_record(selected_id)
            if record:
                st.session_state["last_result"] = record
                st.session_state["last_mode"] = "Persisted Scan History"
                st.session_state["last_image_bytes"] = None
                st.session_state["active_page"] = "Deep Scan"
                st.rerun()
    with btn_col2:
        if st.button("Open in Reports", type="primary", use_container_width=True):
            st.session_state["selected_report_id"] = selected_id
            st.session_state["active_page"] = "Reports"
            st.rerun()


def _format_markdown_report(report: dict[str, Any]) -> str:
    url_info = report.get("url_analysis") or {}
    ocr_info = report.get("ocr_analysis") or {}
    brand_ver = report.get("brand_verification") or {}
    email_info = report.get("email_analysis") or {}
    lines = [
        f"# SpoofZero Security Analysis Report ({report.get('scan_id', 'Live')})",
        "",
        f"- **Timestamp:** {report.get('scanned_at', 'N/A')}",
        f"- **Threat Classification:** {report.get('risk_level', 'LOW')}",
        f"- **Overall Verdict:** {report.get('overall_verdict', 'BENIGN')}",
        f"- **Classification Label:** {report.get('classification_label', '')}",
        f"- **Final Threat Score:** {report.get('threat_score', 0)} / 100",
        f"- **Target URL:** {url_info.get('url') or 'N/A'}",
        f"- **Registered Domain:** {url_info.get('registered_domain') or 'N/A'}",
        f"- **Claimed Brand:** {report.get('claimed_brand') or 'None'}",
        f"- **Detected Brand Logo:** {report.get('brand_detected') or 'None'}",
        f"- **Brand Verification:** {brand_ver.get('status', 'NOT_PROVIDED')} — {brand_ver.get('reason', '')}",
        f"- **Unverified Login Portal:** {report.get('unverified_login_portal', False)}",
        f"- **NLP Urgency Score:** {report.get('urgency_score', 0.0)}",
        "",
        "## Threat Explanation",
        report.get("threat_summary", ""),
        "",
        "## Recommended Security Action",
        report.get("recommended_action", ""),
        "",
        "## Detected Indicators",
        *(f"- URL: {i}" for i in (url_info.get("indicators") or [])),
        *(f"- Email NLP: {c}" for c in (email_info.get("detected_cues") or [])),
        *(f"- OCR: {r}" for r in (ocr_info.get("risk_indicators") or [])),
    ]
    return "\n".join(lines)


def _render_reports_page(api_url: str, use_api: bool) -> None:
    """View and download detailed scan reports."""
    _render_page_header(
        "Security Reports",
        "Review full multimodal forensic telemetry and export JSON or Markdown incident reports.",
    )

    scans = _fetch_history(api_url, use_api, limit=200)
    if not scans:
        st.info("No scan reports available yet. Run a scan in **Deep Scan** to generate downloadable reports.")
        return

    scan_options = {
        f"{s['scan_id']} — {s.get('domain', 'N/A')} ({s.get('risk_level', 'LOW')})": s
        for s in scans
    }
    default_idx = 0
    wanted_id = st.session_state.get("selected_report_id")
    if wanted_id:
        for idx, s in enumerate(scans):
            if s.get("scan_id") == wanted_id:
                default_idx = idx
                break

    chosen_label = st.selectbox("Choose Scan Report", list(scan_options.keys()), index=default_idx)
    chosen_record = scan_options[chosen_label]
    report = chosen_record.get("report") or _get_scan_record(chosen_record["scan_id"]) or chosen_record

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download JSON Report",
            data=json.dumps(report, indent=2),
            file_name=f"{report.get('scan_id', 'spoofzero_report')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        md_text = _format_markdown_report(report)
        st.download_button(
            "Download Markdown Report",
            data=md_text,
            file_name=f"{report.get('scan_id', 'spoofzero_report')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    _render_analysis_result(report, None, "")


def _render_settings_page(integrity: dict[str, Any], api_online: bool) -> None:
    """Render backend connection, capture, and system health settings."""
    _render_page_header(
        "Settings & System Connectivity",
        "Configure FastAPI backend connectivity, headless capture options, and inspect AI module status.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Backend & Capture Configuration")
        st.checkbox("Use FastAPI Backend (with automatic local fallback)", key="use_api_setting")
        st.text_input("FastAPI Base URL", key="api_url_setting")
        st.checkbox("Auto-capture URL screenshot via Playwright if none uploaded", key="capture_setting")
        st.caption(
            f"Current Connection: **{'Connected to FastAPI' if api_online else 'Standalone Local Pipeline'}**"
        )

    with c2:
        st.subheader("Live AI Subsystem Status")
        st.markdown(
            f"- **FastAPI Backend:** `{integrity.get('fastapi_status', 'Unknown')}`\n"
            f"- **YOLOv8 Logo Model:** `{integrity.get('yolov8_status', 'Unknown')}`\n"
            f"- **DistilBERT NLP Model:** `{integrity.get('distilbert_status', 'Unknown')}`\n"
            f"- **OCR Engine:** `{integrity.get('ocr_status', 'Unknown')}`\n"
            f"- **Ollama SLM:** `{integrity.get('ollama_status', 'Unknown')}`\n"
            f"- **Overall System Status:** `{integrity.get('overall_system_status', 'Unknown')}`"
        )


def _render_logged_out_view() -> None:
    """Render a clean Soft Cream & Deep Olive SOC sign-in screen when the analyst logs out."""
    st.markdown("<div style='height:12vh;'></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1.2, 1.6, 1.2])
    with mid:
        st.markdown(
            "<div class='sz-card' style='text-align:center;padding:28px 24px;'>"
            "<div style='font-size:1.45rem;font-weight:800;color:#5E6855;margin-bottom:8px;'>SpoofZero SOC Session Ended</div>"
            "<div style='font-size:0.9rem;color:rgba(94,104,85,0.78);margin-bottom:14px;'>"
            "You have signed out of the AI SOC Command Center. Persisted scan history remains stored locally."
            "</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign In to SOC Command Center", key="relogin_btn", type="primary", use_container_width=True):
            st.session_state["logged_out"] = False
            st.session_state["active_page"] = "Dashboard"
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="SpoofZero — AI SOC Command Center",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_soc_theme()

    defaults: dict[str, Any] = {
        "active_page": "Dashboard",
        "logged_out": False,
        "global_search": "",
        "email_input": "",
        "url_input": "",
        "sender_input": "",
        "claimed_brand_input": "",
        "uploader_key": 0,
        "use_api_setting": True,
        "api_url_setting": DEFAULT_API_URL,
        "capture_setting": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state.get("logged_out"):
        _render_logged_out_view()
        return

    api_url = st.session_state["api_url_setting"]
    use_api = st.session_state["use_api_setting"]
    capture_screenshot = st.session_state["capture_setting"]
    integrity, api_online = _fetch_integrity(api_url, use_api)

    _render_left_sidebar(integrity, api_online)

    active_page = st.session_state["active_page"]
    search_query = st.session_state.get("global_search", "")

    if active_page == "Dashboard":
        _render_dashboard_overview(
            api_url=api_url,
            use_api=use_api,
            search_query=search_query,
            page_title="Security Operations Dashboard",
            page_subtitle="Real-time threat posture, AI model integrity, predictive analytics, and scan telemetry.",
        )
    elif active_page == "Command Center":
        _render_dashboard_overview(
            api_url=api_url,
            use_api=use_api,
            search_query=search_query,
            page_title="SpoofZero Command Center",
            page_subtitle="Multimodal phishing defense overview, live threat monitoring, and connected asset scans.",
        )
    elif active_page == "Deep Scan":
        _render_threat_analysis_page(
            api_url=api_url,
            use_api=use_api,
            capture_screenshot=capture_screenshot,
        )
    elif active_page == "Threat Intelligence":
        _render_threat_intelligence_page(api_url=api_url, use_api=use_api)
    elif active_page == "Scan History":
        _render_scan_history_page(api_url=api_url, use_api=use_api, search_query=search_query)
    elif active_page == "Reports":
        _render_reports_page(api_url=api_url, use_api=use_api)
    elif active_page == "Settings":
        _render_settings_page(integrity=integrity, api_online=api_online)



if __name__ == "__main__":
    main()
