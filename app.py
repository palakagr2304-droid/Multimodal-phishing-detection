"""SpoofZero — SentinelX-Inspired Multimodal AI Cybersecurity Command Center (Streamlit)."""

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

from backend import (
    capture_url_screenshot,
    extract_scam_keywords,
    get_scan_by_id,
    get_system_integrity,
    list_scan_history,
    resolve_test_samples_path,
    run_multimodal_pipeline,
)
from modules.image_analyzer import load_class_names
from modules.url_analyzer import get_trusted_brand_domains

DEFAULT_API_URL = os.getenv("PHISHING_API_URL", "http://localhost:8000")

_CATEGORY_STYLES: dict[str, tuple[str, str, str]] = {
    "urgency": ("#451a24", "#fca5a5", "Urgency"),
    "harvesting": ("#452315", "#fdba74", "Credential Harvesting"),
    "authority": ("#311a47", "#d8b4fe", "Authority Impersonation"),
}

_NAV_PAGES = (
    "Command Center",
    "Threat Analysis",
    "Threat Intelligence",
    "Scan History",
    "Reports",
)

_RISK_COLORS: dict[str, tuple[str, str, str]] = {
    "CRITICAL": ("#ef4444", "rgba(239, 68, 68, 0.14)", "#fca5a5"),
    "HIGH": ("#f97316", "rgba(249, 115, 22, 0.14)", "#fdba74"),
    "MEDIUM": ("#f59e0b", "rgba(245, 158, 11, 0.14)", "#fcd34d"),
    "LOW": ("#10b981", "rgba(16, 185, 129, 0.14)", "#6ee7b7"),
}


def classify_alert_style(
    risk_level: str,
    overall_verdict: str,
    unverified_login_portal: bool = False,
    classification_label: Optional[str] = None,
) -> dict[str, str]:
    """Map fusion risk level and verdict to Red (High Risk), Yellow (Suspicious), or Green (Safe)."""
    level = (risk_level or "").upper()
    verdict = (overall_verdict or "").upper()

    if level in {"CRITICAL", "HIGH"} or verdict == "PHISHING":
        if classification_label:
            title = classification_label
        elif unverified_login_portal:
            title = f"HIGH RISK — Unverified Credential Harvesting Portal ({verdict or 'SUSPICIOUS'})"
        else:
            title = f"HIGH RISK — {verdict or 'PHISHING'} ({level or 'HIGH'})"
        return {
            "tone": "red",
            "title": title,
            "bg": "rgba(239, 68, 68, 0.12)",
            "border": "#ef4444",
            "text": "#fecaca",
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
            "bg": "rgba(245, 158, 11, 0.12)",
            "border": "#f59e0b",
            "text": "#fde68a",
        }
    return {
        "tone": "green",
        "title": classification_label or f"SAFE — {verdict or 'BENIGN'} ({level or 'LOW'})",
        "bg": "rgba(16, 185, 129, 0.12)",
        "border": "#10b981",
        "text": "#a7f3d0",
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
        box_color = "#ef4444"
    elif domain_match is True:
        box_color = "#10b981"
    else:
        box_color = "#f97316"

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
        draw.text((x1 + pad, label_top + pad), label, fill="#ffffff", font=font)

    return annotated


def render_highlighted_email_html(
    text: str,
    matched_keywords: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Render HTML-safe email text with highlighted social engineering keyword spans."""
    if not text or not text.strip():
        return "<em style='color:#94a3b8;'>No email text provided.</em>"

    spans = matched_keywords if matched_keywords is not None else extract_scam_keywords(text)
    if not spans:
        return f"<div style='white-space: pre-wrap; line-height: 1.65; color: #e2e8f0;'>{html.escape(text)}</div>"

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
            category, ("#451a24", "#fca5a5", "Suspicious")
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

    return f"<div style='white-space: pre-wrap; line-height: 1.65; color: #e2e8f0;'>{''.join(parts)}</div>"


def _load_samples() -> list[dict[str, Any]]:
    samples_path = resolve_test_samples_path()
    if samples_path is None:
        return []
    try:
        return json.loads(samples_path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _fetch_integrity(api_url: str, use_api: bool) -> tuple[dict[str, Any], bool]:
    """Fetch real backend & model integrity from FastAPI /health or locally."""
    if use_api:
        try:
            resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=0.8)
            if resp.status_code == 200:
                payload = resp.json()
                integrity = payload.get("integrity") or get_system_integrity()
                integrity["fastapi_status"] = "Connected"
                return integrity, True
        except Exception:
            pass
    integrity = get_system_integrity()
    integrity["fastapi_status"] = "Standalone Local Mode"
    return integrity, False


def _fetch_history(api_url: str, use_api: bool, search: str = "", limit: int = 200) -> list[dict[str, Any]]:
    """Load persisted scan history from FastAPI /history or local SQLite fallback."""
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
    return list_scan_history(limit=limit, search=search)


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
                return response.json(), f"FastAPI Backend ({endpoint})"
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
        return result, "Standalone Local Pipeline"
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def _inject_sentinel_theme() -> None:
    """Apply SentinelX-inspired dark SOC Command Center styling over a very light blue canvas."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [data-testid="stAppViewContainer"] {
            background: linear-gradient(145deg, #e8f1fc 0%, #dbeafe 55%, #e6f4fb 100%) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0.4rem !important;
        }
        .stMainBlockContainer, [data-testid="stMainBlockContainer"] {
            max-width: 1380px !important;
            margin: 1.1rem auto 2rem auto !important;
            padding: 1.5rem 2rem 2.2rem 2rem !important;
            background: radial-gradient(circle at top right, rgba(34, 211, 238, 0.08), transparent 36%),
                        radial-gradient(circle at top left, rgba(59, 130, 246, 0.09), transparent 42%),
                        #0b1120 !important;
            border-radius: 22px !important;
            border: 1px solid #1e293b !important;
            box-shadow: 0 24px 60px rgba(15, 23, 42, 0.22) !important;
            color: #e2e8f0 !important;
        }
        h1, h2, h3, h4, p, span, label, div {
            color: #e2e8f0;
        }
        [data-testid="stCaptionContainer"] p {
            color: #94a3b8 !important;
        }
        .sz-card {
            background: linear-gradient(180deg, #131c31 0%, #0f172a 100%);
            border: 1px solid #1e2d4a;
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
            transition: border-color 0.2s ease, transform 0.2s ease;
            height: 100%;
        }
        .sz-card:hover {
            border-color: #2c436e;
        }
        .sz-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #94a3b8;
            margin-bottom: 8px;
        }
        .sz-kpi-value {
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1.15;
            color: #f8fafc;
            margin-bottom: 6px;
        }
        .sz-kpi-sub {
            font-size: 0.82rem;
            color: #94a3b8;
        }
        .sz-panel-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #f1f5f9;
            letter-spacing: 0.01em;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .sz-pill {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .sz-row-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 9px 12px;
            margin-bottom: 8px;
            border-radius: 10px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid #1e293b;
            font-size: 0.86rem;
        }
        .sz-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 8px;
        }
        div.stButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            border: 1px solid #243554 !important;
            transition: all 0.15s ease !important;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2563eb 0%, #0891b2 100%) !important;
            border: 1px solid #38bdf8 !important;
            color: #ffffff !important;
            box-shadow: 0 4px 16px rgba(37, 99, 235, 0.35) !important;
        }
        div.stButton > button[kind="secondary"] {
            background: #131c31 !important;
            color: #cbd5e1 !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #38bdf8 !important;
            color: #ffffff !important;
        }
        .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
            background-color: #0f172a !important;
            color: #f1f5f9 !important;
            border: 1px solid #243554 !important;
            border-radius: 10px !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #0f172a !important;
            border: 1px dashed #3b82f6 !important;
            border-radius: 12px !important;
        }
        [data-testid="stExpander"] {
            background-color: #111a2e !important;
            border: 1px solid #1e2d4a !important;
            border-radius: 12px !important;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #1e2d4a !important;
            border-radius: 12px !important;
            overflow: hidden !important;
        }
        code {
            font-family: 'JetBrains Mono', monospace !important;
            background: rgba(59, 130, 246, 0.14) !important;
            color: #67e8f9 !important;
            padding: 1px 5px !important;
            border-radius: 4px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _shield_svg_html() -> str:
    return (
        "<div style='display:flex;align-items:center;gap:10px;padding:2px 0;'>"
        "<div style='width:38px;height:38px;border-radius:11px;"
        "background:linear-gradient(135deg,#2563eb,#06b6d4);display:flex;"
        "align-items:center;justify-content:center;box-shadow:0 0 18px rgba(34,211,238,0.35);'>"
        "<svg width='22' height='22' viewBox='0 0 24 24' fill='none' stroke='white' "
        "stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/>"
        "<path d='m9 12 2 2 4-4'/>"
        "</svg></div>"
        "<div>"
        "<div style='font-size:1.15rem;font-weight:800;letter-spacing:-0.02em;color:#f8fafc;line-height:1.1;'>SpoofZero</div>"
        "<div style='font-size:0.68rem;font-weight:700;letter-spacing:0.12em;color:#22d3ee;'>AI SOC COMMAND</div>"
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


def _render_top_navbar(api_online: bool) -> None:
    """Render SentinelX-style horizontal top navigation bar."""
    brand_col, nav_col, right_col = st.columns([1.8, 4.7, 3.0], vertical_alignment="center")

    with brand_col:
        st.markdown(_shield_svg_html(), unsafe_allow_html=True)

    with nav_col:
        nav_cols = st.columns(len(_NAV_PAGES))
        active = st.session_state["active_page"]
        for idx, page_name in enumerate(_NAV_PAGES):
            with nav_cols[idx]:
                if st.button(
                    page_name,
                    key=f"nav_{page_name}",
                    type="primary" if active == page_name else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["active_page"] = page_name
                    st.rerun()

    with right_col:
        r1, r2, r3 = st.columns([2.2, 1.4, 0.9], vertical_alignment="center")
        with r1:
            st.text_input(
                "Search",
                key="global_search",
                label_visibility="collapsed",
                placeholder="Search domain, brand, ID...",
            )
        with r2:
            if st.button("Deep Scan", key="top_deep_scan", type="primary", use_container_width=True):
                st.session_state["active_page"] = "Threat Analysis"
                st.rerun()
        with r3:
            with st.popover("SOC", use_container_width=True):
                st.markdown("**Analyst Session**")
                st.caption(
                    f"Backend: {'Connected' if api_online else 'Standalone Local'}"
                )
                st.checkbox("Use FastAPI Backend", key="use_api_setting")
                st.text_input("FastAPI Base URL", key="api_url_setting")
                st.checkbox("Auto-capture URL screenshot", key="capture_setting")

    st.markdown(
        "<hr style='border:none;border-top:1px solid #1e293b;margin:10px 0 18px 0;'/>",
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


def _render_command_center(
    *,
    api_url: str,
    use_api: bool,
    search_query: str,
) -> None:
    """Render SentinelX-inspired SOC Command Center overview using actual application data."""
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

    # 3. TOP STATISTICS CARDS (4 Horizontal Cards)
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
            f"<div class='sz-kpi-value' style='color:#38bdf8;'>{total_scans}</div>"
            f"<div class='sz-kpi-sub'>{html.escape(delta_text)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-kpi-label'>Threats Detected</div>"
            f"<div class='sz-kpi-value' style='color:#ef4444;'>{phishing_scans}</div>"
            f"<div class='sz-kpi-sub'>{critical_scans} Critical spoofing / phishing threat(s)</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with c4:
        safe_pct = f"{(safe_scans / total_scans) * 100:.0f}% of total" if total_scans else "Awaiting scan data"
        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-kpi-label'>Safe Websites</div>"
            f"<div class='sz-kpi-value' style='color:#10b981;'>{safe_scans}</div>"
            f"<div class='sz-kpi-sub'>{html.escape(safe_pct)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # 4. MAIN DASHBOARD GRID (3 Panels)
    p1, p2, p3 = st.columns([1.05, 1.5, 1.15])

    # PANEL 1: AI System Integrity
    with p1:
        overall_ok = integrity.get("overall_system_status") == "Operational"
        overall_pill = (
            "<span class='sz-pill' style='color:#6ee7b7;background:rgba(16,185,129,0.14);border:1px solid #10b981;'>OPERATIONAL</span>"
            if overall_ok
            else "<span class='sz-pill' style='color:#fcd34d;background:rgba(245,158,11,0.14);border:1px solid #f59e0b;'>DEGRADED</span>"
        )
        rows = [
            ("FastAPI Backend", integrity["fastapi_status"], "#10b981" if api_online else "#38bdf8"),
            ("YOLOv8 Logo Model", integrity["yolov8_status"], "#10b981" if integrity["yolov8_ready"] else "#f59e0b"),
            ("DistilBERT NLP", integrity["distilbert_status"], "#10b981" if integrity["distilbert_onnx_ready"] else "#a855f7"),
            ("OCR Engine", integrity["ocr_status"], "#10b981" if integrity["ocr_ready"] else "#f59e0b"),
            ("Ollama AI Narrator", integrity["ollama_status"], "#a855f7"),
        ]
        rows_html = "".join(
            f"<div class='sz-row-item'>"
            f"<span><span class='sz-dot' style='background:{dot};box-shadow:0 0 8px {dot};'></span>{html.escape(name)}</span>"
            f"<span style='color:#cbd5e1;font-weight:600;font-size:0.8rem;'>{html.escape(status)}</span>"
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
            "<span class='sz-pill' style='color:#67e8f9;background:rgba(6,182,212,0.14);border:1px solid #06b6d4;'>TELEMETRY</span></div>",
            unsafe_allow_html=True,
        )
        if not all_scans:
            st.info("No scan history available yet. Run an analysis in **Threat Analysis** to chart real Safe, Suspicious, and Phishing trends.")
        else:
            ordered = list(reversed(all_scans[:60]))
            chart_rows: list[dict[str, Any]] = []
            for idx, item in enumerate(ordered, start=1):
                verdict = item.get("overall_verdict", "BENIGN")
                category = "Phishing" if verdict == "PHISHING" else ("Suspicious" if verdict == "SUSPICIOUS" else "Safe")
                chart_rows.append(
                    {
                        "Scan": f"#{idx}",
                        "Order": idx,
                        "Category": category,
                        "Threat Score": int(item.get("threat_score", 0)),
                        "Domain": item.get("domain", ""),
                    }
                )
            df_chart = pd.DataFrame(chart_rows)
            bars = (
                alt.Chart(df_chart)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=16)
                .encode(
                    x=alt.X("Scan:N", sort=list(df_chart["Scan"]), title=None, axis=alt.Axis(labelColor="#94a3b8", ticks=False)),
                    y=alt.Y("Threat Score:Q", scale=alt.Scale(domain=[0, 100]), title="Threat Score", axis=alt.Axis(labelColor="#94a3b8", titleColor="#94a3b8", gridColor="#1e293b")),
                    color=alt.Color(
                        "Category:N",
                        scale=alt.Scale(
                            domain=["Safe", "Suspicious", "Phishing"],
                            range=["#10b981", "#f59e0b", "#ef4444"],
                        ),
                        legend=alt.Legend(orient="top", labelColor="#cbd5e1", title=None),
                    ),
                    tooltip=["Scan", "Domain", "Category", "Threat Score"],
                )
            )
            trend = (
                alt.Chart(df_chart)
                .mark_line(color="#22d3ee", strokeWidth=2, point=True)
                .encode(
                    x=alt.X("Scan:N", sort=list(df_chart["Scan"])),
                    y="Threat Score:Q",
                )
            )
            layered = (
                alt.layer(bars, trend)
                .properties(height=230, background="transparent")
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(layered, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # PANEL 3: Live Threat Monitoring (real analysis events)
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
                f"<div style='font-size:0.74rem;color:#94a3b8;margin-left:16px;'>"
                f"{html.escape(str(ev.get('detection_type', '')))} · {html.escape(str(ev.get('scanned_at', '')))}"
                f"</div></div>"
                f"{_risk_pill_html(ev_level)}"
                f"</div>"
            )
        if not event_rows:
            event_rows = "<div style='color:#94a3b8;font-size:0.84rem;padding:12px 0;'>No threat events recorded yet.</div>"

        st.markdown(
            f"<div class='sz-card'>"
            f"<div class='sz-panel-title'><span>Live Threat Monitoring</span>"
            f"<span class='sz-pill' style='color:#d8b4fe;background:rgba(168,85,247,0.14);border:1px solid #a855f7;'>EVENT LOG</span></div>"
            f"<div class='sz-row-item'><span>URL Risk Indicators</span><strong style='color:#38bdf8;'>{url_flag_count}</strong></div>"
            f"<div class='sz-row-item'><span>Brand Spoofing Alerts</span><strong style='color:#ef4444;'>{spoof_alerts}</strong></div>"
            f"<div class='sz-row-item'><span>Unverified Login Portals</span><strong style='color:#f59e0b;'>{portal_alerts}</strong></div>"
            f"<div style='font-size:0.76rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.06em;margin:10px 0 6px 0;'>Recent Events</div>"
            f"{event_rows}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # 5. CONNECTED ASSETS AND RECENT SCANS (Full-width Table)
    st.markdown(
        "<div class='sz-panel-title' style='margin-bottom:8px;'>"
        "<span>Connected Assets &amp; Recent Scans</span>"
        "<span class='sz-kpi-sub'>Real persisted analysis records</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    if not filtered_scans:
        st.info("No matching scan records found. Use **Threat Analysis** or **Deep Scan** to analyze an email, URL, or screenshot.")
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

    # Executive Summary Banner
    st.markdown(
        f"<div style='background:{alert_style['bg']};border:1px solid {alert_style['border']};"
        f"border-left:6px solid {alert_style['border']};border-radius:14px;padding:18px 22px;margin:12px 0 18px 0;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px;'>"
        f"<span style='font-size:1.15rem;font-weight:800;color:{alert_style['text']};'>{html.escape(alert_style['title'])}</span>"
        f"<span style='font-size:0.9rem;font-weight:700;color:#f8fafc;'>Threat Score: {threat_score} / 100 &nbsp;·&nbsp; Classification: {html.escape(risk_level)}</span>"
        f"</div>"
        f"<div style='font-size:0.98rem;line-height:1.6;color:#e2e8f0;margin-bottom:10px;'>{html.escape(result.get('threat_summary', ''))}</div>"
        f"<div style='font-size:0.86rem;color:#cbd5e1;'><strong>Recommended Action:</strong> {html.escape(recommended_action)}</div>"
        f"<div style='font-size:0.78rem;color:#94a3b8;margin-top:8px;'>"
        f"Scan ID: <code>{html.escape(str(result.get('scan_id', 'Live')))}</code> &nbsp;|&nbsp; "
        f"AI Engine: <code>{html.escape(str(result.get('ai_engine', 'unknown')))}</code></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Row 1: Email Analysis + URL Analysis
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
        st.caption("Highlight Legend: Red = Urgency | Orange = Credential Harvesting | Purple = Authority")
        highlighted_html = render_highlighted_email_html(email_text, email_info.get("matched_keywords"))
        st.markdown(
            f"<div style='border:1px solid #1e2d4a;border-radius:10px;padding:12px;background:#0f172a;'>{highlighted_html}</div>",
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

    # Row 2: YOLOv8 Logo Detection + OCR Text Extraction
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
        else:
            st.info(vision.get("capture_error") or "No screenshot uploaded for this scan.")

    with r2_c2:
        st.subheader("4. OCR Text Extraction")
        ocr_label = ocr_info.get("ocr_result_label", "EMPTY")
        ocr_text = (ocr_info.get("extracted_text") or "").strip()
        ocr_risks = ocr_info.get("risk_indicators") or []

        if not ocr_info.get("ocr_available") and img_bytes is not None:
            st.info("OCR engine binary is not installed locally (install Tesseract OCR or EasyOCR to extract screenshot text).")
            if ocr_info.get("ocr_error"):
                st.caption(f"Details: {ocr_info['ocr_error']}")
        elif ocr_text:
            st.caption(f"Engine: `{ocr_info.get('ocr_engine', 'unknown')}` | Result: **{ocr_label}**")
            st.text_area("Extracted Screenshot Text", value=ocr_text, height=130, disabled=True, key=f"ocr_txt_{result.get('scan_id', 'live')}")
            if ocr_risks:
                st.warning("**Detected OCR Risk Indicators:**\n" + "\n".join(f"- {r}" for r in ocr_risks))
            else:
                st.success("No suspicious urgency or credential phrases detected in OCR text.")
        else:
            st.info("No OCR text extracted from screenshot.")

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Row 3: Claimed Brand Verification + Unverified Login Portal Detection + Fusion Engine Assessment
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
        if portal_info.get("detected") or unverified_portal:
            st.warning(
                "**HIGH RISK / SUSPICIOUS: Unverified Credential Harvesting Portal**\n\n"
                "A login portal screenshot was submitted for an unverified domain."
            )
        else:
            st.success("No unverified credential-harvesting portal detected.")
        st.markdown(
            f"- **Screenshot Uploaded:** `{'Yes' if portal_info.get('has_screenshot', img_bytes is not None) else 'No'}`\n"
            f"- **Auth URL Terms:** `{', '.join(portal_info.get('auth_keywords') or []) or 'None'}`\n"
            f"- **Visual Login Cues:** `{', '.join(portal_info.get('login_cues_detected') or []) or 'None'}`"
        )

    with r3_c3:
        st.subheader("7. Fusion Engine Assessment")
        st.markdown(
            f"- **Threat Classification:** `{risk_level}`\n"
            f"- **Overall Verdict:** `{result.get('overall_verdict', 'BENIGN')}`\n"
            f"- **Final Threat Score:** `{threat_score} / 100`\n"
            f"- **AI Narrator:** `{result.get('ai_engine', 'unknown')}`"
        )
        st.info(f"**Recommended Action:** {recommended_action}")


def _render_threat_analysis_page(api_url: str, use_api: bool, capture_screenshot: bool) -> None:
    """Render the Threat Analysis submission form and live 7-card Analysis Result."""
    st.markdown(
        "<div class='sz-panel-title'><span>Threat Analysis Workbench</span>"
        "<span class='sz-pill' style='color:#67e8f9;background:rgba(6,182,212,0.14);border:1px solid #06b6d4;'>MULTIMODAL SCAN</span></div>",
        unsafe_allow_html=True,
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
            height=190,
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
            "Logo Detection Sensitivity",
            min_value=5,
            max_value=95,
            value=25,
            step=5,
            format="%d%%",
        )
        confidence = round(confidence_pct / 100.0, 2)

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
        st.markdown("<hr style='border:none;border-top:1px solid #1e293b;margin:16px 0;'/>", unsafe_allow_html=True)
        st.caption(f"Execution source: {st.session_state.get('last_mode', 'Unknown')}")
        _render_analysis_result(
            result,
            st.session_state.get("last_image_bytes"),
            st.session_state.get("last_email", ""),
        )


def _render_threat_intelligence_page(api_url: str, use_api: bool) -> None:
    """Display monitored brands, trusted domain catalog, and observed threat statistics."""
    st.markdown(
        "<div class='sz-panel-title'><span>Threat Intelligence &amp; Trusted Brand Catalog</span>"
        "<span class='sz-pill' style='color:#d8b4fe;background:rgba(168,85,247,0.14);border:1px solid #a855f7;'>KNOWLEDGE BASE</span></div>",
        unsafe_allow_html=True,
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
                "YOLOv8 Visual Support": "Yes" if brand.casefold() in {b.casefold() for b in yolo_brands} else "Claimed Brand Check",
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
                .mark_bar(cornerRadiusEnd=5, color="#3b82f6")
                .encode(
                    x=alt.X("Count:Q", axis=alt.Axis(labelColor="#94a3b8", gridColor="#1e293b")),
                    y=alt.Y("Detection Type:N", sort="-x", axis=alt.Axis(labelColor="#e2e8f0")),
                    tooltip=["Detection Type", "Count"],
                )
                .properties(height=220, background="transparent")
                .configure_view(strokeOpacity=0)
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
    st.markdown(
        "<div class='sz-panel-title'><span>Scan History</span>"
        "<span class='sz-pill' style='color:#67e8f9;background:rgba(6,182,212,0.14);border:1px solid #06b6d4;'>PERSISTENT AUDIT LOG</span></div>",
        unsafe_allow_html=True,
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
        st.info("No stored scan records match your filter. Run a scan on the **Threat Analysis** page to create persistent records.")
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
        if st.button("Open in Threat Analysis", use_container_width=True):
            record = get_scan_by_id(selected_id)
            if record:
                st.session_state["last_result"] = record
                st.session_state["last_mode"] = "Persisted Scan History"
                st.session_state["last_image_bytes"] = None
                st.session_state["active_page"] = "Threat Analysis"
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
    st.markdown(
        "<div class='sz-panel-title'><span>Security Reports</span>"
        "<span class='sz-pill' style='color:#6ee7b7;background:rgba(16,185,129,0.14);border:1px solid #10b981;'>EXPORTABLE TELEMETRY</span></div>",
        unsafe_allow_html=True,
    )

    scans = _fetch_history(api_url, use_api, limit=200)
    if not scans:
        st.info("No scan reports available yet. Run a scan in **Threat Analysis** to generate downloadable reports.")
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
    report = chosen_record.get("report") or get_scan_by_id(chosen_record["scan_id"]) or chosen_record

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


def main() -> None:
    st.set_page_config(
        page_title="SpoofZero — AI Phishing & Brand Spoofing Command Center",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_sentinel_theme()

    defaults: dict[str, Any] = {
        "active_page": "Command Center",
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

    api_url = st.session_state["api_url_setting"]
    use_api = st.session_state["use_api_setting"]
    capture_screenshot = st.session_state["capture_setting"]
    _, api_online = _fetch_integrity(api_url, use_api)

    _render_top_navbar(api_online)

    active_page = st.session_state["active_page"]
    search_query = st.session_state.get("global_search", "")

    if active_page == "Command Center":
        _render_command_center(api_url=api_url, use_api=use_api, search_query=search_query)
    elif active_page == "Threat Analysis":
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


if __name__ == "__main__":
    main()
