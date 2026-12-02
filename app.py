"""Streamlit Security Analyst Dashboard for the Multimodal Phishing Detection Engine (Member 3)."""

from __future__ import annotations

import asyncio
import base64
import html
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from backend import (
    capture_url_screenshot,
    extract_scam_keywords,
    resolve_test_samples_path,
    run_multimodal_pipeline,
)

DEFAULT_API_URL = os.getenv("PHISHING_API_URL", "http://localhost:8000")

_CATEGORY_STYLES: dict[str, tuple[str, str, str]] = {
    "urgency": ("#ffcdd2", "#b71c1c", "Urgency"),
    "harvesting": ("#ffe0b2", "#e65100", "Credential Harvesting"),
    "authority": ("#e1bee7", "#4a148c", "Authority Impersonation"),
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
            "bg": "#fdecea",
            "border": "#d32f2f",
            "text": "#7f1d1d",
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
            "bg": "#fff8e1",
            "border": "#f9a825",
            "text": "#6d4c00",
        }
    return {
        "tone": "green",
        "title": classification_label or f"SAFE — {verdict or 'BENIGN'} ({level or 'LOW'})",
        "bg": "#e8f5e9",
        "border": "#2e7d32",
        "text": "#1b5e20",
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
        box_color = "#d32f2f"
    elif domain_match is True:
        box_color = "#2e7d32"
    else:
        box_color = "#ef6c00"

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
        return "<em>No email text provided.</em>"

    spans = matched_keywords if matched_keywords is not None else extract_scam_keywords(text)
    if not spans:
        return f"<div style='white-space: pre-wrap; line-height: 1.6;'>{html.escape(text)}</div>"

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
            category, ("#ffcdd2", "#b71c1c", "Suspicious")
        )
        segment = html.escape(text[start:end])
        parts.append(
            f"<mark title='{html.escape(label)}' "
            f"style='background-color: {bg_color}; color: {fg_color}; "
            f"padding: 1px 4px; border-radius: 4px; font-weight: 600;'>"
            f"{segment}</mark>"
        )
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return f"<div style='white-space: pre-wrap; line-height: 1.6;'>{''.join(parts)}</div>"


def _load_samples() -> list[dict[str, Any]]:
    samples_path = resolve_test_samples_path()
    if samples_path is None:
        return []
    try:
        return json.loads(samples_path.read_text(encoding="utf-8"))
    except Exception:
        return []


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


def check_system_telemetry(api_url: str) -> dict[str, Any]:
    """Check live status of local FastAPI, INT8 models, and Ollama SLM."""
    # 1. FastAPI status
    api_online = False
    try:
        resp = requests.get(f"{api_url}/health", timeout=0.6)
        if resp.status_code == 200:
            api_online = True
    except Exception:
        api_online = False

    # 2. Local Models (ONNX INT8)
    model_file = Path("models/brand_logo_detector.int8.onnx")
    vision_loaded = model_file.is_file()

    # 3. Ollama SLM status
    ollama_online = False
    ollama_model = "Qwen / Phi-3"
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=0.6)
        if resp.status_code == 200:
            ollama_online = True
            models_data = resp.json().get("models", [])
            if models_data:
                ollama_model = models_data[0].get("name", "Local SLM")
    except Exception:
        ollama_online = False

    return {
        "api_online": api_online,
        "vision_loaded": vision_loaded,
        "nlp_loaded": True,
        "ollama_online": ollama_online,
        "ollama_model": ollama_model,
    }


def main() -> None:
    st.set_page_config(
        page_title="SpoofZero — Multimodal Phishing Detection",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ SpoofZero")
    st.markdown(
        "<p style='font-size: 1.25rem; font-weight: 600; color: #1e88e5; margin-top: -15px; margin-bottom: 8px;'>"
        "Multimodal AI Phishing & Brand Spoofing Detection Engine"
        "</p>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Inspect suspicious emails, URLs, and landing-page screenshots using YOLOv8 logo detection, "
        "DistilBERT NLP urgency scoring, and local Ollama threat triage."
    )

    if "email_input" not in st.session_state:
        st.session_state["email_input"] = ""
    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""
    if "sender_input" not in st.session_state:
        st.session_state["sender_input"] = ""
    if "claimed_brand_input" not in st.session_state:
        st.session_state["claimed_brand_input"] = ""
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    samples = _load_samples()

    telemetry = check_system_telemetry(DEFAULT_API_URL)

    with st.sidebar:
        st.subheader("📡 System Telemetry")

        # FastAPI Status Pill
        if telemetry["api_online"]:
            st.success("**FastAPI**: Connected (`127.0.0.1:8000`)", icon="🟢")
        else:
            st.info("**Engine**: Standalone Local Pipeline Active", icon="💻")

        # Local INT8 Models Status Pill
        if telemetry["vision_loaded"]:
            st.success("**Models**: YOLOv8 + DistilBERT (`INT8 Loaded`)", icon="🟢")
        else:
            st.warning("**Models**: Running with Fallback", icon="🟡")

        # AI Threat Narrator Status Pill
        if telemetry["ollama_online"]:
            st.success(f"**Ollama SLM**: `{telemetry['ollama_model']}` Ready", icon="🟢")
        else:
            st.info("**Threat AI**: `Expert Triage Engine Active`", icon="🛡️")

        st.divider()
        st.subheader("📁 Sample Scenarios")
        if samples:
            sample_labels = {s["scenario"]: s for s in samples}
            chosen = st.selectbox("Choose a sample case", list(sample_labels.keys()))
            if st.button("Load Selected Sample", use_container_width=True):
                selected = sample_labels[chosen]
                st.session_state["email_input"] = selected.get("email_text", "")
                vision_meta = selected.get("simulated_member1_vision") or {}
                st.session_state["url_input"] = vision_meta.get("target_url") or ""
                st.session_state["sender_input"] = ""
                st.session_state["claimed_brand_input"] = vision_meta.get("brand_detected") or ""
                st.rerun()
        else:
            st.info("No sample file found under data/email_analysis/test_samples.json.")

        st.divider()
        with st.expander("⚙️ Advanced Connection Settings", expanded=False):
            use_api = st.checkbox("Use FastAPI Backend", value=telemetry["api_online"])
            api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
            capture_screenshot = st.checkbox(
                "Auto-capture URL screenshot if none uploaded",
                value=False,
                help="Uses headless Playwright when no screenshot file is uploaded.",
            )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        email_text = st.text_area(
            "Email or Message Text",
            key="email_input",
            height=180,
            placeholder="Paste the suspicious email or message content here...",
        )
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            url = st.text_input(
                "Suspicious URL",
                key="url_input",
                placeholder="https://example-login-verify.com/auth",
            )
        with sub_col2:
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
            help="Upload a landing-page screenshot for YOLOv8 brand logo detection and OCR inspection.",
        )
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded Screenshot Preview", use_container_width=True)

        claimed_brand = st.text_input(
            "Brand Claimed on Page",
            key="claimed_brand_input",
            placeholder="e.g. Google, Microsoft, PayPal, Bank of America, NexaPay",
            help="Optional brand name the webpage or email claims to represent.",
        )

        confidence_pct = st.slider(
            "🎯 Logo Detection Sensitivity",
            min_value=5,
            max_value=95,
            value=25,
            step=5,
            format="%d%%",
            help="Minimum AI certainty required to detect a brand logo. Lower values catch faint/small logos; higher values prevent false alarms.",
        )
        confidence = round(confidence_pct / 100.0, 2)

        if confidence <= 0.15:
            st.caption("🔍 **High Sensitivity Mode**: Catches small, blurry, or low-res logos.")
        elif confidence >= 0.60:
            st.caption("🛡️ **Strict Mode**: Only flags high-confidence official brand logos.")
        else:
            st.caption("⚖️ **Balanced Mode (Recommended)**: Standard 25% threshold for web pages.")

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

    btn_col1, btn_col2 = st.columns([3, 1])
    with btn_col1:
        analyze_clicked = st.button("🔍 Analyze Threat", type="primary", use_container_width=True)
    with btn_col2:
        st.button("🗑️ Clear", on_click=reset_inputs, use_container_width=True)

    if analyze_clicked:
        if not email_text.strip() and not url.strip() and uploaded_file is None:
            st.warning("Please enter email text, a URL, or upload a webpage screenshot to analyze.")
        else:
            with st.spinner("Running multimodal vision, OCR, URL, NLP, and AI fusion pipeline..."):
                try:
                    result, execution_mode = _call_backend_or_local(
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
                    st.session_state["last_mode"] = execution_mode
                    st.session_state["last_email"] = email_text
                    st.session_state["last_image_bytes"] = (
                        uploaded_file.getvalue() if uploaded_file is not None else None
                    )
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

    result = st.session_state.get("last_result")
    if not result:
        return

    st.divider()
    st.caption(f"Execution source: {st.session_state.get('last_mode', 'Unknown')}")

    vision = result.get("vision") or {}
    url_info = result.get("url_analysis") or {}
    email_info = result.get("email_analysis") or {}
    ocr_info = result.get("ocr_analysis") or {}
    brand_ver = result.get("brand_verification") or (url_info.get("brand_verification") or {})
    portal_info = result.get("login_portal_detection") or {}

    # 7. Final Threat Assessment Banner (Red = High Risk / Critical, Yellow = Suspicious, Green = Safe)
    unverified_portal = bool(result.get("unverified_login_portal", False))
    alert_style = classify_alert_style(
        result.get("risk_level", ""),
        result.get("overall_verdict", ""),
        unverified_login_portal=unverified_portal,
        classification_label=result.get("classification_label"),
    )
    st.markdown(
        f"""
        <div style="
            background-color: {alert_style['bg']};
            border-left: 6px solid {alert_style['border']};
            color: {alert_style['text']};
            padding: 16px 20px;
            border-radius: 8px;
            margin-bottom: 16px;
        ">
            <div style="font-size: 1.15rem; font-weight: 700; margin-bottom: 6px;">
                {html.escape(alert_style['title'])}
            </div>
            <div style="font-size: 1rem; line-height: 1.55;">
                {html.escape(result.get('threat_summary', ''))}
            </div>
            <div style="font-size: 0.85rem; margin-top: 8px; opacity: 0.85;">
                AI Triage Engine: <code>{html.escape(str(result.get('ai_engine', 'unknown')))}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Summary Metrics
    m1, m2, m3, m4 = st.columns(4)
    brand = result.get("brand_detected")
    claimed = result.get("claimed_brand")
    conf = vision.get("confidence")
    if brand:
        brand_value = brand
        brand_delta = f"{conf:.0%} conf" if isinstance(conf, (int, float)) else None
    elif claimed:
        brand_value = claimed
        brand_delta = "Claimed Brand"
    elif unverified_portal:
        brand_value = "Unverified Portal"
        brand_delta = "Auth URL + Screenshot"
    else:
        brand_value = "None"
        brand_delta = None
    m1.metric("Brand Signal", brand_value, brand_delta)

    effective_match = brand_ver.get("effective_domain_match", result.get("domain_match"))
    domain_label = (
        "Authentic Match"
        if effective_match is True
        else (
            "Spoofed Mismatch"
            if effective_match is False
            else ("Unverified Brand" if brand_ver.get("status") == "UNVERIFIED_BRAND" else "Not Compared")
        )
    )
    m2.metric("Domain Check", domain_label, url_info.get("registered_domain") or "No domain")
    urgency_score = float(result.get("urgency_score", 0.0))
    m3.metric("NLP Urgency Score", f"{urgency_score:.0%}", "Phishing Text" if result.get("is_phishing_text") else "Benign Text")
    m4.metric("URL Risk Score", f"{url_info.get('score', 0)} / 100")

    # 1. Email Analysis & 3. Logo Detection
    nlp_col, viz_col = st.columns(2)

    with nlp_col:
        st.subheader("1. Email Analysis")
        st.progress(min(1.0, max(0.0, urgency_score)), text=f"Urgency Score: {urgency_score:.2f} / 1.00")

        cues = email_info.get("detected_cues") or []
        latency = email_info.get("latency_ms")
        meta_parts = []
        if latency is not None:
            meta_parts.append(f"Inference latency: **{latency} ms**")
        if cues:
            meta_parts.append("Cues: " + ", ".join(f"`{c}`" for c in sorted(cues)))
        if meta_parts:
            st.markdown(" | ".join(meta_parts))

        st.markdown("**Highlighted Email Text**")
        st.caption("Legend: Red = Urgency | Orange = Credential Harvesting | Purple = Authority Impersonation")
        highlighted_html = render_highlighted_email_html(
            st.session_state.get("last_email", ""),
            email_info.get("matched_keywords"),
        )
        st.markdown(
            f"<div style='border: 1px solid #ddd; border-radius: 8px; padding: 12px; background: #fafafa;'>{highlighted_html}</div>",
            unsafe_allow_html=True,
        )

    with viz_col:
        st.subheader("3. Logo Detection")
        raw_image_bytes = st.session_state.get("last_image_bytes")
        if raw_image_bytes is None and vision.get("captured_screenshot_base64"):
            raw_image_bytes = base64.b64decode(vision["captured_screenshot_base64"])

        if raw_image_bytes is not None:
            pil_image = Image.open(io.BytesIO(raw_image_bytes))
            detections = vision.get("detections") or []
            annotated = draw_detections_on_image(
                pil_image, detections, domain_match=result.get("domain_match")
            )
            st.image(
                annotated,
                caption=(
                    f"YOLOv8 Detections ({len(detections)} found)"
                    if detections
                    else "No popular brand logo detected above threshold"
                ),
                use_container_width=True,
            )
            if detections:
                st.dataframe(detections, use_container_width=True)
        else:
            if vision.get("capture_error"):
                st.warning(f"Screenshot unavailable: {vision['capture_error']}")
            else:
                st.info("Upload a webpage screenshot (or enable auto-capture) to run YOLOv8 logo detection.")

    # 2. URL Analysis
    with st.expander("2. URL Analysis", expanded=True):
        u1, u2, u3, u4 = st.columns(4)
        u1.write(f"**Hostname:** `{url_info.get('hostname') or 'N/A'}`")
        u2.write(f"**Registered Domain:** `{url_info.get('registered_domain') or 'N/A'}`")
        official = url_info.get("official_domains") or []
        u3.write(f"**Official Brand Domains:** `{', '.join(official) if official else 'N/A'}`")
        auth_kws = url_info.get("auth_keywords") or []
        u4.write(f"**Auth URL Terms:** `{', '.join(auth_kws) if auth_kws else 'None'}`")

        indicators = url_info.get("indicators") or []
        if indicators:
            st.markdown("**Triggered URL Indicators:**")
            for item in indicators:
                st.markdown(f"- {item}")
        if url_info.get("explanation"):
            st.caption(url_info["explanation"])

    # 4. OCR Text Analysis & 5. Brand Verification
    ocr_col, brand_col = st.columns(2)

    with ocr_col:
        st.subheader("4. OCR Text Analysis")
        ocr_label = ocr_info.get("ocr_result_label", "EMPTY")
        ocr_text = (ocr_info.get("extracted_text") or "").strip()
        ocr_risks = ocr_info.get("risk_indicators") or []

        if not ocr_info.get("ocr_available") and raw_image_bytes is not None:
            st.info(
                "OCR engine is not available locally (install Tesseract OCR or EasyOCR to extract text from screenshots)."
            )
            if ocr_info.get("ocr_error"):
                st.caption(f"OCR status: {ocr_info['ocr_error']}")
        elif ocr_text:
            st.caption(f"OCR Engine: `{ocr_info.get('ocr_engine', 'unknown')}` | Result: **{ocr_label}**")
            st.text_area("Extracted Text", value=ocr_text, height=130, disabled=True)
            if ocr_risks:
                st.warning("**Detected OCR Risk Indicators:**\n" + "\n".join(f"- {r}" for r in ocr_risks))
            else:
                st.success("No phishing or urgency phrases detected in OCR text.")
        else:
            st.info("No OCR text extracted (upload a webpage screenshot with readable text).")

    with brand_col:
        st.subheader("5. Brand Verification")
        bv_status = brand_ver.get("status", "NOT_PROVIDED")
        bv_brand = brand_ver.get("effective_brand") or "None"
        bv_domain = brand_ver.get("registered_domain") or url_info.get("registered_domain") or "N/A"
        bv_reason = brand_ver.get("reason") or "No claimed or detected brand compared."

        if bv_status == "BRAND_SPOOFING_SUSPECTED":
            st.error(
                f"**CRITICAL / BRAND SPOOFING SUSPECTED**\n\n"
                f"- **Brand:** {bv_brand}\n"
                f"- **Domain:** `{bv_domain}`\n"
                f"- **Reason:** {bv_reason}"
            )
        elif bv_status == "VERIFIED":
            st.success(
                f"**VERIFIED OFFICIAL DOMAIN**\n\n"
                f"- **Brand:** {bv_brand}\n"
                f"- **Domain:** `{bv_domain}`\n"
                f"- **Reason:** {bv_reason}"
            )
        elif bv_status == "UNVERIFIED_BRAND":
            st.warning(
                f"**UNVERIFIED BRAND (Not in Trusted Database)**\n\n"
                f"- **Claimed Brand:** {bv_brand}\n"
                f"- **Domain:** `{bv_domain}`\n"
                f"- **Reason:** {bv_reason}"
            )
        else:
            st.info(bv_reason)

    # 6. Login Portal Detection & 7. Final Threat Assessment Summary
    portal_col, final_col = st.columns(2)

    with portal_col:
        st.subheader("6. Login Portal Detection")
        if portal_info.get("detected") or unverified_portal:
            st.warning(
                "**HIGH RISK / SUSPICIOUS: Unverified Credential Harvesting Portal**\n\n"
                "A login portal screenshot was submitted for an unverified domain."
            )
        else:
            st.success("No unverified credential-harvesting login portal triggered.")
        st.write(
            f"- **Screenshot Uploaded:** `{'Yes' if portal_info.get('has_screenshot', raw_image_bytes is not None) else 'No'}`\n"
            f"- **Auth URL Keywords:** `{', '.join(portal_info.get('auth_keywords') or auth_kws) or 'None'}`\n"
            f"- **Visual Login-Form Cues:** `{', '.join(portal_info.get('login_cues_detected') or []) or 'None'}`"
        )

    with final_col:
        st.subheader("7. Final Threat Assessment")
        st.write(
            f"- **Classification:** **{result.get('classification_label') or alert_style['title']}**\n"
            f"- **Overall Verdict:** `{result.get('overall_verdict', 'UNKNOWN')}`\n"
            f"- **Risk Level:** `{result.get('risk_level', 'UNKNOWN')}`\n"
            f"- **Brand Verification Status:** `{bv_status}`\n"
            f"- **OCR Result:** `{ocr_label}`\n"
            f"- **Unverified Login Portal:** `{'Yes' if unverified_portal else 'No'}`"
        )


if __name__ == "__main__":
    main()
