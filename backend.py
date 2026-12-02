"""FastAPI inference server for the Multimodal Phishing Detection Engine (Member 3)."""

from __future__ import annotations

import base64
import importlib.util
import ipaddress
import json
import os
import re
import shutil
import socket
import sqlite3
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import requests
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import UnidentifiedImageError

from modules.email_analyzer import (
    AUTHORITY_PATTERNS,
    HARVESTING_PATTERNS,
    URGENCY_PATTERNS,
    analyze_email_text,
)
from modules.fusion_engine import generate_threat_report
from modules.image_analyzer import DEFAULT_MODEL_PATH, _WINDOWS_TESSERACT_CANDIDATES, analyze_image
from modules.url_analyzer import analyze_url

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_HISTORY_DB_PATH = Path("data/scan_history.db")
DEFAULT_TEST_SAMPLES_PATHS = (
    Path("data/email_analysis/test_samples.json"),
    Path("data/test_samples.json"),
)


def resolve_test_samples_path() -> Optional[Path]:
    """Return the first existing test samples JSON file path, if available."""
    for candidate in DEFAULT_TEST_SAMPLES_PATHS:
        if candidate.is_file():
            return candidate
    return None

_KEYWORD_CATALOG: tuple[tuple[str, list[str]], ...] = (
    ("urgency", URGENCY_PATTERNS),
    ("harvesting", HARVESTING_PATTERNS),
    ("authority", AUTHORITY_PATTERNS),
)

app = FastAPI(
    title="SpoofZero Phishing Detection Engine API",
    description="Multimodal brand spoofing, URL verification, NLP urgency, and AI threat triage API.",
    version="1.0.0",
)


def extract_scam_keywords(text: str) -> list[dict[str, Any]]:
    """Find non-overlapping social engineering keyword spans in email text."""
    if not text or not text.strip():
        return []

    raw_matches: list[dict[str, Any]] = []
    for category, patterns in _KEYWORD_CATALOG:
        for pattern in patterns:
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                if match.start() == match.end():
                    continue
                raw_matches.append(
                    {
                        "text": text[match.start() : match.end()],
                        "category": category,
                        "start": match.start(),
                        "end": match.end(),
                    }
                )

    raw_matches.sort(key=lambda item: (item["start"], -(item["end"] - item["start"])))

    non_overlapping: list[dict[str, Any]] = []
    last_end = -1
    for item in raw_matches:
        if item["start"] >= last_end:
            non_overlapping.append(item)
            last_end = item["end"]
    return non_overlapping


def resolve_history_db_path() -> Path:
    """Return the configured SQLite path for scan history persistence."""
    return Path(os.getenv("SPOOFZERO_HISTORY_DB", str(DEFAULT_HISTORY_DB_PATH)))


def _init_history_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id TEXT UNIQUE NOT NULL,
                scanned_at TEXT NOT NULL,
                url TEXT NOT NULL,
                domain TEXT NOT NULL,
                claimed_brand TEXT,
                detected_brand TEXT,
                detection_type TEXT NOT NULL,
                threat_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                overall_verdict TEXT NOT NULL,
                classification_label TEXT,
                scan_status TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def compute_threat_score(
    *,
    risk_level: str,
    url_score: float,
    urgency_score: float,
    ocr_urgency_score: float,
    is_spoofed_brand: bool,
    is_unverified_portal: bool,
) -> int:
    """Compute a deterministic 0-100 composite threat score from real detector signals."""
    signal_peak = max(
        int(round(url_score)),
        int(round(urgency_score * 100)),
        int(round(ocr_urgency_score * 100)),
    )
    level = (risk_level or "LOW").upper()
    if level == "CRITICAL":
        base = 90 if is_spoofed_brand else 85
        return min(100, max(base, signal_peak))
    if level == "HIGH":
        base = 75 if is_unverified_portal else 70
        return min(89, max(base, signal_peak))
    if level == "MEDIUM":
        return min(69, max(45, signal_peak))
    return min(34, max(0, int(round(max(url_score * 0.6, urgency_score * 40, ocr_urgency_score * 40)))))


def compute_recommended_action(
    *,
    risk_level: str,
    brand_verification_status: str,
    is_unverified_portal: bool,
    ocr_risk_indicators: list[str],
) -> str:
    """Generate a specific, actionable SOC recommendation from the observed signals."""
    level = (risk_level or "LOW").upper()
    if brand_verification_status == "BRAND_SPOOFING_SUSPECTED" or level == "CRITICAL":
        return (
            "Block the destination domain immediately, quarantine the message, and alert affected users "
            "not to enter credentials or reuse passwords."
        )
    if level == "HIGH":
        if is_unverified_portal:
            return (
                "Restrict access to this unverified login portal, verify domain ownership out-of-band, "
                "and block credential submissions until confirmed legitimate."
            )
        return (
            "Quarantine the email/URL, block embedded links at the secure web gateway, and escalate to "
            "Tier-2 SOC review."
        )
    if level == "MEDIUM":
        if ocr_risk_indicators or is_unverified_portal:
            return (
                "Hold for analyst review and verify the website owner independently before allowing "
                "users to submit credentials."
            )
        return "Advise caution, verify sender/domain authenticity independently, and monitor for repeat activity."
    return "No immediate containment required; maintain standard security monitoring."


def _determine_detection_type(
    *,
    brand_verification_status: str,
    domain_match: Optional[bool],
    is_unverified_portal: bool,
    ocr_risk_indicators: list[str],
    is_phishing_text: bool,
    url_score: float,
) -> str:
    """Summarize the primary detection signal for table display."""
    if brand_verification_status == "BRAND_SPOOFING_SUSPECTED" or domain_match is False:
        return "Brand Spoofing"
    if is_unverified_portal:
        return "Unverified Login Portal"
    if ocr_risk_indicators:
        return "OCR Credential Phishing"
    if is_phishing_text:
        return "NLP Social Engineering"
    if url_score >= 25:
        return "Suspicious URL"
    return "Verified / Clean"


def record_scan_history(result: dict[str, Any]) -> dict[str, Any]:
    """Persist a completed multimodal scan in the local SQLite history database."""
    db_path = resolve_history_db_path()
    _init_history_db(db_path)

    scan_id = f"SCN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    scanned_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    url_info = result.get("url_analysis") or {}
    domain = url_info.get("registered_domain") or url_info.get("hostname") or result.get("url") or "Email / Screenshot Only"
    url_value = url_info.get("url") or domain
    brand_ver = result.get("brand_verification") or {}
    detection_type = _determine_detection_type(
        brand_verification_status=brand_ver.get("status", "NOT_PROVIDED"),
        domain_match=result.get("domain_match"),
        is_unverified_portal=bool(result.get("unverified_login_portal", False)),
        ocr_risk_indicators=list((result.get("ocr_analysis") or {}).get("risk_indicators", [])),
        is_phishing_text=bool(result.get("is_phishing_text", False)),
        url_score=float(url_info.get("score", 0)),
    )

    enriched = dict(result)
    enriched["scan_id"] = scan_id
    enriched["scanned_at"] = scanned_at
    enriched["detection_type"] = detection_type
    enriched["scan_status"] = "Completed"

    # Strip large base64 screenshot payloads before persisting to keep SQLite lightweight
    storable = json.loads(json.dumps(enriched))
    if isinstance(storable.get("vision"), dict) and storable["vision"].get("captured_screenshot_base64"):
        storable["vision"]["captured_screenshot_base64"] = None

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scans (
                scan_id, scanned_at, url, domain, claimed_brand, detected_brand,
                detection_type, threat_score, risk_level, overall_verdict,
                classification_label, scan_status, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan_id,
                scanned_at,
                url_value,
                domain,
                result.get("claimed_brand"),
                result.get("brand_detected"),
                detection_type,
                int(result.get("threat_score", 0)),
                str(result.get("risk_level", "LOW")),
                str(result.get("overall_verdict", "BENIGN")),
                result.get("classification_label"),
                "Completed",
                json.dumps(storable),
            ),
        )
        conn.commit()
    return enriched


def list_scan_history(limit: int = 100, search: str = "") -> list[dict[str, Any]]:
    """Return persisted scan records ordered newest first."""
    db_path = resolve_history_db_path()
    if not db_path.is_file():
        return []
    _init_history_db(db_path)

    query_text = (search or "").strip().casefold()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT scan_id, scanned_at, url, domain, claimed_brand, detected_brand,
                   detection_type, threat_score, risk_level, overall_verdict,
                   classification_label, scan_status, report_json
            FROM scans
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, min(limit, 500)),),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["report"] = json.loads(item.pop("report_json"))
        except Exception:
            item["report"] = {}
        if query_text:
            haystack = " ".join(
                str(v or "")
                for v in (
                    item["scan_id"],
                    item["url"],
                    item["domain"],
                    item["claimed_brand"],
                    item["detected_brand"],
                    item["detection_type"],
                    item["risk_level"],
                    item["overall_verdict"],
                )
            ).casefold()
            if query_text not in haystack:
                continue
        results.append(item)
    return results


def get_scan_by_id(scan_id: str) -> Optional[dict[str, Any]]:
    """Fetch a single stored scan report by its Scan ID."""
    db_path = resolve_history_db_path()
    if not db_path.is_file():
        return None
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT report_json FROM scans WHERE scan_id = ?",
            (scan_id,),
        ).fetchone()
    if row is None:
        return None
    return json.loads(row["report_json"])


def get_system_integrity() -> dict[str, Any]:
    """Return real runtime status for FastAPI, YOLOv8, DistilBERT, OCR, and Ollama."""
    yolo_loaded = DEFAULT_MODEL_PATH.is_file()
    distilbert_onnx = Path("models/email_classifier_int8.onnx").is_file()

    tesseract_ready = bool(shutil.which("tesseract")) or any(
        cand.is_file() for cand in _WINDOWS_TESSERACT_CANDIDATES
    )
    env_tess = os.getenv("TESSERACT_CMD", "").strip()
    if env_tess and Path(env_tess).is_file():
        tesseract_ready = True
    easyocr_ready = importlib.util.find_spec("easyocr") is not None

    if tesseract_ready:
        ocr_status = "Ready (Tesseract)"
        ocr_ready = True
    elif easyocr_ready:
        ocr_status = "Ready (EasyOCR)"
        ocr_ready = True
    else:
        ocr_status = "Unavailable (No Binary)"
        ocr_ready = False

    ollama_online = False
    ollama_model = None
    try:
        resp = requests.get(f"{os.getenv('OLLAMA_HOST', 'http://localhost:11434')}/api/tags", timeout=0.5)
        if resp.status_code == 200:
            ollama_online = True
            models = resp.json().get("models", [])
            if models:
                ollama_model = models[0].get("name")
    except Exception:
        ollama_online = False

    return {
        "fastapi_status": "Online",
        "yolov8_ready": yolo_loaded,
        "yolov8_status": "Loaded (INT8 ONNX)" if yolo_loaded else "Not Loaded",
        "distilbert_onnx_ready": distilbert_onnx,
        "distilbert_status": "Loaded (INT8 ONNX)" if distilbert_onnx else "Heuristic Fallback Active",
        "ocr_ready": ocr_ready,
        "ocr_status": ocr_status,
        "ollama_online": ollama_online,
        "ollama_status": f"Online ({ollama_model})" if ollama_online and ollama_model else ("Online" if ollama_online else "Expert Triage Fallback"),
        "overall_system_status": "Operational" if yolo_loaded else "Degraded",
    }


def _empty_vision_result(
    capture_error: Optional[str] = None,
    captured_screenshot_base64: Optional[str] = None,
) -> dict[str, Any]:
    """Return a consistent vision payload when no image is analyzed."""
    return {
        "brand_detected": None,
        "confidence": None,
        "bbox": None,
        "detections": [],
        "classes": [],
        "image": None,
        "model_path": str(DEFAULT_MODEL_PATH),
        "model_status": "not_run",
        "ocr_available": False,
        "ocr_engine": "unavailable",
        "ocr_error": None,
        "extracted_text": "",
        "ocr_analysis": {
            "extracted_text": "",
            "ocr_urgency_score": 0.0,
            "is_suspicious_ocr_text": False,
            "risk_indicators": [],
            "urgency_indicators": [],
            "credential_indicators": [],
            "matched_phrases": [],
            "ocr_result_label": "EMPTY",
        },
        "login_cues_detected": [],
        "has_login_form_cues": None,
        "captured_screenshot_base64": captured_screenshot_base64,
        "capture_error": capture_error,
    }


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    """Ensure headless capture only targets http/https public hostnames."""
    raw = (url or "").strip()
    if not raw:
        return False, "No URL provided for screenshot capture."

    candidate = raw if "://" in raw else f"https://{raw}"
    parsed = urlsplit(candidate)
    if parsed.scheme.casefold() not in {"http", "https"} or not parsed.hostname:
        return False, "Only valid http/https URLs can be captured."

    hostname = parsed.hostname.casefold()
    if hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return False, "Refusing to capture local or loopback hostnames."

    try:
        ip_obj = ipaddress.ip_address(hostname)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            return False, "Refusing to capture private or reserved IP addresses."
    except ValueError:
        try:
            addr_info = socket.getaddrinfo(hostname, None)
            for info in addr_info:
                resolved_ip = ipaddress.ip_address(info[4][0])
                if (
                    resolved_ip.is_private
                    or resolved_ip.is_loopback
                    or resolved_ip.is_link_local
                    or resolved_ip.is_reserved
                ):
                    return False, "Refusing to capture host resolving to a private/local IP."
        except OSError:
            return False, f"Could not resolve hostname '{hostname}'."

    return True, candidate


async def capture_url_screenshot(url: str, timeout_ms: int = 12_000) -> tuple[Optional[Path], Optional[str]]:
    """Safely capture a webpage screenshot in a headless browser if Playwright is available."""
    is_safe, target_or_error = _is_safe_public_url(url)
    if not is_safe:
        return None, target_or_error

    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return None, "Playwright is not installed for headless screenshot capture."

    tmp_handle = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    tmp_path = Path(tmp_handle.name)
    tmp_handle.close()

    try:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            context = await browser.new_context(
                viewport={"width": 1280, "height": 800},
                accept_downloads=False,
                locale="en-US",
            )
            page = await context.new_page()
            await page.goto(target_or_error, wait_until="domcontentloaded", timeout=timeout_ms)
            await page.wait_for_timeout(1_000)
            await page.screenshot(path=str(tmp_path), full_page=False)
            await browser.close()
        return tmp_path, None
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return None, f"Headless capture failed: {exc}"


def run_multimodal_pipeline(
    *,
    email_text: str = "",
    url: str = "",
    sender_email: Optional[str] = None,
    claimed_brand: Optional[str] = None,
    image_path: Optional[str | Path] = None,
    confidence: float = 0.25,
    captured_screenshot_base64: Optional[str] = None,
    capture_error: Optional[str] = None,
    record_history: bool = True,
) -> dict[str, Any]:
    """Execute Member 1 (vision + URL) and Member 2 (NLP + fusion) modules end-to-end."""
    if image_path is not None:
        vision_result = analyze_image(image_path, confidence=confidence)
        vision_result["captured_screenshot_base64"] = captured_screenshot_base64
        vision_result["capture_error"] = capture_error
    else:
        vision_result = _empty_vision_result(
            capture_error=capture_error,
            captured_screenshot_base64=captured_screenshot_base64,
        )

    detected_brand = vision_result.get("brand_detected")
    cleaned_claimed_brand = (
        claimed_brand.strip() if isinstance(claimed_brand, str) and claimed_brand.strip() else None
    )
    url_result = analyze_url(
        url,
        detected_brand=detected_brand,
        claimed_brand=cleaned_claimed_brand,
    )
    brand_verification = url_result.get("brand_verification") or {}

    email_result = analyze_email_text(email_text)
    email_result["matched_keywords"] = extract_scam_keywords(email_text)

    ocr_data = dict(vision_result.get("ocr_analysis") or {})
    ocr_summary = {
        "ocr_available": bool(vision_result.get("ocr_available", False)),
        "ocr_engine": vision_result.get("ocr_engine", "unavailable"),
        "ocr_error": vision_result.get("ocr_error"),
        "extracted_text": vision_result.get("extracted_text", ocr_data.get("extracted_text", "")),
        "ocr_urgency_score": ocr_data.get("ocr_urgency_score", 0.0),
        "is_suspicious_ocr_text": bool(ocr_data.get("is_suspicious_ocr_text", False)),
        "risk_indicators": list(ocr_data.get("risk_indicators", [])),
        "urgency_indicators": list(ocr_data.get("urgency_indicators", [])),
        "credential_indicators": list(ocr_data.get("credential_indicators", [])),
        "matched_phrases": list(ocr_data.get("matched_phrases", [])),
        "ocr_result_label": ocr_data.get("ocr_result_label", "EMPTY"),
    }

    has_screenshot = image_path is not None
    fusion_result = generate_threat_report(
        brand_detected=detected_brand,
        domain_match=url_result.get("domain_match"),
        urgency_score=email_result.get("urgency_score", 0.0),
        is_phishing_text=email_result.get("is_phishing_text", False),
        sender_email=sender_email.strip() if sender_email and sender_email.strip() else None,
        target_url=url_result.get("url") or None,
        url_score=url_result.get("score", 0),
        url_indicators=url_result.get("indicators", []),
        has_screenshot=has_screenshot,
        registered_domain=url_result.get("registered_domain"),
        has_login_form_cues=vision_result.get("has_login_form_cues"),
        claimed_brand=cleaned_claimed_brand,
        claimed_domain_match=brand_verification.get("claimed_domain_match"),
        brand_verification_status=brand_verification.get("status"),
        ocr_text=ocr_summary["extracted_text"] or None,
        ocr_urgency_score=ocr_summary["ocr_urgency_score"],
        ocr_risk_indicators=ocr_summary["risk_indicators"],
    )

    is_unverified_portal = bool(fusion_result.get("unverified_login_portal", False))
    vision_result["unverified_login_portal"] = is_unverified_portal
    if is_unverified_portal:
        portal_indicator = "A login portal screenshot was submitted for an unverified domain."
        if portal_indicator not in url_result["indicators"]:
            url_result["indicators"].append(portal_indicator)

    login_portal_detection = {
        "detected": is_unverified_portal,
        "has_screenshot": has_screenshot,
        "is_auth_url": bool(url_result.get("is_auth_url", False)),
        "auth_keywords": list(url_result.get("auth_keywords", [])),
        "has_login_form_cues": vision_result.get("has_login_form_cues"),
        "login_cues_detected": list(vision_result.get("login_cues_detected", [])),
        "warning": (
            "HIGH RISK / SUSPICIOUS: Unverified Credential Harvesting Portal."
            if is_unverified_portal
            else None
        ),
    }

    threat_score = compute_threat_score(
        risk_level=fusion_result["risk_level"],
        url_score=float(url_result.get("score", 0)),
        urgency_score=float(fusion_result["urgency_score"]),
        ocr_urgency_score=float(ocr_summary["ocr_urgency_score"]),
        is_spoofed_brand=(
            (detected_brand is not None and url_result.get("domain_match") is False)
            or (cleaned_claimed_brand is not None and brand_verification.get("claimed_domain_match") is False)
        ),
        is_unverified_portal=is_unverified_portal,
    )
    recommended_action = compute_recommended_action(
        risk_level=fusion_result["risk_level"],
        brand_verification_status=brand_verification.get("status", "NOT_PROVIDED"),
        is_unverified_portal=is_unverified_portal,
        ocr_risk_indicators=ocr_summary["risk_indicators"],
    )

    payload = {
        "overall_verdict": fusion_result["overall_verdict"],
        "risk_level": fusion_result["risk_level"],
        "threat_score": threat_score,
        "recommended_action": recommended_action,
        "classification_label": fusion_result.get("classification_label"),
        "threat_summary": fusion_result["threat_summary"],
        "ai_engine": fusion_result["ai_engine"],
        "brand_detected": detected_brand,
        "claimed_brand": cleaned_claimed_brand,
        "domain_match": url_result.get("domain_match"),
        "claimed_domain_match": brand_verification.get("claimed_domain_match"),
        "brand_verification_status": brand_verification.get("status"),
        "unverified_login_portal": is_unverified_portal,
        "urgency_score": fusion_result["urgency_score"],
        "is_phishing_text": fusion_result["is_phishing_text"],
        "vision": vision_result,
        "ocr_analysis": ocr_summary,
        "brand_verification": brand_verification,
        "login_portal_detection": login_portal_detection,
        "url_analysis": url_result,
        "email_analysis": email_result,
        "fusion": fusion_result,
    }
    if record_history:
        return record_scan_history(payload)
    return payload


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Report API readiness and local model availability."""
    integrity = get_system_integrity()
    return {
        "status": "ok",
        "service": "Phishing Detection Engine API",
        "logo_model_available": integrity["yolov8_ready"],
        "integrity": integrity,
    }


@app.get("/history")
def get_scan_history(
    limit: int = Query(default=100, ge=1, le=500),
    search: str = Query(default=""),
) -> list[dict[str, Any]]:
    """Return persisted scan history records."""
    return list_scan_history(limit=limit, search=search)


@app.get("/history/{scan_id}")
def get_scan_detail(scan_id: str) -> dict[str, Any]:
    """Return a full persisted scan report by scan_id."""
    record = get_scan_by_id(scan_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")
    return record


@app.get("/samples")
def get_test_samples() -> list[dict[str, Any]]:
    """Return built-in benchmark cases for quick analyst testing."""
    samples_path = resolve_test_samples_path()
    if samples_path is None:
        return []
    return json.loads(samples_path.read_text(encoding="utf-8"))


@app.post("/analyze")
async def analyze_submission(
    email_text: str = Form(""),
    url: str = Form(""),
    sender_email: Optional[str] = Form(None),
    claimed_brand: Optional[str] = Form(None),
    capture_screenshot: bool = Form(False),
    confidence: float = Form(0.25),
    screenshot: Optional[UploadFile] = File(None),
) -> dict[str, Any]:
    """Analyze an email message, URL, claimed brand, and webpage screenshot for phishing and brand spoofing."""
    has_screenshot = screenshot is not None and bool(screenshot.filename)
    if not email_text.strip() and not url.strip() and not has_screenshot:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one input: email_text, url, or screenshot.",
        )

    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(status_code=400, detail="confidence must be between 0.0 and 1.0.")

    temp_image_path: Optional[Path] = None
    captured_b64: Optional[str] = None
    capture_error: Optional[str] = None

    try:
        if has_screenshot and screenshot is not None:
            raw_bytes = await screenshot.read()
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded screenshot file is empty.")
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=400, detail="Uploaded screenshot exceeds 10 MB limit.")

            suffix = Path(screenshot.filename or "upload.png").suffix.lower()
            if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                suffix = ".png"

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(raw_bytes)
                temp_image_path = Path(tmp_file.name)
        elif capture_screenshot and url.strip():
            temp_image_path, capture_error = await capture_url_screenshot(url)
            if temp_image_path is not None and temp_image_path.is_file():
                captured_b64 = base64.b64encode(temp_image_path.read_bytes()).decode("ascii")

        try:
            return await run_in_threadpool(
                run_multimodal_pipeline,
                email_text=email_text,
                url=url,
                sender_email=sender_email,
                claimed_brand=claimed_brand,
                image_path=temp_image_path,
                confidence=confidence,
                captured_screenshot_base64=captured_b64,
                capture_error=capture_error,
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid screenshot image: {exc}") from exc
    finally:
        if temp_image_path is not None and temp_image_path.exists():
            os.unlink(temp_image_path)

