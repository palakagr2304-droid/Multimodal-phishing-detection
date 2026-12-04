"""
Unit and Integration Tests for Multimodal Phishing Detection Engine.
Covers Member 1 (URL & Image Analyzers) and Member 2 (Email NLP Classifier & AI Fusion Engine).
"""

import unittest
import pytest
from PIL import Image

from modules.url_analyzer import analyze_url
from modules.image_analyzer import analyze_image, load_class_names
from modules.email_analyzer import EmailAnalyzer, analyze_email_text
from modules.fusion_engine import FusionEngine, generate_threat_report


# =====================================================================
# Member 1 Tests: URL & Brand Logo Analyzers
# =====================================================================

class URLAnalyzerTests(unittest.TestCase):
    def test_google_subdomain_matches(self):
        result = analyze_url("https://accounts.google.com/login", "Google")
        self.assertEqual(result["registered_domain"], "google.com")
        self.assertIs(result["domain_match"], True)

    def test_lookalike_domain_does_not_match(self):
        result = analyze_url("https://google.com.evil.com/login", "Google")
        self.assertEqual(result["registered_domain"], "evil.com")
        self.assertIs(result["domain_match"], False)

    def test_hostname_without_scheme(self):
        result = analyze_url("login.example.co.uk")
        self.assertEqual(result["registered_domain"], "example.co.uk")
        self.assertIsNone(result["domain_match"])

    def test_unknown_brand_is_not_compared(self):
        result = analyze_url("https://example.com", "Acme")
        self.assertIsNone(result["domain_match"])
        self.assertEqual(result["official_domains"], [])

    def test_empty_input_is_handled(self):
        result = analyze_url("")
        self.assertIn("No URL string supplied", result["indicators"])

    def test_malformed_ipv6_url_is_handled(self):
        result = analyze_url("http://[::1", "Google")
        self.assertIsNone(result["domain_match"])
        self.assertIn("Could not parse a hostname", result["indicators"])


def test_url_analysis_does_not_need_network_access():
    result = analyze_url("https://login.microsoft.com/account")
    assert result["hostname"] == "login.microsoft.com"


def test_registered_domain_is_extracted():
    result = analyze_url("https://login.microsoft.com/account")
    assert result["registered_domain"] == "microsoft.com"


def test_domain_mismatch_for_spoofed_brand():
    match = analyze_url("https://microsoft.com/login", "Microsoft")
    mismatch = analyze_url("https://microsoft-login-verify.com", "Microsoft")
    assert match["domain_match"] is True
    assert mismatch["domain_match"] is False


def test_analyze_url_handoff_shape():
    result = analyze_url("https://microsoft-login-verify.com", "Microsoft")
    assert result["detected_brand"] == "Microsoft"
    assert result["hostname"] == "microsoft-login-verify.com"
    assert result["registered_domain"] == "microsoft-login-verify.com"
    assert result["domain_match"] is False
    assert "does not match" in result["indicators"][0]


def test_logo_classes_are_loaded_in_order():
    assert load_class_names() == [
        "Google",
        "Microsoft",
        "Okta",
        "PayPal",
        "Amazon",
        "Netflix",
        "Apple",
    ]


def test_image_analyzer_returns_empty_result_until_model_exists(tmp_path):
    image_path = tmp_path / "screenshot.png"
    Image.new("RGB", (120, 80), "white").save(image_path)

    result = analyze_image(image_path, model_path=None)

    assert result["model_status"] == "not_loaded"
    assert result["detections"] == []
    assert result["image"]["width"] == 120


# =====================================================================
# Member 2 Tests: Email NLP Urgency & Fusion Engine
# =====================================================================

def test_email_analyzer_phishing_detection():
    analyzer = EmailAnalyzer()
    analyzer.analyze_email("Warmup test input.")

    sample_phishing = (
        "URGENT: Your Microsoft 365 account will be suspended within 24 hours. "
        "Immediate action required! Click here to verify your credentials and reset password now."
    )
    result = analyzer.analyze_email(sample_phishing)

    assert result["is_phishing_text"] is True
    assert result["urgency_score"] >= 0.70
    assert "credential_harvesting_prompt" in result["detected_cues"]
    assert result["latency_ms"] < 150.0, f"Latency {result['latency_ms']}ms exceeded limit!"


def test_email_analyzer_benign_text():
    analyzer = EmailAnalyzer()
    sample_safe = (
        "Hi team, just sharing the notes from our weekly engineering sync. "
        "Have a wonderful weekend and let me know if you need any adjustments to the schedule."
    )
    result = analyzer.analyze_email(sample_safe)

    assert result["is_phishing_text"] is False
    assert result["urgency_score"] < 0.40


def test_fusion_engine_brand_spoofing_threat():
    fusion = FusionEngine()
    report = fusion.fuse_and_explain(
        brand_detected="Microsoft",
        domain_match=False,
        urgency_score=0.94,
        is_phishing_text=True,
        target_url="https://login-microsoft-security-notice.com/auth"
    )

    assert "is_phishing_text" in report
    assert "urgency_score" in report
    assert "threat_summary" in report

    assert report["is_phishing_text"] is True
    assert report["urgency_score"] == 0.94
    assert report["risk_level"] == "CRITICAL"
    assert report["overall_verdict"] == "PHISHING"
    assert "Microsoft" in report["threat_summary"]
    assert len(report["threat_summary"].split(".")) >= 3


def test_fusion_engine_benign_case():
    fusion = FusionEngine()
    report = fusion.fuse_and_explain(
        brand_detected=None,
        domain_match=True,
        urgency_score=0.10,
        is_phishing_text=False
    )

    assert report["is_phishing_text"] is False
    assert report["urgency_score"] == 0.10
    assert report["risk_level"] == "LOW"
    assert report["overall_verdict"] == "BENIGN"


def test_end_to_end_multimodal_integration():
    """End-to-end test connecting all modules: Member 1 URL + Member 2 Email + Fusion."""
    email_text = (
        "Security Alert: Suspicious login activity detected on your PayPal account. "
        "Act now within 24 hours to verify identity."
    )
    nlp_result = analyze_email_text(email_text)

    # Member 1 URL analysis on spoofed PayPal link
    url_result = analyze_url("https://paypal-verify-alert.com/login", detected_brand="PayPal")

    # Multimodal Threat Report handoff
    handoff = generate_threat_report(
        brand_detected=url_result["detected_brand"],
        domain_match=url_result["domain_match"],
        urgency_score=nlp_result["urgency_score"],
        is_phishing_text=nlp_result["is_phishing_text"],
        target_url=url_result["url"]
    )

    assert handoff["is_phishing_text"] is True
    assert handoff["urgency_score"] >= 0.70
    assert handoff["domain_match"] is False
    assert handoff["risk_level"] == "CRITICAL"
    assert handoff["overall_verdict"] == "PHISHING"
    assert "threat_summary" in handoff
    assert "PayPal" in handoff["threat_summary"]


# =====================================================================
# Member 3 Tests: FastAPI Backend & Streamlit Dashboard Helpers
# =====================================================================

def test_health_and_samples_endpoints():
    from fastapi.testclient import TestClient
    from backend import app

    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    samples_resp = client.get("/samples")
    assert samples_resp.status_code == 200
    assert isinstance(samples_resp.json(), list)
    assert len(samples_resp.json()) >= 6


def test_analyze_endpoint_rejects_empty_payload():
    from fastapi.testclient import TestClient
    from backend import app

    client = TestClient(app)
    response = client.post("/analyze", data={"email_text": "   ", "url": ""})
    assert response.status_code == 400


def test_analyze_endpoint_phishing_with_screenshot(tmp_path):
    import io
    from fastapi.testclient import TestClient
    from backend import app

    buf = io.BytesIO()
    Image.new("RGB", (160, 90), "white").save(buf, format="PNG")
    buf.seek(0)

    client = TestClient(app)
    response = client.post(
        "/analyze",
        data={
            "email_text": (
                "URGENT: Your Microsoft 365 account will be suspended within 24 hours. "
                "Immediate action required: verify your credentials now."
            ),
            "url": "https://microsoft-login-verify.com/auth",
            "sender_email": "alerts@microsoft-login-verify.com",
        },
        files={"screenshot": ("landing.png", buf, "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["overall_verdict"] == "PHISHING"
    assert payload["risk_level"] in {"HIGH", "CRITICAL"}
    assert payload["is_phishing_text"] is True
    assert payload["urgency_score"] >= 0.70
    assert payload["vision"]["image"]["width"] == 160
    assert payload["url_analysis"]["registered_domain"] == "microsoft-login-verify.com"
    assert len(payload["email_analysis"]["matched_keywords"]) >= 1
    assert payload["threat_summary"]


def test_analyze_endpoint_with_mocked_brand_spoofing(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    import backend

    def fake_analyze_image(image_path, *, confidence=0.25):
        return {
            "brand_detected": "Microsoft",
            "confidence": 0.94,
            "bbox": [10.0, 20.0, 110.0, 60.0],
            "detections": [
                {
                    "brand_detected": "Microsoft",
                    "confidence": 0.94,
                    "bbox": [10.0, 20.0, 110.0, 60.0],
                    "class_id": 1,
                }
            ],
            "classes": ["Google", "Microsoft"],
            "image": {"width": 160, "height": 90, "format": "PNG", "mode": "RGB"},
            "model_path": "models/brand_logo_detector.int8.onnx",
            "model_status": "ready",
        }

    monkeypatch.setattr(backend, "analyze_image", fake_analyze_image)

    buf = io.BytesIO()
    Image.new("RGB", (160, 90), "white").save(buf, format="PNG")
    buf.seek(0)

    client = TestClient(backend.app)
    response = client.post(
        "/analyze",
        data={
            "email_text": "URGENT: Verify your password immediately or account will be locked.",
            "url": "https://micros0ft-login-verify.com/auth",
        },
        files={"screenshot": ("spoof.png", buf, "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["brand_detected"] == "Microsoft"
    assert payload["domain_match"] is False
    assert payload["risk_level"] == "CRITICAL"
    assert payload["overall_verdict"] == "PHISHING"


def test_analyze_endpoint_benign_submission():
    from fastapi.testclient import TestClient
    from backend import app

    client = TestClient(app)
    response = client.post(
        "/analyze",
        data={
            "email_text": "Hi team, sharing notes from our weekly engineering sync. Have a great week!",
            "url": "https://www.python.org/blogs",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["overall_verdict"] == "BENIGN"
    assert payload["risk_level"] == "LOW"
    assert payload["is_phishing_text"] is False


def test_dashboard_helpers_alert_bbox_and_highlighting():
    from app import (
        classify_alert_style,
        draw_detections_on_image,
        render_highlighted_email_html,
    )

    crit_alert = classify_alert_style("CRITICAL", "PHISHING")
    assert crit_alert["tone"] == "red"
    portal_alert = classify_alert_style("HIGH", "SUSPICIOUS", unverified_login_portal=True)
    assert portal_alert["tone"] == "red"
    assert "Unverified Credential Harvesting Portal" in portal_alert["title"]
    med_alert = classify_alert_style("MEDIUM", "SUSPICIOUS")
    assert med_alert["tone"] == "yellow"
    low_alert = classify_alert_style("LOW", "BENIGN")
    assert low_alert["tone"] == "green"
    assert len({crit_alert["border"], portal_alert["border"], med_alert["border"], low_alert["border"]}) == 4

    base_img = Image.new("RGB", (200, 120), "white")
    annotated = draw_detections_on_image(
        base_img,
        [{"brand_detected": "Microsoft", "confidence": 0.92, "bbox": [20, 20, 120, 80]}],
        domain_match=False,
    )
    assert annotated.size == (200, 120)
    assert annotated.tobytes() != base_img.tobytes()

    html_out = render_highlighted_email_html(
        "URGENT <script>alert(1)</script>: verify your password within 24 hours."
    )
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "<mark " in html_out


def test_unverified_login_portal_visual_rule(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    import backend

    def fake_no_logo_with_login_cues(image_path, *, confidence=0.25):
        return {
            "brand_detected": None,
            "confidence": None,
            "bbox": None,
            "detections": [],
            "classes": ["Google", "Microsoft", "Okta", "PayPal", "Amazon", "Netflix", "Apple"],
            "image": {"width": 160, "height": 90, "format": "PNG", "mode": "RGB"},
            "model_path": "models/brand_logo_detector.int8.onnx",
            "model_status": "ready",
            "ocr_available": True,
            "login_cues_detected": ["sign in", "password"],
            "has_login_form_cues": True,
        }

    monkeypatch.setattr(backend, "analyze_image", fake_no_logo_with_login_cues)

    buf = io.BytesIO()
    Image.new("RGB", (160, 90), "white").save(buf, format="PNG")
    buf.seek(0)

    client = TestClient(backend.app)
    response = client.post(
        "/analyze",
        data={
            "email_text": "",
            "url": "https://nexapay-portal.com/login",
        },
        files={"screenshot": ("nexapay.png", buf, "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["brand_detected"] is None
    assert payload["unverified_login_portal"] is True
    assert payload["risk_level"] == "HIGH"
    assert payload["overall_verdict"] == "SUSPICIOUS"
    assert "A login portal screenshot was submitted for an unverified domain." in payload["url_analysis"]["indicators"]
    assert "A login portal screenshot was submitted for an unverified domain" in payload["threat_summary"]


def test_official_login_url_does_not_trigger_unverified_portal(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    import backend

    def fake_no_logo_detected(image_path, *, confidence=0.25):
        return {
            "brand_detected": None,
            "confidence": None,
            "bbox": None,
            "detections": [],
            "classes": ["Google", "Microsoft"],
            "image": {"width": 160, "height": 90, "format": "PNG", "mode": "RGB"},
            "model_path": "models/brand_logo_detector.int8.onnx",
            "model_status": "ready",
            "ocr_available": False,
            "login_cues_detected": [],
            "has_login_form_cues": None,
        }

    monkeypatch.setattr(backend, "analyze_image", fake_no_logo_detected)

    buf = io.BytesIO()
    Image.new("RGB", (160, 90), "white").save(buf, format="PNG")
    buf.seek(0)

    client = TestClient(backend.app)
    response = client.post(
        "/analyze",
        data={
            "email_text": "",
            "url": "https://accounts.google.com/login",
        },
        files={"screenshot": ("google.png", buf, "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["unverified_login_portal"] is False
    assert payload["risk_level"] == "LOW"
    assert payload["overall_verdict"] == "BENIGN"


def test_url_auth_keyword_matching_and_boundary_safety():
    matched = analyze_url("https://nexapay-portal.com/login?step=verify")
    assert matched["is_auth_url"] is True
    assert matched["auth_keywords"] == ["portal", "login", "verify"]
    assert matched["is_verified_official_domain"] is False

    non_auth = analyze_url("https://example.org/insecure-docs")
    assert non_auth["is_auth_url"] is False
    assert non_auth["auth_keywords"] == []

    official = analyze_url("https://login.microsoftonline.com/common")
    assert official["is_auth_url"] is True
    ms_official = analyze_url("https://accounts.google.com/login")
    assert ms_official["is_verified_official_domain"] is True


def test_fusion_unknown_brand_safeguards():
    fusion = FusionEngine()

    # 1. Clean HTTPS auth URL + screenshot (without OCR/urgency/HTTP red flags) -> SUSPICIOUS (MEDIUM), not PHISHING
    clean_portal = fusion.fuse_and_explain(
        brand_detected=None,
        domain_match=None,
        urgency_score=0.0,
        is_phishing_text=False,
        target_url="https://regional-bank.com/login",
        url_score=15,
        has_screenshot=True,
        registered_domain="regional-bank.com",
        has_login_form_cues=None,
    )
    assert clean_portal["unverified_login_portal"] is True
    assert clean_portal["risk_level"] == "MEDIUM"
    assert clean_portal["overall_verdict"] == "SUSPICIOUS"

    # 2. Non-auth URL on unknown domain with screenshot -> BENIGN
    non_auth_page = fusion.fuse_and_explain(
        brand_detected=None,
        domain_match=None,
        urgency_score=0.0,
        is_phishing_text=False,
        target_url="https://regional-bank.com/about",
        url_score=0,
        has_screenshot=True,
        registered_domain="regional-bank.com",
    )
    assert non_auth_page["unverified_login_portal"] is False
    assert non_auth_page["risk_level"] == "LOW"
    assert non_auth_page["overall_verdict"] == "BENIGN"

    # 3. Auth URL without screenshot -> not flagged as unverified login portal
    no_screenshot = fusion.fuse_and_explain(
        brand_detected=None,
        domain_match=None,
        urgency_score=0.0,
        is_phishing_text=False,
        target_url="https://regional-bank.com/login",
        url_score=15,
        has_screenshot=False,
        registered_domain="regional-bank.com",
    )
    assert no_screenshot["unverified_login_portal"] is False
    assert no_screenshot["overall_verdict"] == "BENIGN"

    # 4. OCR ran and confirmed no login-form cues on screenshot -> BENIGN
    non_login_image = fusion.fuse_and_explain(
        brand_detected=None,
        domain_match=None,
        urgency_score=0.0,
        is_phishing_text=False,
        target_url="https://regional-bank.com/login",
        url_score=15,
        has_screenshot=True,
        registered_domain="regional-bank.com",
        has_login_form_cues=False,
    )
    assert non_login_image["unverified_login_portal"] is False
    assert non_login_image["overall_verdict"] == "BENIGN"


def test_image_analyzer_visual_login_cues(tmp_path, monkeypatch):
    import sys
    import types

    image_path = tmp_path / "login_page.png"
    Image.new("RGB", (140, 90), "white").save(image_path)

    fake_pytesseract = types.SimpleNamespace(
        image_to_string=lambda _img: (
            "Google Account Security\n"
            "Verify your password\n"
            "Account suspended - Urgent action required\n"
            "Sign In"
        )
    )
    monkeypatch.setitem(sys.modules, "pytesseract", fake_pytesseract)

    result = analyze_image(image_path, model_path=None)
    assert result["ocr_available"] is True
    assert result["ocr_engine"] == "tesseract"
    assert result["has_login_form_cues"] is True
    assert "sign in" in result["login_cues_detected"]
    ocr_analysis = result["ocr_analysis"]
    assert ocr_analysis["ocr_result_label"] == "SUSPICIOUS"
    assert "Password verification request" in ocr_analysis["risk_indicators"]
    assert "Account suspension warning" in ocr_analysis["risk_indicators"]
    assert "Urgent action required" in ocr_analysis["risk_indicators"]


def test_ocr_extraction_failure_graceful_fallback(tmp_path, monkeypatch):
    import sys
    import types

    image_path = tmp_path / "broken_ocr.png"
    Image.new("RGB", (140, 90), "white").save(image_path)

    def raise_ocr_error(_img):
        raise RuntimeError("tesseract binary not found")

    monkeypatch.setitem(
        sys.modules,
        "pytesseract",
        types.SimpleNamespace(image_to_string=raise_ocr_error),
    )
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)

    result = analyze_image(image_path, model_path=None)
    assert result["ocr_available"] is False
    assert result["ocr_engine"] == "unavailable"
    assert result["extracted_text"] == ""
    assert result["has_login_form_cues"] is None
    assert result["ocr_analysis"]["ocr_result_label"] == "EMPTY"


def test_claimed_brand_verification_mismatched_trusted_and_unknown():
    from fastapi.testclient import TestClient
    import backend

    client = TestClient(backend.app)

    # 1. Known brand with mismatched domain -> CRITICAL / BRAND SPOOFING SUSPECTED
    spoof_resp = client.post(
        "/analyze",
        data={
            "email_text": "",
            "url": "https://secure-paypal-login-example.com/auth",
            "claimed_brand": "PayPal",
        },
    )
    assert spoof_resp.status_code == 200
    spoof_data = spoof_resp.json()
    assert spoof_data["claimed_brand"] == "PayPal"
    assert spoof_data["claimed_domain_match"] is False
    assert spoof_data["brand_verification_status"] == "BRAND_SPOOFING_SUSPECTED"
    assert spoof_data["risk_level"] == "CRITICAL"
    assert spoof_data["classification_label"] == "CRITICAL / BRAND SPOOFING SUSPECTED"
    assert (
        spoof_data["brand_verification"]["reason"]
        == "The domain does not match the trusted official PayPal domain."
    )

    # 2. Trusted brand with official domain -> VERIFIED, LOW / BENIGN
    valid_resp = client.post(
        "/analyze",
        data={
            "email_text": "",
            "url": "https://www.paypal.com/signin",
            "claimed_brand": "PayPal",
        },
    )
    assert valid_resp.status_code == 200
    valid_data = valid_resp.json()
    assert valid_data["claimed_domain_match"] is True
    assert valid_data["brand_verification_status"] == "VERIFIED"
    assert valid_data["risk_level"] == "LOW"
    assert valid_data["overall_verdict"] == "BENIGN"

    # 3. Unknown claimed brand without malicious signals -> UNVERIFIED_BRAND, not auto-malicious
    unknown_resp = client.post(
        "/analyze",
        data={
            "email_text": "",
            "url": "https://nexapay.example.com/dashboard",
            "claimed_brand": "NexaPay",
        },
    )
    assert unknown_resp.status_code == 200
    unknown_data = unknown_resp.json()
    assert unknown_data["claimed_domain_match"] is None
    assert unknown_data["brand_verification_status"] == "UNVERIFIED_BRAND"
    assert unknown_data["risk_level"] == "LOW"
    assert unknown_data["overall_verdict"] == "BENIGN"

    # 4. Missing optional brand input works cleanly
    missing_brand_resp = client.post(
        "/analyze",
        data={
            "email_text": "Weekly engineering update notes.",
            "url": "https://www.python.org/blogs",
        },
    )
    assert missing_brand_resp.status_code == 200
    assert missing_brand_resp.json()["brand_verification_status"] == "NOT_PROVIDED"


def test_ocr_phishing_text_end_to_end_via_analyze(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    import backend

    def fake_ocr_phishing_image(image_path, *, confidence=0.25):
        return {
            "brand_detected": None,
            "confidence": None,
            "bbox": None,
            "detections": [],
            "classes": ["Google", "Microsoft", "Okta", "PayPal", "Amazon", "Netflix", "Apple"],
            "image": {"width": 180, "height": 120, "format": "PNG", "mode": "RGB"},
            "model_path": "models/brand_logo_detector.int8.onnx",
            "model_status": "ready",
            "ocr_available": True,
            "ocr_engine": "tesseract",
            "ocr_error": None,
            "extracted_text": (
                "Google Account Security\nVerify your password\n"
                "Account suspended\nUrgent action required"
            ),
            "ocr_analysis": {
                "extracted_text": (
                    "Google Account Security\nVerify your password\n"
                    "Account suspended\nUrgent action required"
                ),
                "ocr_urgency_score": 0.90,
                "is_suspicious_ocr_text": True,
                "risk_indicators": [
                    "Password verification request",
                    "Account suspension warning",
                    "Urgent action required",
                ],
                "urgency_indicators": ["Account suspension warning", "Urgent action required"],
                "credential_indicators": ["Password verification request"],
                "matched_phrases": ["Verify your password", "Account suspended", "Urgent action required"],
                "ocr_result_label": "SUSPICIOUS",
            },
            "login_cues_detected": ["verify your password"],
            "has_login_form_cues": True,
        }

    monkeypatch.setattr(backend, "analyze_image", fake_ocr_phishing_image)

    buf = io.BytesIO()
    Image.new("RGB", (180, 120), "white").save(buf, format="PNG")
    buf.seek(0)

    client = TestClient(backend.app)
    response = client.post(
        "/analyze",
        data={
            "email_text": "",
            "url": "https://portal-update-example.com/verify",
        },
        files={"screenshot": ("ocr_scam.png", buf, "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["ocr_analysis"]["ocr_result_label"] == "SUSPICIOUS"
    assert "Password verification request" in payload["ocr_analysis"]["risk_indicators"]
    assert payload["risk_level"] == "HIGH"
    assert payload["overall_verdict"] == "PHISHING"
    assert "OCR inspection" in payload["threat_summary"]


def test_onnx_logo_detector_runs_and_respects_confidence_threshold(tmp_path):
    from PIL import ImageDraw

    image_path = tmp_path / "microsoft_wordmark.png"
    img = Image.new("RGB", (320, 320), "white")
    draw = ImageDraw.Draw(img)
    draw.text((80, 140), "Microsoft", fill="black")
    img.save(image_path)

    strict_res = analyze_image(image_path, confidence=0.95)
    sensitive_res = analyze_image(image_path, confidence=0.10)

    assert strict_res["model_status"] == "ready"
    assert sensitive_res["model_status"] == "ready"
    assert len(strict_res["detections"]) <= len(sensitive_res["detections"])
    assert len(sensitive_res["detections"]) >= 1
    for det in sensitive_res["detections"]:
        assert det["confidence"] >= 0.10
        assert len(det["bbox"]) == 4


def test_ocr_brand_mention_auto_verification_for_expanded_brands(monkeypatch):
    import io
    from fastapi.testclient import TestClient
    import backend
    from modules.url_analyzer import extract_brand_mentions

    assert "Chase" in extract_brand_mentions("Welcome to Chase Online Banking")
    assert "HDFC Bank" in extract_brand_mentions("HDFC Bank NetBanking Login")
    assert "DocuSign" in extract_brand_mentions("Review your DocuSign document")
    assert "UPS" not in extract_brand_mentions("Daily sign ups and follow ups")
    assert "UPS" in extract_brand_mentions("UPS Delivery Notice")

    def fake_chase_ocr_image(image_path, *, confidence=0.25):
        return {
            "brand_detected": None,
            "confidence": None,
            "bbox": None,
            "detections": [],
            "classes": ["Google", "Microsoft", "Okta", "PayPal", "Amazon", "Netflix", "Apple"],
            "image": {"width": 200, "height": 120, "format": "PNG", "mode": "RGB"},
            "model_path": "models/brand_logo_detector.int8.onnx",
            "model_status": "ready",
            "ocr_available": True,
            "ocr_engine": "rapidocr",
            "ocr_error": None,
            "extracted_text": "Chase Online Banking\nSign In\nVerify your password",
            "ocr_brand_mentions": ["Chase"],
            "ocr_analysis": {
                "extracted_text": "Chase Online Banking\nSign In\nVerify your password",
                "ocr_brand_mentions": ["Chase"],
                "ocr_urgency_score": 0.50,
                "is_suspicious_ocr_text": True,
                "risk_indicators": ["Password verification request"],
                "urgency_indicators": [],
                "credential_indicators": ["Password verification request"],
                "matched_phrases": ["Verify your password"],
                "ocr_result_label": "SUSPICIOUS",
            },
            "login_cues_detected": ["sign in", "verify your password"],
            "has_login_form_cues": True,
        }

    monkeypatch.setattr(backend, "analyze_image", fake_chase_ocr_image)

    buf = io.BytesIO()
    Image.new("RGB", (200, 120), "white").save(buf, format="PNG")
    buf.seek(0)

    client = TestClient(backend.app)
    resp = client.post(
        "/analyze",
        data={
            "email_text": "",
            "url": "https://chase-verify-portal.com/login",
        },
        files={"screenshot": ("chase.png", buf, "image/png")},
    )

    assert resp.status_code == 200
    payload = resp.json()
    assert payload["claimed_brand"] == "Chase"
    assert payload["claimed_domain_match"] is False
    assert payload["brand_verification_status"] == "BRAND_SPOOFING_SUSPECTED"
    assert payload["risk_level"] == "CRITICAL"
    assert payload["overall_verdict"] == "PHISHING"
    assert "Chase" in payload["ocr_analysis"]["ocr_brand_mentions"]


if __name__ == "__main__":
    unittest.main()
