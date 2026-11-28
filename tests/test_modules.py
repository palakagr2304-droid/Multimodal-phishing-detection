
"""
Unit and Integration Tests for Multimodal Phishing Detection Engine.
Member 2 Test Suite: NLP Classifier & AI Fusion Narrator.
"""

import pytest
from modules.email_analyzer import EmailAnalyzer, analyze_email_text
from modules.fusion_engine import FusionEngine, generate_threat_report


def test_email_analyzer_phishing_detection():
    analyzer = EmailAnalyzer()
    # Warmup inference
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
    # Telemetry corresponding to user's specification:
    # brand_detected: "Microsoft", domain_match: False, urgency_score: 0.94
    report = fusion.fuse_and_explain(
        brand_detected="Microsoft",
        domain_match=False,
        urgency_score=0.94,
        is_phishing_text=True,
        target_url="https://login-microsoft-security-notice.com/auth"
    )

    # Check required handoff keys
    assert "is_phishing_text" in report
    assert "urgency_score" in report
    assert "threat_summary" in report

    assert report["is_phishing_text"] is True
    assert report["urgency_score"] == 0.94
    assert report["risk_level"] == "CRITICAL"
    assert report["overall_verdict"] == "PHISHING"
    assert "Microsoft" in report["threat_summary"]
    assert len(report["threat_summary"].split(".")) >= 3  # 3-4 sentence explanation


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


def test_end_to_end_member2_pipeline():
    """End-to-end test connecting email analyzer directly into fusion engine."""
    email_text = "Security Alert: Suspicious login activity detected on your PayPal account. Act now within 24 hours to verify identity."
    nlp_result = analyze_email_text(email_text)

    # Simulate Member 1 output
    simulated_vision_brand = "PayPal"
    simulated_domain_match = False

    handoff = generate_threat_report(
        brand_detected=simulated_vision_brand,
        domain_match=simulated_domain_match,
        urgency_score=nlp_result["urgency_score"],
        is_phishing_text=nlp_result["is_phishing_text"]
    )

    assert handoff["is_phishing_text"] is True
    assert handoff["urgency_score"] >= 0.70
    assert "threat_summary" in handoff
    assert "PayPal" in handoff["threat_summary"]
