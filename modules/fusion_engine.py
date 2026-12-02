"""
Multimodal Fusion Engine & AI Threat Narrator
Domain 3: Cybersecurity & Threat Intelligence - Multimodal Phishing Detection Engine

Member 2 Ownership:
- Combines multimodal signals:
    - Member 1 Vision: brand_detected (e.g. 'Microsoft'), domain_match (e.g. False)
    - Member 2 NLP: urgency_score (e.g. 0.94), is_phishing_text (e.g. True)
- Prompts a local SLM via Ollama (Qwen-2.5-3B-Instruct or Phi-3-Mini) to explain why the email/page is a scam.
- Hands off structured verdict and 3-4 sentence plain-English threat summary to the team.
"""

import os
import json
from typing import Dict, Any, Optional, List
import requests

from modules.url_analyzer import ALL_OFFICIAL_DOMAINS, extract_auth_keywords


class FusionEngine:
    """
    Multimodal threat fusion engine and local SLM narrator.
    Synthesizes visual brand detection, domain integrity, and text urgency cues
    into an explainable cybersecurity report using local Ollama (Qwen-2.5-3B / Phi-3).
    """

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        primary_model: str = "qwen2.5:3b",
        fallback_model: str = "phi3:mini",
        timeout: float = 6.0,
    ):
        self.ollama_host = os.getenv("OLLAMA_HOST", ollama_host)
        self.primary_model = os.getenv("OLLAMA_MODEL", primary_model)
        self.fallback_model = fallback_model
        self.timeout = timeout

    def _is_ollama_available(self) -> bool:
        """Checks if local Ollama daemon is reachable."""
        try:
            resp = requests.get(f"{self.ollama_host}/api/tags", timeout=1.5)
            return resp.status_code == 200
        except Exception:
            return False

    def _build_prompt(
        self,
        brand_detected: Optional[str],
        domain_match: Optional[bool],
        urgency_score: float,
        is_phishing_text: bool,
        sender_email: Optional[str] = None,
        target_url: Optional[str] = None,
        is_unverified_login_portal: bool = False,
        claimed_brand: Optional[str] = None,
        claimed_domain_match: Optional[bool] = None,
        ocr_text: Optional[str] = None,
        ocr_risk_indicators: Optional[List[str]] = None,
    ) -> str:
        """Constructs an instruction prompt for the local SLM."""
        brand_str = brand_detected if brand_detected else "Unknown / None"
        domain_str = "Matched (Authentic)" if domain_match else "Mismatch / Spoofed (Unauthentic)"
        if domain_match is None:
            domain_str = "Not Applicable / Unspecified"

        prompt = (
            "You are an expert cybersecurity SOC analyst. Analyze the following security detection telemetry "
            "and explain why this email/page is a scam in 3 to 4 concise, clear sentences. Focus on brand spoofing, "
            "fake urgency manipulation, and credential harvesting risks. Do not use bullet points or introductory filler.\n\n"
            "TELEMETRY DATA:\n"
            f"- Brand Detected via Logo OCR/Vision: {brand_str}\n"
            f"- Domain Authentication Match: {domain_str}\n"
            f"- NLP Psychological Urgency Score: {urgency_score:.2f} / 1.00\n"
            f"- NLP Phishing Intent: {'High Phishing Probability' if is_phishing_text else 'Low / Benign'}\n"
        )

        if claimed_brand:
            claimed_status = (
                "Matched Official Domain"
                if claimed_domain_match is True
                else ("Mismatch / Spoofing Suspected" if claimed_domain_match is False else "Unverified Unknown Brand")
            )
            prompt += f"- Claimed Brand on Page: {claimed_brand} ({claimed_status})\n"
        if is_unverified_login_portal:
            prompt += (
                "- Visual Portal Signal: A login portal screenshot was submitted for an unverified domain "
                "(possible unknown-brand credential harvesting portal).\n"
            )
        if ocr_risk_indicators:
            prompt += f"- OCR Screenshot Risk Indicators: {', '.join(ocr_risk_indicators)}\n"
        if ocr_text:
            snippet = " ".join(ocr_text.split())[:240]
            prompt += f"- OCR Extracted Screenshot Text: {snippet}\n"
        if sender_email:
            prompt += f"- Sender Header: {sender_email}\n"
        if target_url:
            prompt += f"- Suspicious URL / Link: {target_url}\n"

        prompt += "\nExplain the threat clearly in 3 to 4 sentences:"
        return prompt

    def _call_ollama(self, prompt: str) -> Optional[str]:
        """Calls the local Ollama API to generate the explanation."""
        endpoint = f"{self.ollama_host}/api/generate"

        for model in [self.primary_model, self.fallback_model]:
            try:
                payload = {
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 160,
                        "top_p": 0.9,
                    },
                }
                resp = requests.post(endpoint, json=payload, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    response_text = data.get("response", "").strip()
                    if response_text:
                        return response_text
            except Exception:
                continue
        return None

    def _generate_rule_based_summary(
        self,
        brand_detected: Optional[str],
        domain_match: Optional[bool],
        urgency_score: float,
        is_phishing_text: bool,
        target_url: Optional[str] = None,
        is_suspicious_url: bool = False,
        is_high_risk_url: bool = False,
        is_unverified_login_portal: bool = False,
        claimed_brand: Optional[str] = None,
        claimed_domain_match: Optional[bool] = None,
        registered_domain: Optional[str] = None,
        ocr_risk_indicators: Optional[List[str]] = None,
    ) -> str:
        """
        Expert cybersecurity triage generator used when Ollama is unavailable.
        Produces deterministic, professional 3-4 sentence threat descriptions.
        """
        sentences = []
        brand_name = claimed_brand or brand_detected or "a legitimate corporate service"
        ocr_list = ocr_risk_indicators or []

        if claimed_brand and claimed_domain_match is False:
            domain_label = registered_domain or target_url or "the submitted domain"
            sentences.append(
                f"Brand spoofing suspected: the page claims to represent {claimed_brand}, "
                f"but {domain_label} does not match the trusted official {claimed_brand} domain."
            )
        elif domain_match is False and brand_detected:
            sentences.append(
                f"High-risk brand spoofing detected: the landing page or email visually imitates {brand_name}, "
                f"yet the destination domain fails official brand authentication."
            )
        elif (brand_detected and domain_match is True) or (claimed_brand and claimed_domain_match is True):
            sentences.append(
                f"The communication references {brand_name} and directs to an authenticated official domain."
            )
        elif is_unverified_login_portal:
            sentences.append(
                "Unverified Credential Harvesting Portal: A login portal screenshot was submitted for an unverified domain. "
                "Even though no known big-tech brand logo matched, pairing a webpage screenshot with an authentication URL indicates a potential unknown-brand credential harvesting site."
            )
        elif is_suspicious_url and target_url:
            sentences.append(
                f"Suspicious destination link detected ({target_url}). The URL exhibits deceptive indicators such as unencrypted authentication routing or unauthorized credential harvesting parameters."
            )
        elif urgency_score >= 0.40 or is_phishing_text or ocr_list:
            sentences.append(
                "Suspicious communication detected with indicators of deceptive identity masking."
            )
        else:
            sentences.append(
                "Routine communication analyzed. No significant brand spoofing, deceptive URL patterns, or urgency manipulation cues were detected."
            )

        if ocr_list:
            sentences.append(
                f"OCR inspection of the uploaded screenshot uncovered suspicious credential-harvesting language "
                f"({', '.join(ocr_list[:3])})."
            )

        if urgency_score >= 0.70 or is_phishing_text:
            sentences.append(
                f"The text leverages psychological coercion with an elevated urgency score of {urgency_score:.2f}, "
                "threatening immediate account suspension to panic the recipient into acting impulsively."
            )
        elif urgency_score >= 0.40:
            sentences.append(
                "The message contains social engineering cues designed to solicit user interaction without typical enterprise safeguards."
            )
        elif not is_suspicious_url and not (domain_match is False) and not (claimed_domain_match is False) and not is_unverified_login_portal and not ocr_list:
            sentences.append(
                "The message and destination structure align with expected standard communication patterns."
            )

        if (
            (domain_match is False and brand_detected)
            or (claimed_brand and claimed_domain_match is False)
            or is_phishing_text
            or urgency_score >= 0.65
            or is_high_risk_url
            or is_unverified_login_portal
            or len(ocr_list) >= 2
        ):
            sentences.append(
                "Users should not enter credentials or follow embedded links, as this pattern strongly corresponds to a credential harvesting attack."
            )
        elif is_suspicious_url or ocr_list:
            sentences.append(
                "Exercise caution before entering sensitive credentials on this unverified portal."
            )
        else:
            sentences.append(
                "Standard organizational vigilance is recommended, but no elevated credential harvesting threats were observed."
            )

        return " ".join(sentences)

    def fuse_and_explain(
        self,
        brand_detected: Optional[str],
        domain_match: Optional[bool],
        urgency_score: float,
        is_phishing_text: bool,
        sender_email: Optional[str] = None,
        target_url: Optional[str] = None,
        url_score: float = 0.0,
        url_indicators: Optional[List[str]] = None,
        has_screenshot: bool = False,
        registered_domain: Optional[str] = None,
        has_login_form_cues: Optional[bool] = None,
        claimed_brand: Optional[str] = None,
        claimed_domain_match: Optional[bool] = None,
        brand_verification_status: Optional[str] = None,
        ocr_text: Optional[str] = None,
        ocr_urgency_score: float = 0.0,
        ocr_risk_indicators: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Multimodal Fusion and AI Threat Triage.

        Combines YOLOv8 logo detection, claimed brand verification, URL analysis,
        screenshot login-portal cues, OCR text indicators, and DistilBERT NLP urgency.
        """
        # Multimodal Risk Calculation
        is_visual_spoof = (brand_detected is not None) and (domain_match is False)
        is_claimed_spoof = (claimed_brand is not None) and (claimed_domain_match is False)
        is_spoofed_brand = is_visual_spoof or is_claimed_spoof
        is_high_urgency = urgency_score >= 0.65 or is_phishing_text

        ocr_indicators_list = list(ocr_risk_indicators or [])
        is_ocr_high_risk = (ocr_urgency_score >= 0.65) or (len(ocr_indicators_list) >= 2)
        is_ocr_suspicious = (ocr_urgency_score >= 0.40) or (len(ocr_indicators_list) >= 1)

        # Evaluate URL risk signals
        is_high_risk_url = url_score >= 45.0
        is_suspicious_url = url_score >= 25.0

        auth_terms = extract_auth_keywords(target_url) if target_url else []
        has_auth_terms = bool(auth_terms)
        if target_url:
            t_url = target_url.lower()
            has_http = t_url.startswith("http://")
            if has_http and has_auth_terms:
                is_suspicious_url = True
            if t_url.count("-") >= 3 and has_auth_terms:
                is_high_risk_url = True

        # Unverified Login Portal Visual Rule:
        # Combine screenshot + auth URL on a non-official domain without treating non-login images as portals
        domain_key = (registered_domain or "").strip().casefold()
        is_known_official_domain = domain_key in ALL_OFFICIAL_DOMAINS
        visual_portal_confirmed = has_screenshot and (
            (has_login_form_cues is not False) or is_ocr_suspicious
        )
        is_unverified_login_portal = bool(
            visual_portal_confirmed
            and brand_detected is None
            and claimed_domain_match is not True
            and target_url
            and has_auth_terms
            and not is_known_official_domain
        )
        has_corroborating_portal_risk = bool(
            is_suspicious_url
            or url_score >= 30.0
            or urgency_score >= 0.40
            or has_login_form_cues is True
            or is_ocr_suspicious
            or any(
                "ip address" in item.lower()
                or "internationalized" in item.lower()
                or "subdomain" in item.lower()
                or "non-web scheme" in item.lower()
                for item in (url_indicators or [])
            )
        )

        if is_spoofed_brand and (
            is_high_urgency or is_suspicious_url or has_auth_terms or is_ocr_suspicious or has_screenshot
        ):
            risk_level = "CRITICAL"
            verdict = "PHISHING"
            classification_label = "CRITICAL / BRAND SPOOFING SUSPECTED"
        elif is_spoofed_brand:
            risk_level = "HIGH"
            verdict = "PHISHING"
            classification_label = "HIGH RISK / BRAND SPOOFING SUSPECTED"
        elif is_high_urgency or is_high_risk_url or is_ocr_high_risk:
            risk_level = "HIGH"
            verdict = "PHISHING"
            classification_label = "HIGH RISK / PHISHING"
        elif is_unverified_login_portal:
            risk_level = "HIGH" if has_corroborating_portal_risk else "MEDIUM"
            verdict = "SUSPICIOUS"
            classification_label = (
                "HIGH RISK / SUSPICIOUS: Unverified Credential Harvesting Portal"
                if risk_level == "HIGH"
                else "MEDIUM RISK / SUSPICIOUS: Unverified Credential Harvesting Portal"
            )
        elif urgency_score >= 0.40 or is_suspicious_url or is_ocr_suspicious:
            risk_level = "MEDIUM"
            verdict = "SUSPICIOUS"
            classification_label = "SUSPICIOUS"
        else:
            risk_level = "LOW"
            verdict = "BENIGN"
            classification_label = "LOW RISK / BENIGN"

        # Generate threat narration via local Ollama SLM (or expert fallback)
        prompt = self._build_prompt(
            brand_detected=brand_detected,
            domain_match=domain_match,
            urgency_score=urgency_score,
            is_phishing_text=is_phishing_text,
            sender_email=sender_email,
            target_url=target_url,
            is_unverified_login_portal=is_unverified_login_portal,
            claimed_brand=claimed_brand,
            claimed_domain_match=claimed_domain_match,
            ocr_text=ocr_text,
            ocr_risk_indicators=ocr_indicators_list,
        )

        threat_summary = None
        ai_engine = "ollama:local"

        if self._is_ollama_available():
            threat_summary = self._call_ollama(prompt)

        if not threat_summary:
            threat_summary = self._generate_rule_based_summary(
                brand_detected=brand_detected,
                domain_match=domain_match,
                urgency_score=urgency_score,
                is_phishing_text=is_phishing_text,
                target_url=target_url,
                is_suspicious_url=is_suspicious_url,
                is_high_risk_url=is_high_risk_url,
                is_unverified_login_portal=is_unverified_login_portal,
                claimed_brand=claimed_brand,
                claimed_domain_match=claimed_domain_match,
                registered_domain=registered_domain,
                ocr_risk_indicators=ocr_indicators_list,
            )
            ai_engine = "expert_triage_fallback"

        return {
            "is_phishing_text": bool(is_phishing_text),
            "urgency_score": round(float(urgency_score), 2),
            "brand_detected": brand_detected,
            "domain_match": domain_match,
            "claimed_brand": claimed_brand,
            "claimed_domain_match": claimed_domain_match,
            "brand_verification_status": brand_verification_status,
            "unverified_login_portal": is_unverified_login_portal,
            "ocr_risk_indicators": ocr_indicators_list,
            "classification_label": classification_label,
            "threat_summary": threat_summary,
            "overall_verdict": verdict,
            "risk_level": risk_level,
            "ai_engine": ai_engine,
        }


# Global instance for seamless reuse across backend and dashboard
_default_fusion_engine: Optional[FusionEngine] = None


def generate_threat_report(
    brand_detected: Optional[str],
    domain_match: Optional[bool],
    urgency_score: float,
    is_phishing_text: bool,
    sender_email: Optional[str] = None,
    target_url: Optional[str] = None,
    url_score: float = 0.0,
    url_indicators: Optional[List[str]] = None,
    has_screenshot: bool = False,
    registered_domain: Optional[str] = None,
    has_login_form_cues: Optional[bool] = None,
    claimed_brand: Optional[str] = None,
    claimed_domain_match: Optional[bool] = None,
    brand_verification_status: Optional[str] = None,
    ocr_text: Optional[str] = None,
    ocr_urgency_score: float = 0.0,
    ocr_risk_indicators: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Helper function to run multimodal fusion using a singleton engine instance."""
    global _default_fusion_engine
    if _default_fusion_engine is None:
        _default_fusion_engine = FusionEngine()
    return _default_fusion_engine.fuse_and_explain(
        brand_detected=brand_detected,
        domain_match=domain_match,
        urgency_score=urgency_score,
        is_phishing_text=is_phishing_text,
        sender_email=sender_email,
        target_url=target_url,
        url_score=url_score,
        url_indicators=url_indicators,
        has_screenshot=has_screenshot,
        registered_domain=registered_domain,
        has_login_form_cues=has_login_form_cues,
        claimed_brand=claimed_brand,
        claimed_domain_match=claimed_domain_match,
        brand_verification_status=brand_verification_status,
        ocr_text=ocr_text,
        ocr_urgency_score=ocr_urgency_score,
        ocr_risk_indicators=ocr_risk_indicators,
    )
