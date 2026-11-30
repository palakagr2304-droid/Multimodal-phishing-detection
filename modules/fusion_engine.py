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

from modules.url_analyzer import OFFICIAL_DOMAINS

_VERIFIED_OFFICIAL_DOMAINS = {
    domain for domains in OFFICIAL_DOMAINS.values() for domain in domains
}
_LOGIN_PORTAL_URL_TERMS = (
    "login",
    "log-in",
    "signin",
    "sign-in",
    "verify",
    "secure",
    "update",
    "account",
    "password",
    "auth",
    "portal",
)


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

        if is_unverified_login_portal:
            prompt += (
                "- Visual Portal Signal: A login portal screenshot was submitted for an unverified domain "
                "(possible unknown-brand credential harvesting portal).\n"
            )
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
    ) -> str:
        """
        Expert cybersecurity triage generator used when Ollama is unavailable.
        Produces deterministic, professional 3-4 sentence threat descriptions.
        """
        sentences = []
        brand_name = brand_detected or "a legitimate corporate service"

        if domain_match is False and brand_detected:
            sentences.append(
                f"High-risk brand spoofing detected: the landing page or email visually imitates {brand_name}, "
                f"yet the destination domain fails official brand authentication."
            )
        elif brand_detected and domain_match is True:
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
        elif urgency_score >= 0.40 or is_phishing_text:
            sentences.append(
                "Suspicious communication detected with indicators of deceptive identity masking."
            )
        else:
            sentences.append(
                "Routine communication analyzed. No significant brand spoofing, deceptive URL patterns, or urgency manipulation cues were detected."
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
        elif not is_suspicious_url and not (domain_match is False) and not is_unverified_login_portal:
            sentences.append(
                "The message and destination structure align with expected standard communication patterns."
            )

        if (
            (domain_match is False and brand_detected)
            or is_phishing_text
            or urgency_score >= 0.65
            or is_high_risk_url
            or is_unverified_login_portal
        ):
            sentences.append(
                "Users should not enter credentials or follow embedded links, as this pattern strongly corresponds to a credential harvesting attack."
            )
        elif is_suspicious_url:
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
    ) -> Dict[str, Any]:
        """
        Multimodal Fusion and AI Threat Triage.

        Parameters:
            brand_detected: Brand name detected by Member 1's YOLOv8 (e.g., 'Microsoft', 'Google').
            domain_match: True if registered domain matches brand, False if spoofed.
            urgency_score: Member 2's NLP social engineering urgency score (0.00 - 1.00).
            is_phishing_text: Member 2's NLP binary classification verdict.
            sender_email: Optional sender address.
            target_url: Optional embedded link / landing page URL.
            url_score: Member 1's URL risk heuristic score (0 - 100).
            url_indicators: List of suspicious URL structural red flags.
            has_screenshot: True when a webpage screenshot was provided for visual inspection.
            registered_domain: Optional registered domain extracted by URL analyzer.

        Returns:
            Dict matching team handoff contract
        """
        # Multimodal Risk Calculation
        is_spoofed_brand = (brand_detected is not None) and (domain_match is False)
        is_high_urgency = urgency_score >= 0.65 or is_phishing_text

        # Evaluate URL risk signals
        is_high_risk_url = url_score >= 45.0
        is_suspicious_url = url_score >= 25.0

        has_auth_terms = False
        if target_url:
            t_url = target_url.lower()
            has_http = t_url.startswith("http://")
            has_auth_terms = any(k in t_url for k in _LOGIN_PORTAL_URL_TERMS)
            if has_http and has_auth_terms:
                is_suspicious_url = True
            if t_url.count("-") >= 3 and has_auth_terms:
                is_high_risk_url = True

        # Unverified Login Portal Visual Rule:
        # A screenshot without a recognized official logo paired with an unverified authentication URL
        domain_key = (registered_domain or "").strip().casefold()
        is_known_official_domain = domain_key in _VERIFIED_OFFICIAL_DOMAINS
        is_unverified_login_portal = bool(
            has_screenshot
            and brand_detected is None
            and target_url
            and has_auth_terms
            and not is_known_official_domain
        )

        if is_spoofed_brand and (is_high_urgency or is_suspicious_url):
            risk_level = "CRITICAL"
            verdict = "PHISHING"
        elif is_spoofed_brand or is_high_urgency or is_high_risk_url:
            risk_level = "HIGH"
            verdict = "PHISHING"
        elif is_unverified_login_portal:
            risk_level = "HIGH"
            verdict = "PHISHING" if url_score >= 30.0 else "SUSPICIOUS"
        elif urgency_score >= 0.40 or is_suspicious_url:
            risk_level = "MEDIUM"
            verdict = "SUSPICIOUS"
        else:
            risk_level = "LOW"
            verdict = "BENIGN"

        # Generate threat narration via local Ollama SLM (or expert fallback)
        prompt = self._build_prompt(
            brand_detected=brand_detected,
            domain_match=domain_match,
            urgency_score=urgency_score,
            is_phishing_text=is_phishing_text,
            sender_email=sender_email,
            target_url=target_url,
            is_unverified_login_portal=is_unverified_login_portal,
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
            )
            ai_engine = "expert_triage_fallback"

        return {
            "is_phishing_text": bool(is_phishing_text),
            "urgency_score": round(float(urgency_score), 2),
            "brand_detected": brand_detected,
            "domain_match": domain_match,
            "unverified_login_portal": is_unverified_login_portal,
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
    )
