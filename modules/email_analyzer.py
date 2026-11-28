"""
Email & NLP Social Engineering Analyzer
Domain 3: Cybersecurity & Threat Intelligence - Multimodal Phishing Detection Engine

Member 2 Ownership:
- Detects social engineering cues (fake urgency, credential harvesting, fear tactics).
- Runs lightweight INT8-quantized ONNX models (DistilBERT) for sub-30ms CPU inference.
- Provides a rule-augmented semantic fallback when model weights are being downloaded/trained.
"""

import os
import re
import time
from typing import Dict, Any, List, Optional
import numpy as np

# Pattern catalogs for social engineering and fake urgency detection
URGENCY_PATTERNS = [
    r"\b(immediately|urgent|critical|action required|immediate action|act now)\b",
    r"\b(24 hours?|48 hours?|within 24h|within \d+ (hours?|mins?|minutes?))\b",
    r"\b(suspended|terminated|deactivated|locked|restricted|blocked)\b",
    r"\b(final notice|last warning|deadline passed|account alert)\b",
    r"\b(unauthorized (access|activity|sign-in|login)|security breach)\b",
]

HARVESTING_PATTERNS = [
    r"\b(verify|validate|confirm|update|authenticate)\b.{1,30}\b(account|identity|password|credentials|security details)\b",
    r"\b(click (here|below|the link)|log ?in to verify|restore your access)\b",
    r"\b(reset (your )?password|claim your (refund|prize|bonus)|wire transfer)\b",
    r"\b(ssn|social security|credit card|billing info|one-time password|otp)\b",
]

AUTHORITY_PATTERNS = [
    r"\b(it support|helpdesk|system administrator|security team|compliance dept)\b",
    r"\b(microsoft|google|office 365|okta|paypal|bank|apple)\b.{0,20}\b(security|account|team)\b",
]


class EmailAnalyzer:
    """
    NLP Social Engineering & Phishing Intent Classifier.
    Employs ONNX Runtime INT8 for production sub-30ms CPU inference,
    with an embedded heuristic fallback for instant out-of-the-box readiness.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        tokenizer_name: str = "distilbert-base-uncased",
        threshold: float = 0.5,
    ):
        self.threshold = threshold
        self.model_path = model_path or os.path.join("models", "email_classifier_int8.onnx")
        self.tokenizer_name = tokenizer_name
        self.session = None
        self.tokenizer = None
        self.use_onnx = False

        # Attempt to initialize ONNX Runtime session if model exists
        self._init_onnx_model()

    def _init_onnx_model(self) -> None:
        """Loads ONNX Runtime session and Tokenizer if model file is present."""
        if os.path.isfile(self.model_path):
            try:
                import onnxruntime as ort
                from transformers import AutoTokenizer

                # CPU execution provider configured for maximum throughput
                sess_options = ort.SessionOptions()
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_options.intra_op_num_threads = 2

                self.session = ort.InferenceSession(
                    self.model_path,
                    sess_options,
                    providers=["CPUExecutionProvider"]
                )
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, local_files_only=True)
                except Exception:
                    self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
                self.use_onnx = True
            except Exception as e:
                # Graceful fallback to heuristic analyzer
                self.use_onnx = False
                self.session = None

    def _analyze_heuristics(self, text: str) -> Dict[str, Any]:
        """
        Rule-augmented social engineering & urgency scoring.
        Analyzes lexical urgency, credential harvesting prompts, and fear cues.
        """
        lower_text = text.lower()
        detected_cues: List[str] = []

        urgency_hits = 0
        for pattern in URGENCY_PATTERNS:
            matches = re.findall(pattern, lower_text)
            if matches:
                urgency_hits += len(matches)
                detected_cues.append(f"urgency_trigger: {matches[0] if isinstance(matches[0], str) else matches[0][0]}")

        harvesting_hits = 0
        for pattern in HARVESTING_PATTERNS:
            matches = re.findall(pattern, lower_text)
            if matches:
                harvesting_hits += len(matches)
                detected_cues.append("credential_harvesting_prompt")

        authority_hits = 0
        for pattern in AUTHORITY_PATTERNS:
            matches = re.findall(pattern, lower_text)
            if matches:
                authority_hits += len(matches)
                detected_cues.append("authority_impersonation")

        # Exclamation marks and ALL CAPS words often indicate panic manipulation
        shouting_words = len([w for w in text.split() if w.isupper() and len(w) > 2])
        exclamation_count = text.count("!")
        style_score = min(0.20, (shouting_words * 0.05) + (exclamation_count * 0.03))

        # Base score calculation
        raw_score = (
            (urgency_hits * 0.28)
            + (harvesting_hits * 0.35)
            + (authority_hits * 0.20)
            + style_score
        )

        # Scale non-linearly to sigmoid-like [0.0, 0.99]
        if urgency_hits + harvesting_hits > 0:
            urgency_score = min(0.98, max(0.40, raw_score))
        else:
            urgency_score = min(0.35, raw_score)

        is_phishing = urgency_score >= self.threshold

        return {
            "urgency_score": round(float(urgency_score), 2),
            "is_phishing_text": is_phishing,
            "detected_cues": list(set(detected_cues)),
        }

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax values for logits array."""
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    def analyze_email(self, text: str) -> Dict[str, Any]:
        """
        Analyzes an incoming email string for phishing intent and psychological urgency.

        Returns:
            dict containing:
                - is_phishing_text (bool): Classification decision.
                - urgency_score (float): Score between 0.0 and 1.0.
                - confidence (float): Model confidence score.
                - detected_cues (list[str]): Detected social engineering indicators.
                - latency_ms (float): Inference duration in milliseconds.
        """
        start_time = time.perf_counter()

        if not text or not text.strip():
            return {
                "is_phishing_text": False,
                "urgency_score": 0.0,
                "confidence": 1.0,
                "detected_cues": [],
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
            }

        # If ONNX model is available, execute ONNX runtime inference
        if self.use_onnx and self.session and self.tokenizer:
            try:
                inputs = self.tokenizer(
                    text,
                    padding="max_length",
                    truncation=True,
                    max_length=128,
                    return_tensors="np"
                )
                ort_inputs = {
                    "input_ids": inputs["input_ids"].astype(np.int64),
                    "attention_mask": inputs["attention_mask"].astype(np.int64)
                }
                outputs = self.session.run(None, ort_inputs)
                logits = outputs[0]
                probs = self._softmax(logits)[0]
                
                # Class 1 corresponds to phishing / high urgency
                phishing_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])
                heuristics = self._analyze_heuristics(text)

                # Fuse ONNX prediction with pattern indicators for robust score
                fused_score = min(0.99, max(heuristics["urgency_score"], (phishing_prob * 0.60) + (heuristics["urgency_score"] * 0.40)))
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

                return {
                    "is_phishing_text": fused_score >= self.threshold,
                    "urgency_score": round(fused_score, 2),
                    "confidence": round(float(max(probs)), 4),
                    "detected_cues": heuristics["detected_cues"],
                    "latency_ms": latency_ms,
                }
            except Exception:
                # Fall back to heuristic if ONNX execution encounters input dimension mismatch
                pass

        # Heuristic analyzer path
        heuristics = self._analyze_heuristics(text)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "is_phishing_text": heuristics["is_phishing_text"],
            "urgency_score": heuristics["urgency_score"],
            "confidence": round(heuristics["urgency_score"], 4),
            "detected_cues": heuristics["detected_cues"],
            "latency_ms": latency_ms,
        }


# Global instance for convenient module-level reuse
_default_analyzer: Optional[EmailAnalyzer] = None


def analyze_email_text(text: str) -> Dict[str, Any]:
    """Helper function to analyze an email using a singleton analyzer instance."""
    global _default_analyzer
    if _default_analyzer is None:
        _default_analyzer = EmailAnalyzer()
    return _default_analyzer.analyze_email(text)
