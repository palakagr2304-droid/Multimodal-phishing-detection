"""
Member 2 Evaluation and Benchmark Script
Domain 3: Cybersecurity & Threat Intelligence - Multimodal Phishing Detection Engine

Member 2 Ownership:
- Evaluates EmailAnalyzer (DistilBERT ONNX INT8) on curated test emails.
- Runs FusionEngine (Local SLM Narrator) with simulated Member 1 inputs.
- Stores complete test telemetry in data/email_analysis/evaluation_results.json for Member 3 and the judges.
"""

import os
import sys
import json
import time

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Dict, Any, List
from modules.email_analyzer import EmailAnalyzer
from modules.fusion_engine import FusionEngine

SAMPLES_FILE = os.path.join("data", "email_analysis", "test_samples.json")
if not os.path.exists(SAMPLES_FILE):
    SAMPLES_FILE = os.path.join("data", "test_samples.json")

RESULTS_FILE = os.path.join("data", "email_analysis", "evaluation_results.json")


def run_evaluation() -> Dict[str, Any]:
    print("==================================================================")
    print("  Member 2: NLP Classifier & AI Threat Narrator Batch Evaluation ")
    print("==================================================================")

    if not os.path.isfile(SAMPLES_FILE):
        raise FileNotFoundError(f"Missing test samples at {SAMPLES_FILE}")

    with open(SAMPLES_FILE, "r", encoding="utf-8") as f:
        samples = json.load(f)

    analyzer = EmailAnalyzer()
    fusion = FusionEngine()

    # Warmup
    analyzer.analyze_email("Warmup text initialization.")

    results = []
    correct_classifications = 0
    latencies = []

    for item in samples:
        case_id = item["id"]
        scenario = item["scenario"]
        email_text = item["email_text"]
        vis = item.get("simulated_member1_vision", {})

        print(f"\n[*] Evaluating [{case_id}] - {scenario}...")

        # 1. Member 2 NLP Analysis
        nlp_out = analyzer.analyze_email(email_text)
        latencies.append(nlp_out["latency_ms"])

        # 2. Multimodal Fusion Hand-off
        fusion_out = fusion.fuse_and_explain(
            brand_detected=vis.get("brand_detected"),
            domain_match=vis.get("domain_match"),
            urgency_score=nlp_out["urgency_score"],
            is_phishing_text=nlp_out["is_phishing_text"],
            target_url=vis.get("target_url"),
        )

        # 3. Accuracy check
        expected_phishing = item["expected_phishing"]
        actual_phishing = nlp_out["is_phishing_text"]
        is_correct = (expected_phishing == actual_phishing)
        if is_correct:
            correct_classifications += 1

        record = {
            "id": case_id,
            "scenario": scenario,
            "input_email_snippet": email_text[:80] + "...",
            "member1_vision_input": {
                "brand_detected": vis.get("brand_detected"),
                "domain_match": vis.get("domain_match"),
                "target_url": vis.get("target_url"),
            },
            "member2_nlp_output": {
                "is_phishing_text": nlp_out["is_phishing_text"],
                "urgency_score": nlp_out["urgency_score"],
                "detected_cues": nlp_out["detected_cues"],
                "latency_ms": nlp_out["latency_ms"],
            },
            "fusion_handoff": {
                "overall_verdict": fusion_out["overall_verdict"],
                "risk_level": fusion_out["risk_level"],
                "threat_summary": fusion_out["threat_summary"],
                "ai_engine": fusion_out["ai_engine"],
            },
            "evaluation": {
                "expected_phishing": expected_phishing,
                "actual_phishing": actual_phishing,
                "passed": is_correct,
            }
        }
        results.append(record)

        print(f"    -> NLP Urgency: {nlp_out['urgency_score']} | Phishing: {nlp_out['is_phishing_text']} | Latency: {nlp_out['latency_ms']} ms")
        print(f"    -> Verdict: {fusion_out['overall_verdict']} ({fusion_out['risk_level']})")
        print(f"    -> AI Summary: {fusion_out['threat_summary'][:95]}...")

    accuracy = (correct_classifications / len(samples)) * 100
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_cases": len(samples),
        "accuracy_pct": round(accuracy, 2),
        "average_cpu_latency_ms": round(avg_latency, 2),
        "max_cpu_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        "onnx_model_used": analyzer.use_onnx,
        "results": results
    }

    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 66)
    print(f"  EVALUATION COMPLETE: {correct_classifications}/{len(samples)} Passed ({accuracy:.1f}%)")
    print(f"  Avg CPU Latency: {avg_latency:.2f} ms | Model Quantization: INT8 ONNX")
    print(f"  Stored Full Report: {RESULTS_FILE}")
    print("=" * 66)

    return summary


if __name__ == "__main__":
    run_evaluation()
