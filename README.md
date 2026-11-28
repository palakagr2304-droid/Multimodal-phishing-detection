# Multimodal AI Brand Spoofing & Credential Harvesting Phishing Detection Engine

**Domain 3: Cybersecurity & Threat Intelligence — Project 21**

A student cybersecurity prototype for triaging suspicious emails, URLs, and landing-page screenshots. The planned system combines email text analysis, visual brand detection, URL/domain comparison, and a local Small Language Model (SLM) for threat explanations.

## Project status

The current repository has a starter Streamlit screen and module scaffold. FastAPI endpoints, model training, ONNX export, Ollama integration, and performance measurements are planned work. Update this section as each feature is implemented and verified.

The system’s scores and generated explanations are prototype outputs. They are not calibrated probabilities, proof of maliciousness, or claims of detection accuracy. Never enter real credentials during testing.

## Problem statement

Phishing attacks can combine social-engineering messages, deceptive URLs, and copied login pages. A text-only check may miss visual brand impersonation. This project explores a multimodal workflow that examines user-provided email text, URL strings, and screenshots, then presents its indicators and suggested actions.

## Objectives

- Build a Streamlit dashboard for email text, URL strings, and screenshot input.
- Analyze email intent, urgency cues, account threats, and credential requests.
- Inspect URL structure and compare its domain with a detected brand.
- Detect candidate brand logos in screenshots and show bounding boxes.
- Combine available signals into an explainable triage result.
- Evaluate a local SLM for plain-English explanations.
- Keep URL inspection local: never open, fetch, or resolve a submitted URL.

## Planned architecture

### 1. Visual analysis — `modules/image_analyzer.py`

Evaluate a lightweight logo detector, such as YOLOv8-Nano or a MobileNetV3-based detector. Candidate data sources named in the assignment include PhishIntention and LogoDet-3K. Check dataset access terms before use.

The planned output includes detected brand names, confidence scores, and bounding boxes. ONNX INT8 export and local CPU timing are planned optimization and evaluation tasks. The sub-30 ms figure is a target to measure, not a current result.

### 2. URL and domain analysis — `modules/url_analyzer.py`

Parse the submitted URL string locally and extract its hostname and registered domain. Compare a detected brand with a documented brand-domain mapping.

A mismatch is an indicator for review, not proof of phishing. The analyzer must not open the URL, make a network request, or perform DNS resolution.

### 3. Email text analysis — `modules/email_analyzer.py`

Evaluate DistilBERT or DeBERTa-v3-small for phishing intent, urgency cues, account threats, and credential-harvesting language. The assignment names phishing email datasets on Kaggle or Hugging Face as candidate sources. Check access terms and suitability before using data.

Fine-tuning, ONNX INT8 export, and evaluation are planned. Do not describe a model as trained until those steps are completed and recorded.

### 4. Fusion and explanation — `modules/fusion_engine.py`

Combine structured outputs from the email, URL, and screenshot analyzers. Evaluate a local Qwen 2.5 3B Instruct or Phi-3 Mini model served through Ollama for plain-English explanations.

Keep the numeric score separate from generated text. The SLM explains supplied evidence; it does not establish that a page is malicious or authentic.

### 5. Product interface — `backend.py` and `app.py`

FastAPI in `backend.py` provides local analysis endpoints. Streamlit in `app.py` provides the user interface.

The dashboard is intended to display logo detections and bounding boxes, email urgency cues or highlights, URL/domain indicators, the fused triage result, and a plain-English explanation. The backend analyzes only submitted content and never navigates to a target URL.

## System flow

1. The user provides email text, a URL string, a screenshot, or a combination.
2. The email analyzer returns text indicators and model outputs.
3. The image analyzer returns OCR text and any candidate logo detections.
4. The URL analyzer parses the URL string and, when possible, compares its domain with the detected brand.
5. The fusion engine combines the available structured results.
6. The optional local SLM explains the evidence for the dashboard.

## Repository structure

```text
phishing-detection-engine/
├── app.py
├── backend.py
├── requirements.txt
├── requirements-training.txt
├── README.md
├── modules/
│   ├── __init__.py
│   ├── email_analyzer.py
│   ├── url_analyzer.py
│   ├── image_analyzer.py
│   └── fusion_engine.py
├── tests/
│   ├── test_modules.py
│   ├── test_email_url.py
│   ├── test_image_fusion.py
│   └── test_backend.py
└── models/
    └── README.md