# Multimodal AI Brand Spoofing & Credential Harvesting Phishing Detection Engine

A student cybersecurity prototype for triaging suspicious emails, URLs, and landing-page screenshots. The planned system combines text analysis, visual brand detection, URL/domain comparison, and a local language model for explanations.

## Project status

The repository currently contains the starter Streamlit screen and module scaffold. Model training, ONNX export, FastAPI endpoints, Ollama integration, and performance measurements are planned work. Update this section as each feature is implemented and verified.

Scores and generated explanations are prototype outputs. They are not calibrated probabilities, proof of maliciousness, or claims of detection accuracy. Never enter real credentials during testing.

## Planned architecture

1. **Visual analysis — `modules/image_analyzer.py`**
   - Evaluate a lightweight logo detector, such as YOLOv8-Nano or a MobileNetV3-based detector.
   - Candidate training data includes PhishIntention and LogoDet-3K; verify dataset access terms before use.
   - The target output includes detected brand names, bounding boxes, and confidence scores.
   - ONNX INT8 export and local CPU timing are planned optimization and evaluation tasks. The sub-30 ms figure is a target to measure, not a current result.

2. **URL and domain analysis — `modules/url_analyzer.py`**
   - Parse the supplied URL string locally and extract its hostname and registered domain.
   - Compare a detected brand with a documented brand-domain mapping.
   - Report a possible brand/domain mismatch as an indicator, not proof of phishing.
   - Never open, fetch, or resolve the supplied URL.

3. **Email text analysis — `modules/email_analyzer.py`**
   - Evaluate DistilBERT or DeBERTa-v3-small for phishing intent, urgency cues, and credential-harvesting language.
   - Candidate email datasets must be reviewed for licensing and suitability before use.
   - Fine-tuning, ONNX INT8 export, and evaluation are planned; do not describe a model as trained until those steps are completed and recorded.

4. **Signal fusion and explanation — `modules/fusion_engine.py`**
   - Combine structured outputs from the email, URL, and screenshot analyzers.
   - Evaluate a local Qwen 2.5 3B Instruct or Phi-3 Mini model served through Ollama for plain-English explanations.
   - Keep the numeric risk score separate from generated text. The language model explains supplied evidence; it does not establish truth.

5. **Product interface — `backend.py` and `app.py`**
   - FastAPI in `backend.py` provides local analysis endpoints.
   - Streamlit in `app.py` provides the user interface for message text, URL text, and screenshot upload.
   - The interface may display logo detections, urgency indicators, the heuristic score, and an explanation.
   - The backend should analyze only submitted content and should not navigate to a target URL.

## Repository structure

```text
phishing-detection-engine/
├── app.py
├── backend.py
├── requirements.txt
├── README.md
├── modules/
│   ├── __init__.py
│   ├── image_analyzer.py
│   ├── email_analyzer.py
│   ├── url_analyzer.py
│   └── fusion_engine.py
├── tests/
│   ├── test_modules.py
│   ├── test_email_url.py
│   └── test_image_fusion.py
└── models/
    └── README.md