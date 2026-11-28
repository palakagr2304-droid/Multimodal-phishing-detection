# Multimodal AI Brand Spoofing & Credential Harvesting Phishing Detection Engine

An applied AI cybersecurity prototype (**Domain 3: Cybersecurity & Threat Intelligence — Project 21**) that detects sophisticated brand spoofing and credential-harvesting attacks by inspecting email text, URL strings, and landing-page screenshots through a dual-headed Vision + NLP pipeline and a local Small Language Model (SLM).

---

## System Architecture

1. **Visual Brand Detection (`modules/image_analyzer.py`)**
   - Fine-tuned lightweight **YOLOv8-Nano** (trained on PhishIntention / LogoDet-3K) quantized to **ONNX Runtime (INT8)** for sub-30 ms local CPU inference.
   - Detects official corporate logos (e.g., Microsoft, Google, Okta, PayPal) on webpage screenshots and outputs bounding boxes and confidence scores.
2. **URL & Domain Verification (`modules/url_analyzer.py`)**
   - Extracts the registered domain from the target URL and cross-checks it against official domains belonging to the brand detected by `image_analyzer.py` to flag visual brand spoofing (`domain_match: false`).
3. **NLP Social Engineering Classifier (`modules/email_analyzer.py`)**
   - Fine-tuned **DistilBERT** (trained on Kaggle/HuggingFace Phishing Email Datasets) quantized to **ONNX Runtime (INT8)** for sub-30 ms local CPU inference.
   - Classifies social engineering intent, urgency cues, and credential-harvesting prompts.
4. **Generative AI Threat Triage (`modules/fusion_engine.py`)**
   - Combines Vision (`brand_detected`, `domain_match`), URL, and NLP (`urgency_score`) signals into a local quantized **Qwen-2.5-3B-Instruct** (or **Phi-3-Mini**) model via **Ollama** to generate a structured risk verdict and plain-English explanation of the deceptive tactics.
5. **Application Layer (`backend.py` & `app.py`)**
   - **FastAPI (`backend.py`)**: Serves the multimodal inference pipeline over REST endpoints.
   - **Streamlit (`app.py`)**: Analyst dashboard displaying logo bounding boxes, NLP urgency highlights, and the generated AI threat triage report.

---

## Repository Structure

```text
phishing-detection-engine/
├── modules/
│   ├── __init__.py
│   ├── image_analyzer.py   # YOLOv8-Nano (ONNX INT8) brand logo detector
│   ├── url_analyzer.py     # Registered domain extraction & brand-domain matcher
│   ├── email_analyzer.py   # DistilBERT (ONNX INT8) phishing intent & urgency classifier
│   └── fusion_engine.py    # Multimodal score fusion + Ollama SLM threat narrator
├── tests/
│   └── test_modules.py     # Unit and integration tests for all modules
├── models/                 # Local quantized .onnx model weights (ignored by Git)
├── backend.py              # FastAPI inference server
├── app.py                  # Streamlit security analyst dashboard
├── requirements.txt        # Python dependencies
└── README.md