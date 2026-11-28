# Phishing Detection Engine

A student prototype for inspecting message text, URL strings, and screenshots.
Scores are heuristic indicators, not probabilities or claims of accuracy.
The URL analyzer must never open or fetch the supplied URL.
## Module interfaces

All analyzer scores are heuristic indicators from 0 to 100, not probabilities.
The URL analyzer must inspect the supplied string only; never open or fetch it.

Functions:

- `analyze_email(text: str) -> dict`
- `analyze_url(url: str) -> dict`
- `analyze_image(image_bytes: bytes) -> dict`
- `calculate_threat_score(email_result=None, url_result=None, image_result=None) -> dict`

Each analyzer returns:

- `score`: integer from 0 to 100
- `indicators`: list of strings
- `explanation`: short string

The URL result also contains `features`, a dictionary.
The image result also contains `ocr_text`, a string.

The fusion function returns:

- `score`: integer from 0 to 100
- `level`: short label
- `reasons`: list of strings
- `recommendations`: list of strings

Fusion includes only the inputs provided. Missing input does not mean safe.
## Team ownership

- Member 1 — `feature/dashboard`: `app.py`, integration, README
- Member 2 — `feature/email-url`: `modules/email_analyzer.py`, `modules/url_analyzer.py`
- Member 3 — `feature/image-fusion`: `modules/image_analyzer.py`, `modules/fusion_engine.py`

Work on your assigned branch and open a pull request into `main`.