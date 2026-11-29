import unittest

from modules.url_analyzer import analyze_url
from modules.image_analyzer import analyze_image, load_class_names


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


if __name__ == "__main__":
    unittest.main()
from modules.url_analyzer import analyze_url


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
    from PIL import Image

    image_path = tmp_path / "screenshot.png"
    Image.new("RGB", (120, 80), "white").save(image_path)

    result = analyze_image(image_path, model_path=None)

    assert result["model_status"] == "not_loaded"
    assert result["detections"] == []
    assert result["image"]["width"] == 120
