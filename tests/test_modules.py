import unittest

from modules.url_analyzer import analyze_url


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