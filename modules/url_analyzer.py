"""Parse URLs locally and compare their domains with detected brands.

This module never visits URLs, makes network requests, or performs DNS lookups.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

import tldextract


# Use the bundled suffix list, so extraction doesn't fetch data from the network.
_DOMAIN_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

# Add domains here only after verifying that the brand uses them.
OFFICIAL_DOMAINS: dict[str, tuple[str, ...]] = {
    "google": ("google.com",),
    "microsoft": ("microsoft.com", "live.com", "office.com"),
    "okta": ("okta.com", "okta-emea.com"),
    "paypal": ("paypal.com",),
    "amazon": ("amazon.com", "amazon.co.uk", "amazon.de", "amazon.in"),
    "netflix": ("netflix.com",),
    "apple": ("apple.com", "icloud.com"),
}

_ACCOUNT_TERMS = re.compile(
    r"\b(login|log-in|signin|sign-in|verify|secure|account|update|password)\b",
    re.IGNORECASE,
)
_MAX_URL_LENGTH = 4096


def analyze_url(url: str, detected_brand: str | None = None) -> dict:
    """Return URL indicators and an optional detected-brand/domain comparison."""
    raw = url.strip() if isinstance(url, str) else ""
    bounded_url = raw[:_MAX_URL_LENGTH]
    brand_key = detected_brand.strip().casefold() if detected_brand else None
    supported_brand = brand_key in OFFICIAL_DOMAINS if brand_key else False

    result = {
        "url": bounded_url,
        "hostname": None,
        "registered_domain": None,
        "detected_brand": detected_brand,
        "official_domains": list(OFFICIAL_DOMAINS.get(brand_key, ())),
        "domain_match": None,
        "score": 0,
        "indicators": [],
        "explanation": (
            "Parsed the supplied URL string locally. It was not visited, "
            "and no DNS lookup was performed."
        ),
    }

    if not raw:
        result["indicators"].append("No URL string supplied")
        return result

    indicators: list[str] = []
    if len(raw) > _MAX_URL_LENGTH:
        indicators.append("URL exceeds the analysis length limit")

    candidate = (
        bounded_url
        if "://" in bounded_url or bounded_url.startswith("//")
        else f"//{bounded_url}"
    )

    try:
        parsed = urlsplit(candidate)
    except ValueError:
        parsed = urlsplit("//")
        indicators.append("URL contains malformed authority syntax")

    try:
        hostname = (parsed.hostname or "").rstrip(".").casefold()
    except ValueError:
        hostname = ""
        indicators.append("URL contains malformed hostname syntax")

    try:
        port = parsed.port
    except ValueError:
        port = None
        indicators.append("URL contains malformed port syntax")

    if not hostname:
        indicators.append("Could not parse a hostname")
    else:
        result["hostname"] = hostname

        try:
            ipaddress.ip_address(hostname)
            is_ip_address = True
        except ValueError:
            is_ip_address = False

        if is_ip_address:
            result["registered_domain"] = hostname
            indicators.append("Hostname is an IP address")
        else:
            extracted = _DOMAIN_EXTRACTOR(hostname)
            if extracted.domain and extracted.suffix:
                registered_domain = f"{extracted.domain}.{extracted.suffix}"
                result["registered_domain"] = registered_domain
            else:
                registered_domain = None
                indicators.append("Could not determine a registered domain")

            if "xn--" in hostname:
                indicators.append("Hostname contains an encoded internationalized label")

            if len(hostname.split(".")) >= 5:
                indicators.append("Hostname has many subdomain labels")

            if supported_brand and registered_domain:
                result["domain_match"] = (
                    registered_domain in OFFICIAL_DOMAINS[brand_key]
                )
                if not result["domain_match"]:
                    indicators.append(
                        f"Detected brand {detected_brand!r} does not match "
                        "the registered domain"
                    )

    if parsed.username is not None or "@" in parsed.netloc:
        indicators.append("Authority contains user information or an @ symbol")

    if parsed.scheme and parsed.scheme.casefold() not in {"http", "https"}:
        indicators.append("URL uses a non-web scheme")
    elif parsed.scheme.casefold() != "https":
        indicators.append("HTTPS is not indicated")

    if port is not None and port not in {80, 443}:
        indicators.append("URL uses a nonstandard port")

    if _ACCOUNT_TERMS.search(bounded_url):
        indicators.append("URL contains an account or sign-in themed term")

    result["indicators"] = indicators
    result["score"] = min(
        100,
        sum(30 if "does not match" in item else 15 for item in indicators),
    )
    return result
