"""Parse URLs locally and compare their domains with detected brands.

This module never visits URLs, makes network requests, or performs DNS lookups.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
from typing import Any
from urllib.parse import urlsplit

import tldextract


# Use the bundled suffix list, so extraction doesn't fetch data from the network.
_DOMAIN_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

# Add domains here only after verifying that the brand uses them.
OFFICIAL_DOMAINS: dict[str, tuple[str, ...]] = {
    "google": ("google.com", "accounts.google.com", "gmail.com"),
    "microsoft": ("microsoft.com", "live.com", "office.com", "outlook.com", "microsoftonline.com"),
    "okta": ("okta.com", "okta-emea.com"),
    "paypal": ("paypal.com",),
    "amazon": ("amazon.com", "amazon.co.uk", "amazon.de", "amazon.in"),
    "netflix": ("netflix.com",),
    "apple": ("apple.com", "icloud.com"),
    "bank of america": ("bankofamerica.com",),
    "chase": ("chase.com", "jpmorganchase.com"),
    "wells fargo": ("wellsfargo.com",),
    "citibank": ("citi.com", "citibank.com"),
    "hsbc": ("hsbc.com", "hsbc.co.uk"),
    "hdfc bank": ("hdfcbank.com",),
    "icici bank": ("icicibank.com",),
    "sbi": ("onlinesbi.sbi", "sbi.co.in", "onlinesbi.com"),
    "capital one": ("capitalone.com",),
    "american express": ("americanexpress.com", "amex.com"),
    "meta": ("meta.com",),
    "facebook": ("facebook.com", "fb.com"),
    "instagram": ("instagram.com",),
    "linkedin": ("linkedin.com",),
    "whatsapp": ("whatsapp.com",),
    "github": ("github.com",),
    "adobe": ("adobe.com",),
    "docusign": ("docusign.com", "docusign.net"),
    "dropbox": ("dropbox.com",),
    "zoom": ("zoom.us", "zoom.com"),
    "slack": ("slack.com",),
    "salesforce": ("salesforce.com",),
    "stripe": ("stripe.com",),
    "spotify": ("spotify.com",),
    "walmart": ("walmart.com",),
    "fedex": ("fedex.com",),
    "dhl": ("dhl.com",),
    "ups": ("ups.com",),
}

# Acronyms that should only match when uppercase in OCR/text to avoid common-word collisions.
_CASE_SENSITIVE_BRANDS: frozenset[str] = frozenset({"ups", "sbi", "dhl", "hsbc"})


def extract_brand_mentions(
    text: str,
    trusted_brands: dict[str, tuple[str, ...]] | None = None,
) -> list[str]:
    """Identify known trusted brand names mentioned in OCR or message text."""
    if not isinstance(text, str) or not text.strip():
        return []
    catalog = get_trusted_brand_domains(trusted_brands)
    mentions: list[str] = []
    # Match longer names first (e.g., "bank of america", "hdfc bank") before shorter aliases.
    for brand_key in sorted(catalog.keys(), key=len, reverse=True):
        flags = 0 if brand_key in _CASE_SENSITIVE_BRANDS else re.IGNORECASE
        pattern_text = brand_key.upper() if brand_key in _CASE_SENSITIVE_BRANDS else re.escape(brand_key)
        if re.search(rf"(?<![a-z0-9]){pattern_text}(?![a-z0-9])", text, flags=flags):
            display = brand_key.upper() if brand_key in {"hsbc", "sbi", "dhl", "ups"} else brand_key.title()
            if brand_key == "paypal":
                display = "PayPal"
            elif brand_key == "github":
                display = "GitHub"
            elif brand_key == "docusign":
                display = "DocuSign"
            elif brand_key == "linkedin":
                display = "LinkedIn"
            elif brand_key == "whatsapp":
                display = "WhatsApp"
            elif brand_key == "hdfc bank":
                display = "HDFC Bank"
            elif brand_key == "icici bank":
                display = "ICICI Bank"
            if display not in mentions:
                mentions.append(display)
    return mentions


def get_trusted_brand_domains(
    trusted_brands: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[str, ...]]:
    """Return the trusted brand-to-domains mapping with optional env/override support."""
    merged: dict[str, tuple[str, ...]] = {k.casefold(): v for k, v in OFFICIAL_DOMAINS.items()}
    env_override = os.getenv("SPOOFZERO_TRUSTED_BRANDS_JSON", "").strip()
    if env_override:
        try:
            parsed = json.loads(env_override)
            if isinstance(parsed, dict):
                for brand_name, domains in parsed.items():
                    if isinstance(brand_name, str) and isinstance(domains, (list, tuple)):
                        cleaned = tuple(str(d).strip().casefold() for d in domains if str(d).strip())
                        if cleaned:
                            merged[brand_name.strip().casefold()] = cleaned
        except Exception:
            pass

    if trusted_brands:
        for brand_name, domains in trusted_brands.items():
            cleaned = tuple(str(d).strip().casefold() for d in domains if str(d).strip())
            if cleaned:
                merged[brand_name.strip().casefold()] = cleaned
    return merged


ALL_OFFICIAL_DOMAINS: frozenset[str] = frozenset(
    domain for domains in OFFICIAL_DOMAINS.values() for domain in domains
)

_ACCOUNT_TERMS = re.compile(
    r"(?<![a-z0-9])(login|log-in|signin|sign-in|verify|secure|account|update|password|auth|portal)(?![a-z0-9])",
    re.IGNORECASE,
)
_MAX_URL_LENGTH = 4096


def extract_auth_keywords(url: str) -> list[str]:
    """Return unique authentication-related keywords matched in a URL string."""
    if not isinstance(url, str) or not url.strip():
        return []
    seen: list[str] = []
    for match in _ACCOUNT_TERMS.finditer(url):
        term = match.group(1).casefold()
        if term not in seen:
            seen.append(term)
    return seen


def verify_brand_against_domain(
    registered_domain: str | None,
    *,
    detected_brand: str | None = None,
    claimed_brand: str | None = None,
    trusted_brands: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Compare claimed and visually detected brands against the trusted domain catalog."""
    catalog = get_trusted_brand_domains(trusted_brands)
    cleaned_claimed = claimed_brand.strip() if isinstance(claimed_brand, str) and claimed_brand.strip() else None
    cleaned_detected = detected_brand.strip() if isinstance(detected_brand, str) and detected_brand.strip() else None

    claimed_key = cleaned_claimed.casefold() if cleaned_claimed else None
    detected_key = cleaned_detected.casefold() if cleaned_detected else None

    claimed_official = list(catalog.get(claimed_key, ())) if claimed_key else []
    detected_official = list(catalog.get(detected_key, ())) if detected_key else []

    claimed_match: bool | None = None
    if claimed_key and claimed_official and registered_domain:
        claimed_match = registered_domain in claimed_official

    detected_match: bool | None = None
    if detected_key and detected_official and registered_domain:
        detected_match = registered_domain in detected_official

    effective_brand = cleaned_claimed or cleaned_detected
    effective_official = claimed_official if cleaned_claimed else detected_official
    effective_match = claimed_match if cleaned_claimed else detected_match

    if not effective_brand:
        status = "NOT_PROVIDED"
        reason = "No claimed or detected brand was provided for domain verification."
    elif effective_match is True:
        status = "VERIFIED"
        reason = f"Domain matches the trusted official {effective_brand} domain."
    elif effective_match is False:
        status = "BRAND_SPOOFING_SUSPECTED"
        reason = f"The domain does not match the trusted official {effective_brand} domain."
    elif not effective_official:
        status = "UNVERIFIED_BRAND"
        reason = f"Brand '{effective_brand}' is not in the trusted brand-domain database (unverified)."
    else:
        status = "UNVERIFIED_DOMAIN"
        reason = "Could not extract a registered domain from the URL for verification."

    return {
        "effective_brand": effective_brand,
        "claimed_brand": cleaned_claimed,
        "detected_brand": cleaned_detected,
        "registered_domain": registered_domain,
        "official_domains": effective_official,
        "domain_match": detected_match,
        "claimed_domain_match": claimed_match,
        "effective_domain_match": effective_match,
        "status": status,
        "reason": reason,
    }


def analyze_url(
    url: str,
    detected_brand: str | None = None,
    claimed_brand: str | None = None,
    trusted_brands: dict[str, tuple[str, ...]] | None = None,
) -> dict:
    """Return URL indicators and optional detected/claimed brand-domain comparisons."""
    raw = url.strip() if isinstance(url, str) else ""
    bounded_url = raw[:_MAX_URL_LENGTH]
    catalog = get_trusted_brand_domains(trusted_brands)
    all_official_domains = frozenset(d for domains in catalog.values() for d in domains)
    brand_key = detected_brand.strip().casefold() if detected_brand else None
    supported_brand = brand_key in catalog if brand_key else False

    result = {
        "url": bounded_url,
        "hostname": None,
        "registered_domain": None,
        "detected_brand": detected_brand,
        "claimed_brand": claimed_brand.strip() if isinstance(claimed_brand, str) and claimed_brand.strip() else None,
        "official_domains": list(catalog.get(brand_key, ())),
        "domain_match": None,
        "claimed_domain_match": None,
        "brand_verification": verify_brand_against_domain(
            None,
            detected_brand=detected_brand,
            claimed_brand=claimed_brand,
            trusted_brands=trusted_brands,
        ),
        "is_verified_official_domain": False,
        "is_auth_url": False,
        "auth_keywords": [],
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

    registered_domain: str | None = None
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
            registered_domain = hostname
            result["registered_domain"] = hostname
            indicators.append("Hostname is an IP address")
        else:
            extracted = _DOMAIN_EXTRACTOR(hostname)
            if extracted.domain and extracted.suffix:
                registered_domain = f"{extracted.domain}.{extracted.suffix}"
                result["registered_domain"] = registered_domain
                result["is_verified_official_domain"] = (
                    registered_domain in all_official_domains
                )
            else:
                registered_domain = None
                indicators.append("Could not determine a registered domain")

            if "xn--" in hostname:
                indicators.append("Hostname contains an encoded internationalized label")

            if len(hostname.split(".")) >= 5:
                indicators.append("Hostname has many subdomain labels")

            if supported_brand and registered_domain:
                result["domain_match"] = (
                    registered_domain in catalog[brand_key]
                )
                if not result["domain_match"]:
                    indicators.append(
                        f"Detected brand {detected_brand!r} does not match "
                        "the registered domain"
                    )

    verification = verify_brand_against_domain(
        registered_domain,
        detected_brand=detected_brand,
        claimed_brand=claimed_brand,
        trusted_brands=trusted_brands,
    )
    result["brand_verification"] = verification
    result["claimed_domain_match"] = verification["claimed_domain_match"]
    if verification["claimed_domain_match"] is False and verification["claimed_brand"]:
        indicators.append(
            f"Claimed brand {verification['claimed_brand']!r} does not match the registered domain"
        )
    if not result["official_domains"] and verification["official_domains"]:
        result["official_domains"] = verification["official_domains"]

    if parsed.username is not None or "@" in parsed.netloc:
        indicators.append("Authority contains user information or an @ symbol")

    if parsed.scheme and parsed.scheme.casefold() not in {"http", "https"}:
        indicators.append("URL uses a non-web scheme")
    elif parsed.scheme.casefold() != "https":
        indicators.append("HTTPS is not indicated")

    if port is not None and port not in {80, 443}:
        indicators.append("URL uses a nonstandard port")

    auth_keywords = extract_auth_keywords(bounded_url)
    if auth_keywords:
        result["is_auth_url"] = True
        result["auth_keywords"] = auth_keywords
        indicators.append("URL contains an account or sign-in themed term")

    result["indicators"] = indicators
    result["score"] = min(
        100,
        sum(30 if "does not match" in item else 15 for item in indicators),
    )
    return result
