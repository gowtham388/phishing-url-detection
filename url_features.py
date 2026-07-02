"""
URL feature extraction for phishing detection.

These features are intentionally lexical and fast. They help the system catch
unknown or zero-day URLs that do not look like any popular domain seen during
static training.
"""

from __future__ import annotations

import ipaddress
import math
import re
from typing import Any
from urllib.parse import parse_qs, urlparse


SUSPICIOUS_KEYWORDS = {
    "account",
    "bank",
    "billing",
    "confirm",
    "free",
    "gift",
    "login",
    "password",
    "pay",
    "secure",
    "signin",
    "support",
    "update",
    "verify",
    "wallet",
    "webscr",
}

SUSPICIOUS_TLDS = {
    "buzz",
    "cam",
    "cf",
    "click",
    "cfd",
    "gq",
    "icu",
    "lat",
    "loan",
    "ml",
    "mom",
    "rest",
    "ru",
    "sbs",
    "tk",
    "top",
    "work",
    "xyz",
}

# Known real TLDs — anything outside this with len > 4 is likely gibberish
KNOWN_TLDS = {
    "com", "org", "net", "edu", "gov", "int", "mil",
    "io", "co", "uk", "us", "in", "de", "fr", "au", "ca", "jp",
    "ru", "br", "it", "es", "cn", "nz", "za", "mx", "ar", "ng",
    "info", "biz", "me", "tv", "cc", "ai", "app", "dev", "tech",
    "shop", "store", "online", "site", "xyz", "club", "live",
    "pro", "net", "media", "news", "blog", "web", "wiki",
    "academy", "agency", "solutions", "services", "support",
    "systems", "digital", "global", "group", "network",
    # country-code TLDs
    "ac", "ad", "ae", "af", "ag", "al", "am", "ao", "aq", "ar",
    "as", "at", "aw", "az", "ba", "bb", "bd", "be", "bf", "bg",
    "bh", "bi", "bj", "bm", "bn", "bo", "bs", "bt", "bv", "bw",
    "by", "bz", "cd", "cf", "cg", "ch", "ci", "ck", "cl", "cm",
    "cr", "cu", "cv", "cx", "cy", "cz", "dj", "dk", "dm", "do",
    "dz", "ec", "ee", "eg", "er", "et", "fi", "fj", "fk", "fm",
    "fo", "ga", "gd", "ge", "gf", "gh", "gi", "gl", "gm", "gn",
    "gp", "gq", "gr", "gs", "gt", "gu", "gw", "gy", "hk", "hm",
    "hn", "hr", "ht", "hu", "id", "ie", "il", "im", "iq", "ir",
    "is", "je", "jm", "jo", "ke", "kg", "kh", "ki", "km", "kn",
    "kp", "kr", "kw", "ky", "kz", "la", "lb", "lc", "li", "lk",
    "lr", "ls", "lt", "lu", "lv", "ly", "ma", "mc", "md", "mg",
    "mh", "mk", "ml", "mm", "mn", "mo", "mp", "mq", "mr", "ms",
    "mt", "mu", "mv", "mw", "my", "mz", "na", "nc", "ne", "nf",
    "ni", "nl", "no", "np", "nr", "nu", "om", "pa", "pe", "pf",
    "pg", "ph", "pk", "pl", "pm", "pn", "pr", "ps", "pt", "pw",
    "py", "qa", "re", "ro", "rs", "rw", "sa", "sb", "sc", "sd",
    "se", "sg", "sh", "si", "sj", "sk", "sl", "sm", "sn", "so",
    "sr", "st", "sv", "sy", "sz", "tc", "td", "tf", "tg", "th",
    "tj", "tk", "tl", "tm", "tn", "to", "tp", "tr", "tt", "tw",
    "tz", "ua", "ug", "um", "uy", "uz", "va", "vc", "ve", "vg",
    "vi", "vn", "vu", "wf", "ws", "ye", "yt", "yu", "zm", "zw",
}

URL_SHORTENERS = {
    "bit.ly",
    "cutt.ly",
    "goo.gl",
    "is.gd",
    "ow.ly",
    "rebrand.ly",
    "shorturl.at",
    "t.co",
    "tiny.cc",
    "tinyurl.com",
}

COMMON_MULTI_PART_TLDS = {
    "co.in",
    "co.uk",
    "com.au",
    "com.br",
    "com.cn",
    "com.sg",
    "com.tr",
    "net.in",
    "org.in",
}


def ensure_scheme(url: str) -> str:
    url = (url or "").strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        return f"http://{url}"
    return url


def parse_url(url: str):
    value = ensure_scheme(url)
    try:
        return urlparse(value)
    except ValueError:
        # Some threat feeds contain malformed bracketed hostnames that look like
        # broken IPv6 literals. Strip only the brackets so feature extraction can
        # continue without silently dropping hard examples.
        return urlparse(value.replace("[", "").replace("]", ""))


def has_port(parsed) -> bool:
    try:
        return parsed.port is not None if parsed.hostname else False
    except ValueError:
        return True


def get_hostname(url: str) -> str:
    parsed = parse_url(url)
    return (parsed.hostname or "").lower().strip(".")


def get_registered_domain(hostname: str) -> str:
    parts = [part for part in hostname.split(".") if part]
    if len(parts) <= 2:
        return hostname

    suffix = ".".join(parts[-2:])
    if suffix in COMMON_MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def get_tld(hostname: str) -> str:
    parts = [part for part in hostname.split(".") if part]
    if len(parts) < 2:
        return ""

    suffix = ".".join(parts[-2:])
    if suffix in COMMON_MULTI_PART_TLDS:
        return suffix
    return parts[-1]


def is_gibberish(text: str) -> bool:
    """
    Returns True if the string looks like a random/unpronounceable sequence.
    Checks:
      - Consonant ratio > 0.72 (hard to pronounce)
      - Consecutive consonant run >= 4
      - Very high Shannon entropy relative to length
    """
    if not text or len(text) < 4:
        return False
    vowels = set("aeiou")
    letters = [ch for ch in text.lower() if ch.isalpha()]
    if not letters:
        return False
    consonants = [ch for ch in letters if ch not in vowels]
    consonant_ratio = len(consonants) / len(letters)

    # Check consecutive consonant run length
    max_consonant_run = 0
    run = 0
    for ch in text.lower():
        if ch.isalpha() and ch not in vowels:
            run += 1
            max_consonant_run = max(max_consonant_run, run)
        else:
            run = 0

    return consonant_ratio > 0.72 or max_consonant_run >= 4


def has_repeated_chars(text: str, threshold: int = 3) -> bool:
    """Returns True if any character repeats `threshold` or more times consecutively."""
    return bool(re.search(r'(.)\1{' + str(threshold - 1) + r',}', text.lower()))


def is_unknown_tld(tld: str) -> bool:
    """Returns True if the TLD is not a known real TLD (i.e., looks made-up/gibberish)."""
    return tld.lower() not in KNOWN_TLDS


def shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    length = len(value)
    counts = {ch: value.count(ch) for ch in set(value)}
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def is_ip_hostname(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def count_suspicious_keywords(text: str) -> int:
    lowered = text.lower()
    return sum(1 for keyword in SUSPICIOUS_KEYWORDS if keyword in lowered)


def extract_url_features(url: str) -> dict[str, float]:
    parsed = parse_url(url)
    hostname = get_hostname(url)
    registered_domain = get_registered_domain(hostname)
    tld = get_tld(hostname)
    path = parsed.path or ""
    query = parsed.query or ""
    full_url = ensure_scheme(url).lower()
    host_without_dots = hostname.replace(".", "")

    labels = [label for label in hostname.split(".") if label]
    digits = sum(ch.isdigit() for ch in full_url)
    letters = sum(ch.isalpha() for ch in full_url)
    special_chars = sum(not ch.isalnum() for ch in full_url)
    query_params = parse_qs(query, keep_blank_values=True)

    # Gibberish / unstructured URL detection
    domain_labels = [label for label in hostname.split(".") if label]
    tld_label = domain_labels[-1] if domain_labels else ""
    gibberish_tld = is_unknown_tld(tld_label) and (
        len(tld_label) > 4 or is_gibberish(tld_label)
    )
    non_tld_labels = domain_labels[:-1] if len(domain_labels) > 1 else domain_labels
    gibberish_part = any(is_gibberish(label) for label in non_tld_labels)
    repeated_chars_in_host = any(
        has_repeated_chars(label)
        for label in non_tld_labels
        if label != "www"
    )

    return {
        "url_length": float(len(full_url)),
        "hostname_length": float(len(hostname)),
        "registered_domain_length": float(len(registered_domain)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "num_dots": float(full_url.count(".")),
        "num_hyphens": float(full_url.count("-")),
        "num_underscores": float(full_url.count("_")),
        "num_slashes": float(full_url.count("/")),
        "num_question_marks": float(full_url.count("?")),
        "num_equals": float(full_url.count("=")),
        "num_at": float(full_url.count("@")),
        "num_percent": float(full_url.count("%")),
        "num_digits": float(digits),
        "digit_ratio": float(digits / max(len(full_url), 1)),
        "letter_ratio": float(letters / max(len(full_url), 1)),
        "special_char_ratio": float(special_chars / max(len(full_url), 1)),
        "subdomain_count": float(max(len(labels) - 2, 0)),
        "max_label_length": float(max((len(label) for label in labels), default=0)),
        "hostname_entropy": float(shannon_entropy(host_without_dots)),
        "url_entropy": float(shannon_entropy(full_url)),
        "is_https": float(parsed.scheme == "https"),
        "has_ip_hostname": float(is_ip_hostname(hostname)),
        "has_punycode": float("xn--" in hostname),
        "has_port": float(has_port(parsed)),
        "has_fragment": float(bool(parsed.fragment)),
        "query_param_count": float(len(query_params)),
        "suspicious_keyword_count": float(count_suspicious_keywords(full_url)),
        "is_suspicious_tld": float(tld in SUSPICIOUS_TLDS),
        "is_url_shortener": float(hostname in URL_SHORTENERS),
        # --- Gibberish / unstructured URL signals ---
        "has_gibberish_tld": float(gibberish_tld),
        "has_gibberish_part": float(gibberish_part),
        "has_repeated_chars": float(repeated_chars_in_host),
    }


def heuristic_risk(url: str) -> dict[str, Any]:
    features = extract_url_features(url)
    reasons: list[str] = []
    score = 0.0

    checks = [
        ("Very long URL", features["url_length"] > 120, 0.12),
        ("Long hostname", features["hostname_length"] > 45, 0.10),
        ("Many subdomains", features["subdomain_count"] >= 3, 0.10),
        ("IP address used as hostname", features["has_ip_hostname"] == 1.0, 0.18),
        ("Punycode hostname", features["has_punycode"] == 1.0, 0.16),
        ("At-sign in URL", features["num_at"] > 0, 0.16),
        ("Suspicious TLD", features["is_suspicious_tld"] == 1.0, 0.10),
        ("URL shortener", features["is_url_shortener"] == 1.0, 0.08),
        ("High hostname entropy", features["hostname_entropy"] > 3.8, 0.14),
        ("High digit ratio", features["digit_ratio"] > 0.16, 0.12),
        ("Many hyphens", features["num_hyphens"] >= 3, 0.08),
        ("Suspicious keywords", features["suspicious_keyword_count"] >= 2, 0.12),
        ("No HTTPS", features["is_https"] == 0.0, 0.05),
        # --- Gibberish / unstructured URL signals ---
        ("Unknown/gibberish TLD", features["has_gibberish_tld"] == 1.0, 0.45),
        ("Gibberish domain part", features["has_gibberish_part"] == 1.0, 0.40),
        ("Repeated characters in domain", features["has_repeated_chars"] == 1.0, 0.25),
    ]

    for reason, triggered, weight in checks:
        if triggered:
            score += weight
            reasons.append(reason)

    return {
        "score": round(min(score, 1.0), 4),
        "reasons": reasons,
        "features": features,
    }
