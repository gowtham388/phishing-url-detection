"""
Typosquatting Detection Module
------------------------------
Pre-processing rule that detects typosquatting phishing URLs by:
1. Normalizing the domain (replacing lookalike digits with letters)
2. Computing Levenshtein distance against a whitelist of top brand domains
3. Flagging as phishing if the normalized domain is close (distance 1-2)
   but does NOT exactly match the real brand domain
"""

import re

# -----------------------------------------------
# Lookalike character substitutions (digit → letter)
# -----------------------------------------------
LOOKALIKE_MAP = {
    '0': 'o',
    '1': 'l',
    '3': 'e',
    '5': 's',
    '@': 'a',
}

# -----------------------------------------------
# Whitelist of top brand domains to protect
# -----------------------------------------------
BRAND_DOMAINS = [
    "google",
    "paypal",
    "amazon",
    "apple",
    "microsoft",
    "facebook",
    "instagram",
    "twitter",
    "netflix",
    "linkedin",
    "dropbox",
    "yahoo",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "outlook",
    "icloud",
    "spotify",
    "adobe",
    "ebay",
    "github",
    "steam",
    "discord",
    "telegram",
    "whatsapp",
    "snapchat",
    "tiktok",
    "reddit",
    "walmart",
    "youtube",
    "twitch",
    "pinterest",
    "tumblr",
    "wordpress",
    "shopify",
    "coinbase",
    "binance",
    "roblox",
    "zoom",
]


def normalize_domain(domain: str) -> str:
    """
    Replace digits/symbols that visually resemble letters.
    e.g. 'g00gle' → 'google', 'p@ypal' → 'paypal'
    """
    result = []
    for ch in domain:
        result.append(LOOKALIKE_MAP.get(ch, ch))
    return "".join(result)


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute the Levenshtein (edit) distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))

    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            # Cost is 0 if characters match, 1 otherwise
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row

    return prev_row[-1]


def extract_all_domain_parts(url: str) -> list[str]:
    """
    Extract all non-TLD parts of the hostname.
    e.g. 'https://www.yotibbe.coommss/path' → ['yotibbe', 'coommss']
    """
    import re

    url = url.lower().strip()
    url = re.sub(r"https?://", "", url)
    url = re.sub(r"^www\.", "", url)
    hostname = url.split("/")[0].split("?")[0].split("#")[0]
    hostname = hostname.split(":")[0]
    parts = hostname.split(".")

    tld_parts = {
        "com", "org", "net", "edu", "gov", "io", "co", "uk", "us",
        "in", "de", "fr", "au", "ca", "jp", "ru", "br", "it", "es",
        "info", "biz", "me", "tv", "cc", "xyz", "online", "site",
        "tech", "app", "dev", "store", "shop",
    }

    non_tld_parts = [
        p for p in parts
        if normalize_domain(p) not in tld_parts and len(p) > 0
    ]

    return non_tld_parts if non_tld_parts else (parts[:1] if parts else [])


def extract_domain_name(url: str) -> str:
    """
    Extract the primary brand domain name (without protocol, www, TLD, path, query).
    Returns the part most likely to be a brand name — checked against BRAND_DOMAINS.
    e.g. 'https://www.g00gle.com/search?q=hello' → 'g00gle'
         'https://www.yotibbe.coommss/' → 'yotibbe'
    """
    parts = extract_all_domain_parts(url)
    if not parts:
        return ""

    # Pick the part with the closest match to any known brand
    best_part = parts[-1]  # fallback: last non-TLD part
    best_dist = None
    for part in parts:
        norm = normalize_domain(part)
        for brand in BRAND_DOMAINS:
            d = levenshtein_distance(norm, brand)
            if best_dist is None or d < best_dist:
                best_dist = d
                best_part = part

    return best_part


def _is_repeated_char_trick(domain: str, brand: str) -> bool:
    """
    Detect repeated-character tricks: 'yotibbe' vs 'youtube' or
    'coommss' style domains by comparing de-duplicated versions.
    """
    # Remove consecutive duplicate characters
    dedup = re.sub(r'(.)\1+', r'\1', domain)
    dedup_brand = re.sub(r'(.)\1+', r'\1', brand)
    return levenshtein_distance(dedup, dedup_brand) <= 2


def check_typosquatting(url: str) -> dict:
    """
    Check if a URL is a typosquatting attempt against known brand domains.
    Checks ALL non-TLD parts of the domain against all known brands.

    Returns a dict with:
        - is_typosquatting (bool): True if the URL is a suspected typosquat
        - matched_brand  (str | None): the brand it's impersonating
        - distance       (int | None): the Levenshtein distance
        - normalized     (str): the normalized domain name
        - original       (str): the extracted raw domain name
    """
    import re
    all_parts = extract_all_domain_parts(url)
    raw_domain = extract_domain_name(url)  # best candidate part
    normalized = normalize_domain(raw_domain)

    best_match = None
    best_distance = None
    best_raw = raw_domain
    best_normalized = normalized

    # Check every non-TLD part of the domain against every brand
    for part in all_parts:
        norm_part = normalize_domain(part)

        for brand in BRAND_DOMAINS:
            dist = levenshtein_distance(norm_part, brand)

            # Exact match after normalization (e.g. g00gle → google)
            if dist == 0:
                if part != brand:
                    # Lookalike characters used → definitely typosquatting
                    return {
                        "is_typosquatting": True,
                        "matched_brand": brand,
                        "distance": 0,
                        "normalized": norm_part,
                        "original": part,
                    }
                else:
                    # The real brand domain
                    return {
                        "is_typosquatting": False,
                        "matched_brand": brand,
                        "distance": 0,
                        "normalized": norm_part,
                        "original": part,
                    }

            # Close Levenshtein match (distance 1–2)
            if dist <= 2 and part != brand:
                if best_distance is None or dist < best_distance:
                    best_distance = dist
                    best_match = brand
                    best_raw = part
                    best_normalized = norm_part

            # Repeated-character trick: 'yotibbe' ≈ 'youtube', 'gooogle' ≈ 'google'
            if dist <= 4 and part != brand and _is_repeated_char_trick(norm_part, brand):
                effective_dist = min(dist, 2)
                if best_distance is None or effective_dist < best_distance:
                    best_distance = effective_dist
                    best_match = brand
                    best_raw = part
                    best_normalized = norm_part

    if best_match is not None:
        return {
            "is_typosquatting": True,
            "matched_brand": best_match,
            "distance": best_distance,
            "normalized": best_normalized,
            "original": best_raw,
        }

    return {
        "is_typosquatting": False,
        "matched_brand": None,
        "distance": None,
        "normalized": normalized,
        "original": raw_domain,
    }
