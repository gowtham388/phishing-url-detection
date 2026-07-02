from url_features import heuristic_risk

test_urls = [
    "www.instaaa.jbfjkbuibj",     # gibberish TLD + repeated chars -> PHISHING
    "www.google.com",              # clean -> SAFE
    "www.youtube.com",             # clean -> SAFE
    "www.instagram.com",           # clean -> SAFE
    "www.instaaa.com",             # repeated chars only -> flagged
    "www.xkjhqwzbv.net",          # gibberish domain -> flagged
    "login.secure.paypa1.xyz",     # suspicious TLD + lookalike
    "www.amazon.com",              # clean -> SAFE
]

for url in test_urls:
    r = heuristic_risk(url)
    score = r["score"]
    verdict = "PHISHING" if score >= 0.58 else ("SUSPICIOUS" if score >= 0.30 else "SAFE")
    print(f"[{verdict}] {url}")
    print(f"         score={score}, signals={r['reasons']}")
    print()
