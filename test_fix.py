from typosquat_detector import check_typosquatting

test_urls = [
    "www.yotibbe.coommss",
    "www.youtube.com",
    "www.g00gle.com",
    "www.google.com",
    "www.paypa1.com",
    "www.faceb00k.com",
    "www.netfl1x.com",
    "www.amaz0n.com",
    "www.youtubbe.com",
]

for url in test_urls:
    r = check_typosquatting(url)
    status = "FAKE" if r["is_typosquatting"] else "SAFE"
    print(f"[{status}] {url}")
    print(f"         brand={r['matched_brand']}, domain={r['original']}, dist={r['distance']}")
    print()
