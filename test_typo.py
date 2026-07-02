from typosquat_detector import check_typosquatting

tests = [
    "www.faceb00k.c0m",
    "www.faceb00k.com",
    "www.facebook.com",
    "www.g00gle.c0m",
    "www.amaz0n.c0m",
]

for t in tests:
    r = check_typosquatting(t)
    print(f"{t:30s} => typo={r['is_typosquatting']}, brand={r['matched_brand']}, orig={r['original']}")
