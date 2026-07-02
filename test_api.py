import urllib.request, json

tests = [
    "www.instaaa.jbfjkbuibj",
    "www.google.com",
    "www.xkjhqwzbv.net",
    "www.instaaa.com",
    "www.yotibbe.coommss",
]
for url in tests:
    req = urllib.request.Request(
        "http://127.0.0.1:5000/predict",
        data=json.dumps({"url": url}).encode(),
        headers={"Content-Type": "application/json"}
    )
    resp = urllib.request.urlopen(req)
    r = json.loads(resp.read())
    verdict = r.get("verdict", "?").upper()
    method  = r.get("method", "?")
    score   = r.get("risk_score", "?")
    signals = r.get("signals", [])
    print(f"[{verdict}] {url}")
    print(f"  method={method}, score={score}")
    print(f"  signals={signals}")
    print()
