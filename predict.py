"""Interactive CLI for phishing URL prediction."""

from __future__ import annotations

from model_service import PhishingDetector


def main() -> None:
    detector = PhishingDetector()
    print("Phishing URL detector is ready. Type 'exit' to quit.")

    while True:
        url = input("\nEnter URL: ").strip()
        if url.lower() in {"exit", "quit"}:
            print("Exited.")
            break

        result = detector.predict(url)
        print(f"Verdict: {result['verdict']}")
        print(f"Risk score: {result['risk_score']}")
        print(f"Method: {result['method']}")
        if result.get("signals"):
            print("Signals:", ", ".join(result["signals"]))
        print(result["message"])


if __name__ == "__main__":
    main()

