"""
Prediction service for phishing URL detection.

The service combines three layers:
1. Typosquatting rules for brand impersonation.
2. Lexical URL heuristics for unknown and random-looking URLs.
3. Existing LSTM URL model for learned NLP patterns.
"""

from __future__ import annotations

import os
import pickle
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from typosquat_detector import check_typosquatting
from url_features import extract_url_features, heuristic_risk


DEFAULT_MODEL_PATH = "malicious_url_lstm_model.h5"
DEFAULT_TOKENIZER_PATH = "tokenizer.pkl"
DEFAULT_FEATURE_MODEL_PATH = "url_feature_model.joblib"
DEFAULT_MAX_LENGTH = 200
FEATURE_NAMES = [
    name for name in extract_url_features("https://example.com").keys()
    if name not in {"has_gibberish_tld", "has_gibberish_part", "has_repeated_chars"}
]


class PhishingDetector:
    def __init__(
        self,
        model_path: str | os.PathLike[str] = DEFAULT_MODEL_PATH,
        tokenizer_path: str | os.PathLike[str] = DEFAULT_TOKENIZER_PATH,
        feature_model_path: str | os.PathLike[str] = DEFAULT_FEATURE_MODEL_PATH,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.feature_model_path = Path(feature_model_path)
        self.max_length = max_length
        self._lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.feature_model = None
        self.reload()

    def reload(self) -> None:
        with self._lock:
            print("Loading detector artifacts...")
            self.model = load_model(self.model_path, compile=False)
            with self.tokenizer_path.open("rb") as handle:
                self.tokenizer = pickle.load(handle)

            self.feature_model = None
            if self.feature_model_path.exists():
                import joblib

                self.feature_model = joblib.load(self.feature_model_path)

            print("Detector artifacts loaded.")

    @staticmethod
    def clean_url(url: str) -> str:
        url = url.lower().strip()
        url = re.sub(r"https?://", "", url)
        url = re.sub(r"^www\.", "", url)
        return url.split("?")[0]

    def _predict_lstm_score(self, url: str) -> float:
        cleaned_url = self.clean_url(url)
        sequence = self.tokenizer.texts_to_sequences([cleaned_url])
        padded = pad_sequences(sequence, maxlen=self.max_length)
        return float(self.model.predict(padded, verbose=0)[0][0])

    def _predict_feature_score(self, features: dict[str, float]) -> float | None:
        if self.feature_model is None:
            return None

        values = np.array([[features[name] for name in FEATURE_NAMES]], dtype=float)
        if hasattr(self.feature_model, "predict_proba"):
            return float(self.feature_model.predict_proba(values)[0][1])
        if hasattr(self.feature_model, "decision_function"):
            margin = float(self.feature_model.decision_function(values)[0])
            return float(1.0 / (1.0 + np.exp(-margin)))
        return None

    def predict(self, url: str) -> dict[str, Any]:
        if not url or not str(url).strip():
            raise ValueError("No URL provided")

        typo_result = check_typosquatting(url)
        heuristic = heuristic_risk(url)
        features = heuristic["features"]

        if typo_result["is_typosquatting"]:
            return {
                "result": "phishing",
                "verdict": "Phishing",
                "is_phishing": True,
                "method": "typosquatting_rule",
                "risk_score": 1.0,
                "message": (
                    f"Typosquatting detected: domain \"{typo_result['original']}\" "
                    f"appears to impersonate \"{typo_result['matched_brand']}\"."
                ),
                "brand": typo_result["matched_brand"],
                "original_domain": typo_result["original"],
                "normalized_domain": typo_result["normalized"],
                "distance": typo_result["distance"],
                "signals": heuristic["reasons"],
                "scores": {
                    "heuristic": heuristic["score"],
                    "lstm": None,
                    "feature_model": None,
                    "combined": 1.0,
                },
            }

        lstm_score = self._predict_lstm_score(url)
        feature_score = self._predict_feature_score(features)
        heuristic_score = float(heuristic["score"])

        if feature_score is None:
            combined_score = (0.70 * lstm_score) + (0.30 * heuristic_score)
        else:
            combined_score = (
                0.45 * lstm_score
                + 0.35 * feature_score
                + 0.20 * heuristic_score
            )

        # Unknown URL defense: strong lexical signals should not be hidden by
        # a model that was trained mostly on famous or repeated domains.
        risk_score = max(combined_score, heuristic_score if heuristic_score >= 0.70 else 0.0)

        is_known_brand_exact = (
            typo_result["matched_brand"] is not None
            and typo_result["distance"] == 0
            and heuristic_score < 0.35
        )
        if is_known_brand_exact:
            risk_score = min(risk_score, heuristic_score + 0.05)

        is_phishing = False if is_known_brand_exact else risk_score >= 0.58

        result = "phishing" if is_phishing else "safe"
        method = "hybrid_model"
        if is_known_brand_exact:
            method = "trusted_brand_rule"
        elif heuristic_score >= 0.70 and risk_score >= 0.58:
            method = "heuristic_zero_day_rule"

        message = (
            "URL is likely phishing based on combined model and URL-structure signals."
            if is_phishing
            else "URL appears legitimate based on trusted-domain and URL-structure signals."
        )

        return {
            "result": result,
            "verdict": "Phishing" if is_phishing else "Legitimate",
            "is_phishing": is_phishing,
            "method": method,
            "message": message,
            "risk_score": round(float(risk_score), 4),
            "score": round(float(risk_score), 4),
            "brand": typo_result["matched_brand"],
            "original_domain": typo_result["original"],
            "normalized_domain": typo_result["normalized"],
            "distance": typo_result["distance"],
            "signals": heuristic["reasons"],
            "scores": {
                "heuristic": heuristic_score,
                "lstm": round(float(lstm_score), 4),
                "feature_model": (
                    None if feature_score is None else round(float(feature_score), 4)
                ),
                "combined": round(float(combined_score), 4),
            },
        }
