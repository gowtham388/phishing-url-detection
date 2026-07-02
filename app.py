"""
Flask backend for phishing URL detection.

Endpoints:
- GET  /health
- POST /predict
- POST /feedback
- POST /update-model
"""

from __future__ import annotations

import csv
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from data_feeds import DEFAULT_UPDATED_DATASET, update_training_dataset
from model_service import PhishingDetector
from training_pipeline import retrain


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
FEEDBACK_PATH = DATA_DIR / "feedback.csv"
UPDATE_TOKEN = os.getenv("MODEL_UPDATE_TOKEN", "").strip()

app = Flask(__name__, static_folder="static")
detector = PhishingDetector()

training_status: dict[str, Any] = {
    "running": False,
    "last_started_at": None,
    "last_finished_at": None,
    "last_error": None,
    "last_result": None,
}
training_lock = threading.Lock()


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = os.getenv("ALLOWED_ORIGIN", "*")
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Update-Token"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": detector.model is not None,
            "feature_model_loaded": detector.feature_model is not None,
            "training": training_status,
        }
    )


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return "", 204

    data = request.get_json(silent=True) or {}
    url = str(data.get("url", "")).strip()
    try:
        return jsonify(detector.predict(url))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": "Prediction failed", "details": str(exc)}), 500


@app.route("/feedback", methods=["POST", "OPTIONS"])
def feedback():
    if request.method == "OPTIONS":
        return "", 204

    data = request.get_json(silent=True) or {}
    url = str(data.get("url", "")).strip()
    label = str(data.get("label", "")).lower().strip()
    if not url or label not in {"phishing", "legitimate", "safe", "malicious"}:
        return jsonify({"error": "Provide url and label=phishing|legitimate"}), 400

    DATA_DIR.mkdir(exist_ok=True)
    file_exists = FEEDBACK_PATH.exists()
    with FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["url", "type", "source", "updated_at"])
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "url": url,
                "type": 1 if label in {"phishing", "malicious"} else 0,
                "source": "user_feedback",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    return jsonify({"status": "accepted", "feedback_path": str(FEEDBACK_PATH)})


def _authorized_update_request() -> bool:
    if not UPDATE_TOKEN:
        return True
    return request.headers.get("X-Update-Token", "") == UPDATE_TOKEN


def _run_update_job(options: dict[str, Any]) -> None:
    with training_lock:
        training_status.update(
            {
                "running": True,
                "last_started_at": datetime.now(timezone.utc).isoformat(),
                "last_finished_at": None,
                "last_error": None,
                "last_result": None,
            }
        )

    try:
        dataset_path = options.get("dataset_path")
        feed_result = None
        if options.get("refresh_data", True):
            feed_result = update_training_dataset(
                limit_per_feed=options.get("limit_per_feed", 5000),
                include_phishtank=options.get("include_phishtank", True),
                include_openphish=options.get("include_openphish", True),
            )
            dataset_path = feed_result["dataset_path"]
        elif not dataset_path:
            dataset_path = str(DEFAULT_UPDATED_DATASET)

        metrics = retrain(
            dataset_path=dataset_path,
            train_lstm=bool(options.get("train_lstm", False)),
            epochs=int(options.get("epochs", 5)),
        )
        detector.reload()
        result = {"feed_update": feed_result, "metrics": metrics}
        with training_lock:
            training_status.update(
                {
                    "running": False,
                    "last_finished_at": datetime.now(timezone.utc).isoformat(),
                    "last_result": result,
                }
            )
    except Exception as exc:
        with training_lock:
            training_status.update(
                {
                    "running": False,
                    "last_finished_at": datetime.now(timezone.utc).isoformat(),
                    "last_error": str(exc),
                }
            )


@app.route("/update-model", methods=["POST", "OPTIONS"])
def update_model():
    if request.method == "OPTIONS":
        return "", 204
    if not _authorized_update_request():
        return jsonify({"error": "Unauthorized"}), 401

    with training_lock:
        if training_status["running"]:
            return jsonify({"status": "already_running", "training": training_status}), 409
        training_status.update(
            {
                "running": True,
                "last_started_at": datetime.now(timezone.utc).isoformat(),
                "last_finished_at": None,
                "last_error": None,
                "last_result": None,
            }
        )

    options = request.get_json(silent=True) or {}
    thread = threading.Thread(target=_run_update_job, args=(options,), daemon=True)
    thread.start()
    return jsonify({"status": "started", "training": training_status}), 202


if __name__ == "__main__":
    app.run(debug=True, port=int(os.getenv("PORT", "5000")))
