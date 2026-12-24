"""Тесты полей отчёта (verdict/threshold/zones/русские объяснения) и API."""

from pathlib import Path

import pytest

from dw1.pipeline import analyze
from dw1.report import build_report, detect_language
from dw1.settings import VERDICT_AI, VERDICT_HUMAN

FIX = Path(__file__).resolve().parent / "fixtures" / "sample.eml"
REPORT_KEYS = (
    "file_id",
    "metadata",
    "overall_ai_index",
    "verdict",
    "threshold",
    "ai_zones_detected",
    "zones",
    "method",
    "explanation",
    "reasons",
    "feature_contributions",
    "sentence_scores",
    "language",
    "assessment_status",
)


def test_report_has_required_fields():
    evidence = analyze(FIX)
    report = build_report(evidence)
    for key in REPORT_KEYS:
        assert key in report, key
    assert report["file_id"] == evidence.message_id
    assert report["verdict"] in (VERDICT_AI, VERDICT_HUMAN)
    assert 0.0 <= report["threshold"] <= 1.0
    assert 0.0 <= report["overall_ai_index"] <= 1.0
    assert report["language"] in ("en", "ru")
    assert report["assessment_status"] == "ok"
    assert report["method"]
    assert report["explanation"]
    assert report["reasons"]
    assert "zones" in report
    zone = report["zones"][0]
    assert zone["element"] == "body_text"
    body = evidence.parts.get("body_text", {}).get("text", "")
    for start, end in zone["ai_char_intervals"]:
        assert 0 <= start < end <= len(body)
    assert report["metadata"]["subject"] == evidence.parts.get("subject", {}).get("text", "")
    assert report["feature_contributions"]
    assert any("\u0400" <= ch <= "\u04ff" for ch in report["verdict"])
    assert any("\u0400" <= ch <= "\u04ff" for ch in report["explanation"])
    assert report["threshold_source"] in ("env", "calibration", "default")


def test_verdict_threshold_from_env(monkeypatch):
    evidence = analyze(FIX)
    monkeypatch.setenv("DW1_VERDICT_THRESHOLD", "0.0")
    report = build_report(evidence)
    assert report["threshold"] == 0.0
    assert report["threshold_source"] == "env"
    assert report["verdict"] == VERDICT_AI
    monkeypatch.setenv("DW1_VERDICT_THRESHOLD", "1.0")
    report = build_report(evidence)
    assert report["threshold"] == 1.0
    assert report["verdict"] == VERDICT_HUMAN


def test_language_detection():
    assert detect_language("Здравствуйте, это письмо на русском языке.") == "ru"
    assert detect_language("Hello, this is an English email.") == "en"
    assert detect_language("") == "en"


def test_api_analyze_returns_report_fields():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from dw1.api.app import app

    client = TestClient(app)
    with open(FIX, "rb") as handle:
        response = client.post(
            "/v1/analyze", files={"file": ("sample.eml", handle, "message/rfc822")}
        )
    assert response.status_code == 200
    data = response.json()
    for key in REPORT_KEYS:
        assert key in data, key
    assert data["file_id"] == data["message_id"]
    stored = client.get(f"/v1/message/{data['message_id']}").json()
    assert stored["verdict"] == data["verdict"]
