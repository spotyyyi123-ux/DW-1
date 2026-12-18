import json
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from dw1.api.app import app  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "sample.eml"


def _analyze(client):
    with open(FIX, "rb") as f:
        r = client.post("/v1/analyze", files={"file": ("sample.eml", f, "message/rfc822")})
    assert r.status_code == 200
    return r.json()


def test_analyze_stores_evidence_and_message_endpoint():
    client = TestClient(app)
    data = _analyze(client)
    message_id = data["message_id"]
    r = client.get(f"/v1/message/{message_id}")
    assert r.status_code == 200
    assert r.json()["message_id"] == message_id


def test_explain_endpoint_returns_explanations():
    client = TestClient(app)
    data = _analyze(client)
    r = client.get(f"/v1/explain/{data['message_id']}")
    assert r.status_code == 200
    body = r.json()
    assert "explanations" in body and "fusion" in body


def test_feedback_roundtrip_in_sqlite():
    client = TestClient(app)
    data = _analyze(client)
    message_id = data["message_id"]
    r = client.post(
        "/v1/feedback",
        json={"message_id": message_id, "axis": "intent", "verdict": "agree", "note": "ok"},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "saved"
    listed = client.get(f"/v1/feedback/{message_id}")
    assert listed.status_code == 200
    rows = listed.json()["feedback"]
    assert len(rows) == 1 and rows[0]["verdict"] == "agree" and rows[0]["axis"] == "intent"


def test_feedback_rejects_unknown_verdict():
    client = TestClient(app)
    r = client.post("/v1/feedback", json={"message_id": "x", "verdict": "maybe"})
    assert r.status_code == 422


def test_campaign_endpoint_reads_index(tmp_path, monkeypatch):
    index = tmp_path / "campaign_index.json"
    index.write_text(
        json.dumps([{"cluster_id": "campaign-0", "size": 2, "representative_text": "x"}]),
        encoding="utf-8",
    )
    monkeypatch.setenv("DW1_CAMPAIGN_INDEX", str(index))
    client = TestClient(app)
    r = client.get("/v1/campaign/campaign-0")
    assert r.status_code == 200
    assert r.json()["size"] == 2


def test_unknown_message_and_campaign_404():
    client = TestClient(app)
    assert client.get("/v1/message/nope").status_code == 404
    assert client.get("/v1/explain/nope").status_code == 404
    assert client.get("/v1/campaign/nope").status_code == 404


def test_feedback_export_to_jsonl(tmp_path):
    from dw1.api import store

    store.save_feedback("msg-1", "intent", "agree", "ok")
    store.save_feedback("msg-1", "ai_provenance", "disagree", "")
    out = tmp_path / "feedback.jsonl"
    assert store.export_feedback(out) == 2
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x]
    assert len(lines) == 2
    assert {x["verdict"] for x in lines} == {"agree", "disagree"}
    assert lines[0]["message_id"] == "msg-1"
