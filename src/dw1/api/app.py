"""API DW-1 (SPEC §3). Запуск: uvicorn dw1.api.app:app (extras: pip install -e '.[api]')."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Literal

try:
    from fastapi import FastAPI, HTTPException, UploadFile
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise SystemExit("API требует extras: pip install -e '.[api]'") from exc

from dw1.api import store
from dw1.pipeline import analyze

ROOT = Path(__file__).resolve().parents[3]

app = FastAPI(
    title="DW-1 enrichment API",
    version="0.2.0",
    description="Explainable spam-enrichment: Evidence JSON v1 (SPEC §4.1), фидбек SOC-аналитика",
)


class FeedbackIn(BaseModel):
    message_id: str
    axis: str = ""
    verdict: Literal["agree", "disagree", "unsure"]
    note: str = ""


@app.post("/v1/analyze")
async def v1_analyze(file: UploadFile) -> dict:
    """Принимает .eml, возвращает Evidence JSON v1 и сохраняет его для /v1/message."""
    if not (file.filename or "").lower().endswith(".eml"):
        raise HTTPException(status_code=400, detail="ожидается файл .eml")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.eml"
        path.write_bytes(await file.read())
        evidence = analyze(path).to_dict()
    store.save_message(evidence)
    return evidence


@app.get("/v1/message/{message_id}")
async def v1_message(message_id: str) -> dict:
    evidence = store.get_message(message_id)
    if evidence is None:
        raise HTTPException(status_code=404, detail="письмо не найдено")
    return evidence


@app.get("/v1/campaign/{campaign_id}")
async def v1_campaign(campaign_id: str) -> dict:
    index_path = Path(
        os.environ.get("DW1_CAMPAIGN_INDEX", str(ROOT / "data/runs/sprint1/campaign_index.json"))
    )
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="индекс кампаний не найден")
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    for entry in entries:
        if str(entry.get("cluster_id")) == campaign_id:
            return {
                "campaign_id": campaign_id,
                "size": entry.get("size"),
                "representative_text": entry.get("representative_text", ""),
            }
    raise HTTPException(status_code=404, detail="кампания не найдена")


@app.get("/v1/explain/{message_id}")
async def v1_explain(message_id: str) -> dict:
    evidence = store.get_message(message_id)
    if evidence is None:
        raise HTTPException(status_code=404, detail="письмо не найдено")
    return {
        "message_id": message_id,
        "explanations": evidence.get("explanations", {}),
        "fusion": evidence.get("fusion", {}),
    }


@app.post("/v1/feedback")
async def v1_feedback(payload: FeedbackIn) -> dict:
    """Фидбек SOC-аналитика: пишется в SQLite (данные для дообучения, SPEC §6 W5)."""
    feedback_id = store.save_feedback(
        payload.message_id, payload.axis, payload.verdict, payload.note
    )
    return {"status": "saved", "id": feedback_id, "message_id": payload.message_id}


@app.get("/v1/feedback/{message_id}")
async def v1_feedback_list(message_id: str) -> dict:
    return {"message_id": message_id, "feedback": store.get_feedback(message_id)}
