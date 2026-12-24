"""API DW-1 (SPEC §3). Запуск: uvicorn dw1.api.app:app (extras: pip install -e '.[api]')."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Literal

try:
    from fastapi import FastAPI, HTTPException, UploadFile
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise SystemExit("API требует extras: pip install -e '.[api]'") from exc

from dw1.api import store
from dw1.pipeline import analyze
from dw1.report import build_report

ROOT = Path(os.environ.get("DW1_REPO_ROOT", Path(__file__).resolve().parents[3]))
WEB = Path(__file__).with_name("web")
MAX_EMAIL_BYTES = 20 * 1024 * 1024

app = FastAPI(
    title="DW-1 enrichment API",
    version="0.3.0",
    description="Explainable spam-enrichment: Evidence JSON v1 (SPEC §4.1), SOC-карточка, фидбек",
)
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


class FeedbackIn(BaseModel):
    message_id: str
    axis: str = ""
    verdict: Literal["agree", "disagree", "unsure"]
    note: str = ""


@app.get("/", include_in_schema=False)
def workspace():
    return FileResponse(WEB / "index.html")


@app.get("/v1/ui/demo")
def demo() -> dict:
    data = analyze(WEB / "demo.eml").to_dict()
    data.update(build_report(data))
    return data


@app.get("/v1/ui/status")
def ui_status() -> dict:
    return {"status": "ready", "max_email_bytes": MAX_EMAIL_BYTES}


def _read_report(relative: str) -> dict | None:
    try:
        value = json.loads((ROOT / relative).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


@app.get("/v1/ui/metrics")
def ui_metrics() -> dict:
    # Allowlisted aggregate benchmark artifacts. Never expose raw mail or model files.
    images = _read_report("data/runs/sprint6/images/metrics.json")
    ru = _read_report("reports/sprint6-ru/metrics.json")
    improved_ru = _read_report("data/runs/ru-style-stack-expanded/metrics.json")
    ru_v5 = _read_report("reports/ru-v5/coat-lexical-large.metrics.json")
    campaigns = _read_report("data/runs/sprint6/campaigns/status.json")
    return {
        "images": {"metrics": images.get("metrics", []), "scope": images.get("scope")}
        if images
        else None,
        "ru": {"n_test": ru.get("n_test"), "metrics": ru.get("metrics", {})} if ru else None,
        "ru_improved": {k: improved_ru.get(k) for k in ("n", "candidate", "baseline", "scope")}
        if improved_ru
        else None,
        "ru_v5": {"test": ru_v5.get("test"), "split_counts": ru_v5.get("split_counts")}
        if ru_v5
        else None,
        "campaigns": {
            "status": campaigns.get("status"),
            "human_bcubed_f1": campaigns.get("human_bcubed_f1"),
        }
        if campaigns
        else None,
    }


@app.post("/v1/analyze")
async def v1_analyze(file: UploadFile) -> dict:
    """Принимает .eml, возвращает Evidence JSON v1 и сохраняет его для /v1/message."""
    if not (file.filename or "").lower().endswith(".eml"):
        raise HTTPException(status_code=400, detail="ожидается файл .eml")
    payload = await file.read(MAX_EMAIL_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Файл пуст")
    if len(payload) > MAX_EMAIL_BYTES:
        raise HTTPException(status_code=413, detail="Размер письма превышает 20 МиБ")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.eml"
        path.write_bytes(payload)
        evidence = await run_in_threadpool(analyze, path)
        data = evidence.to_dict()
        data.update(build_report(data))
    store.save_message(data)
    return data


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
