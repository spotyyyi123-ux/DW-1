"""API DW-1 (SPEC §3). Запуск: uvicorn dw1.api.app:app (extras: pip install -e '.[api]')."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

try:
    from fastapi import FastAPI, HTTPException, UploadFile
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles
except ImportError as exc:  # pragma: no cover
    raise SystemExit("API требует extras: pip install -e '.[api]'") from exc

from dw1.pipeline import analyze

app = FastAPI(
    title="DW-1 enrichment API",
    version="0.1.0",
    description="Explainable spam-enrichment (M0 skeleton). Evidence JSON v1 — SPEC §4.1",
)

WEB = Path(__file__).with_name("web")
ROOT = Path(os.environ.get("DW1_REPO_ROOT", Path(__file__).resolve().parents[3]))
MAX_EMAIL_BYTES = 20 * 1024 * 1024
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def workspace():
    return FileResponse(WEB / "index.html")


@app.get("/v1/ui/demo")
def demo() -> dict:
    return analyze(WEB / "demo.eml").to_dict()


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
    campaigns = _read_report("data/runs/sprint6/campaigns/status.json")
    return {
        "images": {"metrics": images.get("metrics", []), "scope": images.get("scope")}
        if images
        else None,
        "ru": {"n_test": ru.get("n_test"), "metrics": ru.get("metrics", {})} if ru else None,
        "ru_improved": {k: improved_ru.get(k) for k in ("n", "candidate", "baseline", "scope")}
        if improved_ru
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
    """Принимает .eml, возвращает Evidence JSON v1."""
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
        return evidence.to_dict()


@app.get("/v1/message/{message_id}")
async def v1_message(message_id: str) -> dict:
    return {"message_id": message_id, "status": "M0 stub: хранилище evidence появится в M5"}


@app.get("/v1/campaign/{campaign_id}")
async def v1_campaign(campaign_id: str) -> dict:
    return {"campaign_id": campaign_id, "status": "M0 stub: кластеризация появится в M4"}


@app.get("/v1/explain/{message_id}")
async def v1_explain(message_id: str) -> dict:
    return {"message_id": message_id, "status": "M0 stub: объяснения появятся в M6"}
