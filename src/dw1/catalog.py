"""Сводный JSON по каталогу писем (batch summary, приёмка п. 4.1.6).

Запуск: python scripts/catalog_summary.py --dir <каталог .eml> --out summary.json
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from dw1.pipeline import analyze
from dw1.report import build_report


def _folder_of(relative: str) -> str:
    parent = Path(relative).parent.as_posix()
    return parent if parent and parent != "." else "(корень)"


def summarize_directory(directory: str | Path, *, limit: int | None = None) -> dict:
    """Прогоняет все .eml в каталоге (рекурсивно) и собирает summary."""
    root = Path(directory)
    files = sorted(p for p in root.rglob("*.eml") if p.is_file())
    if limit is not None:
        files = files[:limit]
    started = time.time()
    processed = 0
    errors: list[dict] = []
    by_folder: dict[str, dict] = {}
    by_verdict: Counter[str] = Counter()
    by_language: Counter[str] = Counter()
    threshold_by_lang: dict[str, float] = {}
    probabilities: list[float] = []

    for path in files:
        relative = path.relative_to(root).as_posix()
        folder = _folder_of(relative)
        slot = by_folder.setdefault(folder, {"total": 0, "ai": 0, "human": 0, "insufficient": 0})
        slot["total"] += 1
        try:
            evidence = analyze(path).to_dict()
            report = build_report(evidence)
        except Exception as exc:  # noqa: BLE001
            errors.append({"file": relative, "error": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        processed += 1
        code = report["verdict_code"]
        by_verdict[code] += 1
        by_language[report["language"]] += 1
        threshold_by_lang.setdefault(report["language"], report["threshold"])
        probabilities.append(float(report["overall_ai_index"]))
        if code == "ai":
            slot["ai"] += 1
        elif code == "human":
            slot["human"] += 1
        else:
            slot["insufficient"] += 1

    elapsed = time.time() - started
    return {
        "directory": str(root),
        "report_version": "dw1-report-v1",
        "method": "dw1-evidence-v1 + features_span_v1 (DoctorWeb1-adapted)",
        "threshold_by_lang": threshold_by_lang,
        "threshold_source": (
            "env" if threshold_by_lang and report_threshold_from_env() else "calibration"
        ),
        "total_files": len(files),
        "processed": processed,
        "errors_count": len(errors),
        "ai_count": by_verdict.get("ai", 0),
        "human_count": by_verdict.get("human", 0),
        "by_verdict": dict(by_verdict),
        "by_language": dict(by_language),
        "by_folder": by_folder,
        "mean_overall_ai_index": (
            round(sum(probabilities) / len(probabilities), 4) if probabilities else None
        ),
        "elapsed_seconds": round(elapsed, 3),
        "sec_per_email": round(elapsed / processed, 4) if processed else None,
        "errors": errors,
    }


def report_threshold_from_env() -> bool:
    """True, если порог задан в настройках (env/.env), а не взят из калибровки."""
    from dw1 import settings

    for language in ("en", "ru"):
        if settings.explicit_verdict_threshold(language) is not None:
            return True
    return False
