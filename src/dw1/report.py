"""DW-1 Report JSON — поля приёмки поверх Evidence JSON v1 (п. 4.1.6, табл. 3 ТЗ).

Даёт: file_id, metadata, overall_ai_index, verdict (бинарный, по порогу из настроек),
threshold, ai_zones_detected, zones (предложения и символьные границы),
method, explanation/reasons (по-русски), feature_contributions, sentence_scores,
language, assessment_status. Две оси (`ai_provenance`, `intent`) Evidence сохраняются.

Features-детектор адаптирован из lexndra/DoctorWeb1 (разрешение авторов;
`reference/doctorweb1_v1/NOTICE.md`).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from dw1 import settings
from dw1.eval.dw1_v1_metrics import predicted_intervals
from dw1.models.features_span import FEATURE_DESCRIPTIONS_RU, FeatureDetector

log = logging.getLogger("dw1.report")
REPORT_VERSION = "dw1-report-v1"
METHOD_WITH_FEATURES = "dw1-evidence-v1 + features_span_v1 (DoctorWeb1-adapted)"
METHOD_FUSION_ONLY = "dw1-evidence-v1 (fusion only)"

_MODEL: FeatureDetector | None = None
_MODEL_TRIED = False


def reset_cache() -> None:
    """Сброс кэша модели features (для тестов)."""
    global _MODEL, _MODEL_TRIED
    _MODEL = None
    _MODEL_TRIED = False


def _load_detector() -> FeatureDetector | None:
    global _MODEL, _MODEL_TRIED
    if _MODEL_TRIED:
        return _MODEL
    _MODEL_TRIED = True
    path = settings.features_model_path()
    if not path.exists():
        log.info("features-модель не найдена: %s", path)
        return None
    try:
        _MODEL = FeatureDetector.load(path)
    except Exception as exc:  # noqa: BLE001
        log.warning("не удалось загрузить features-модель: %s", exc)
        _MODEL = None
    return _MODEL


def _load_calibration() -> dict:
    path = settings.features_calibration_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def detect_language(text: str) -> str:
    """ru, если среди букв заметна доля кириллицы; иначе en."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "en"
    cyrillic = sum("\u0400" <= ch <= "\u04ff" for ch in letters)
    return "ru" if cyrillic / len(letters) >= 0.3 else "en"


def _resolve_threshold(language: str, calibration: dict, has_features: bool) -> tuple[float, str]:
    explicit = settings.explicit_verdict_threshold(language)
    if explicit is not None:
        return explicit, "env"
    if has_features and calibration:
        by_lang = calibration.get("doc_threshold_by_lang") or {}
        if language in by_lang:
            return float(by_lang[language]), "calibration"
        if "doc_threshold" in calibration:
            return float(calibration["doc_threshold"]), "calibration"
    return 0.5, "default"


def _fallback_index(fusion: dict) -> float:
    axis = fusion.get("ai_provenance") or {}
    label = str(axis.get("label") or "unknown")
    confidence = float(axis.get("confidence") or 0.0)
    if label in ("ai_generated", "ai_polished"):
        return confidence
    if label == "human":
        return 1.0 - confidence
    return 0.0


def _russian_axis(label: str) -> str:
    return {
        "ai_generated": "сгенерировано ИИ",
        "ai_polished": "отредактировано ИИ",
        "human": "написано человеком",
        "template": "шаблон",
        "unknown": "не определено",
        "phishing": "фишинг",
        "spam": "спам",
        "legitimate": "легитимно",
    }.get(label, label)


def _reasons(axes: dict, feat: FeatureDetector | None, out: Any) -> list[str]:
    reasons: list[str] = []
    for axis_name, axis_ru in (("ai_provenance", "происхождение"), ("intent", "намерение")):
        axis = axes.get(axis_name) or {}
        label = str(axis.get("label") or "unknown")
        conf = float(axis.get("confidence") or 0.0)
        reasons.append(
            f"{axis_ru}: {_russian_axis(label)} (уверенность {conf:.2f})"
        )
    if out is not None and feat is not None:
        top = sorted(out.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        for name, value in top:
            description = FEATURE_DESCRIPTIONS_RU.get(name, name)
            reasons.append(f"{description}: вклад {value:+.3f}")
    return reasons


def build_report(evidence: dict | Any, *, subject: str | None = None) -> dict:
    """Строит поля отчёта по Evidence JSON v1 (dict или Evidence)."""
    data = evidence.to_dict() if hasattr(evidence, "to_dict") else dict(evidence)
    parts = data.get("parts") or {}
    body = str((parts.get("body_text") or {}).get("text") or "")
    subj = subject if subject is not None else str((parts.get("subject") or {}).get("text") or "")
    headers = parts.get("headers") or {}
    text_for_lang = f"{subj}\n{body}".strip()
    language = detect_language(text_for_lang)

    calibration = _load_calibration()
    detector = _load_detector()
    scoring_text = body if body.strip() else subj
    out = None
    if detector is not None and scoring_text.strip():
        try:
            out = detector.score(scoring_text)
        except Exception as exc:  # noqa: BLE001
            log.warning("features-детектор не смог оценить текст: %s", exc)
            out = None

    has_features = out is not None
    threshold, threshold_source = _resolve_threshold(language, calibration, has_features)
    assessment_status = "ok" if (body.strip() or subj.strip()) else "insufficient_data"
    intervals_count = 0

    if out is not None:
        overall = float(out.prob)
        method = METHOD_WITH_FEATURES
        sthr = float(calibration.get("sentence_threshold", 0.5)) if calibration else 0.5
        intervals = predicted_intervals(out.sentences, sthr)
        intervals_count = len(intervals)
        sentence_scores = [
            {"start": s.start, "end": s.end, "prob": round(float(s.prob), 4)}
            for s in out.sentences
        ]
        zones = [
            {
                "element": "body_text",
                "length": len(body),
                "text_ai_probability": round(overall, 4),
                "sentence_scores": sentence_scores,
                "ai_char_intervals": intervals,
            }
        ]
        contributions = {k: round(float(v), 4) for k, v in out.contributions.items()}
        key_signals = {k: round(float(v), 4) for k, v in out.signals.items()}
        ai_zones = ["body_text"] if intervals else []
        sentences_for_report = sentence_scores
    else:
        fusion = data.get("fusion") or {}
        overall = _fallback_index(fusion)
        method = METHOD_FUSION_ONLY
        zones = []
        contributions = {}
        key_signals = {}
        ai_zones = []
        sentences_for_report = []
        # элементы, которые наша фузия считает ИИ-происхождением
        for element, block in (data.get("signals") or {}).items():
            if isinstance(block, dict):
                sig = block.get("ai_provenance") or {}
                if sig.get("label") in ("ai_generated", "ai_polished"):
                    ai_zones.append(element)

    if assessment_status != "ok":
        verdict, verdict_code = settings.VERDICT_INSUFFICIENT, "insufficient_data"
    elif overall >= threshold:
        verdict, verdict_code = settings.VERDICT_AI, "ai"
    else:
        verdict, verdict_code = settings.VERDICT_HUMAN, "human"

    axes: dict[str, dict] = {}
    for axis_name in ("ai_provenance", "intent"):
        axis = (data.get("fusion") or {}).get(axis_name) or {}
        axes[axis_name] = {
            "label": axis.get("label"),
            "confidence": axis.get("confidence"),
            "calibrated_confidence": axis.get("calibrated_confidence"),
        }
    reasons = _reasons(axes, detector if has_features else None, out if has_features else None)
    for counter in (data.get("explanations") or {}).get("counter_evidence") or []:
        reasons.append(str(counter).replace("гаситель:", "ослабляет:"))
    explanation = (
        f"Индекс ИИ {overall:.3f} при пороге {threshold:.3f} (язык {language}): "
        f"{verdict}. Фрагментов ИИ: {intervals_count}; "
        f"элементов с признаками ИИ: {len(ai_zones)}."
    )
    if not has_features:
        explanation += " Детектор фрагментов недоступен — вердикт по фузии Evidence."
    if assessment_status != "ok":
        explanation = "Текст письма пуст — недостаточно данных для вердикта."

    source = str((data.get("ingest") or {}).get("source") or "")
    file_name = Path(source).name if source else str(data.get("message_id") or "")
    return {
        "report_version": REPORT_VERSION,
        "file_id": str(data.get("message_id") or ""),
        "file_name": file_name,
        "metadata": {
            "from": headers.get("from", ""),
            "to": headers.get("to", ""),
            "subject": subj,
            "date": headers.get("date_tz", ""),
            "source": source,
        },
        "overall_ai_index": round(overall, 4),
        "verdict": verdict,
        "verdict_code": verdict_code,
        "threshold": round(threshold, 4),
        "threshold_source": threshold_source,
        "ai_zones_detected": ai_zones,
        "zones": zones,
        "method": method,
        "explanation": explanation,
        "reasons": reasons,
        "feature_contributions": contributions,
        "sentence_scores": sentences_for_report,
        "key_signals": key_signals,
        "language": language,
        "assessment_status": assessment_status,
        "axes": axes,
    }
