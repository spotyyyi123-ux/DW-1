"""Оценка features-детектора (адаптирован из DoctorWeb1) на DW1 v1 test.

Метрики приёмки: ROC-AUC, F1 на калиброванном пороге (по языку), FPR на письмах
человека, FPR на легитимных рассылках, partial ROC-AUC (human vs mixed),
char-F1 (микро по не-пробельным символам) на mixed, char-F1 на всех AI,
zone recall; bootstrap-CI для AUC.

Модель и калибровка: reference/doctorweb1_v1/models/{feature_model,calibration}.json
(адаптированные веса проекта DoctorWeb1; см. NOTICE.md).
Выход: data/runs/dw1_v1/metrics.json + docs/notes/dw1-v1-metrics.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.eval.dw1_v1_metrics import (  # noqa: E402
    bootstrap_auc_ci,
    char_prf,
    fpr_at,
    predicted_intervals,
    prf_at,
    safe_auc,
    thresholds_for,
)
from dw1.models.features_span import FeatureDetector  # noqa: E402
from dw1.models.span_text import overlap  # noqa: E402

DATA = ROOT / "reference" / "doctorweb1_v1"
MODELS = DATA / "models"
OUT = ROOT / "data" / "runs" / "dw1_v1" / "metrics.json"
MD = ROOT / "docs" / "notes" / "dw1-v1-metrics.md"

CRITERIA = {
    "roc_auc": 0.7,
    "f1": 0.7,
    "fpr_human": 0.2,
    "fpr_marketing": 0.2,
    "roc_auc_partial": 0.7,
    "char_f1_partial": 0.6,
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def main() -> int:
    test = read_jsonl(DATA / "test.jsonl")
    calibration = json.loads((MODELS / "calibration.json").read_text(encoding="utf-8"))
    detector = FeatureDetector.load(MODELS / "feature_model.json")

    t0 = time.time()
    outs = [detector.score(row["text"]) for row in test]
    sec_per_text = (time.time() - t0) / max(1, len(test))

    y = np.array([row["label"] for row in test])
    s = np.array([out.prob for out in outs])
    langs = [row["language"] for row in test]
    thr = thresholds_for(langs, calibration)
    sthr = float(calibration["sentence_threshold"])
    human = y == 0
    mk = np.array([row["label"] == 0 and row["email_type"] == "marketing" for row in test])
    mixed = np.array([row["label_name"] == "mixed" for row in test])

    m: dict = {
        "method": "features (sentence TF-IDF + document LR; adapted from DoctorWeb1)",
        "n_test": len(test),
        "threshold": float(calibration["doc_threshold"]),
        "threshold_by_lang": calibration.get("doc_threshold_by_lang"),
        "sentence_threshold": sthr,
        "sec_per_text": round(sec_per_text, 4),
    }
    m["roc_auc"] = safe_auc(y, s)
    m["roc_auc_ci95"] = bootstrap_auc_ci(y, s, 1000, 42)
    m.update(prf_at(y, s, thr))
    m["fpr_human"] = fpr_at(y, s, thr)
    hm = human & mk
    m["n_marketing_human"] = int(hm.sum())
    m["fpr_marketing"] = float((s[hm] >= thr[hm]).mean()) if hm.any() else None

    sel = human | mixed
    m["n_partial"] = int(sel.sum())
    m["roc_auc_partial"] = safe_auc(y[sel], s[sel])

    pred_iv = {i: predicted_intervals(outs[i].sentences, sthr) for i in range(len(test))}
    mixed_idx = [i for i in range(len(test)) if mixed[i]]
    m["char_partial"] = char_prf(
        [test[i]["text"] for i in mixed_idx],
        [test[i]["ai_char_intervals"] for i in mixed_idx],
        [pred_iv[i] for i in mixed_idx],
    )
    m["char_f1_partial"] = m["char_partial"]["f1"]
    ai_idx = [i for i in range(len(test)) if y[i] == 1]
    m["char_all_ai"] = char_prf(
        [test[i]["text"] for i in ai_idx],
        [test[i]["ai_char_intervals"] for i in ai_idx],
        [pred_iv[i] for i in ai_idx],
    )
    hits = [
        any(
            overlap(tuple(p), tuple(g)) > 0
            for p in pred_iv[i]
            for g in test[i]["ai_char_intervals"]
        )
        for i in ai_idx
    ]
    m["zone_recall"] = float(np.mean(hits)) if hits else None

    # Разрезы по языку и источнику (ROC-AUC/F1/FPR там, где есть оба класса).
    for key in ("language", "source"):
        breakdown: dict[str, dict] = {}
        for value in sorted({row[key] for row in test}):
            idx = np.array([row[key] == value for row in test])
            part = {
                "n": int(idx.sum()),
                "human": int((y[idx] == 0).sum()),
                "ai": int((y[idx] == 1).sum()),
            }
            if len(set(y[idx].tolist())) > 1:
                part["roc_auc"] = safe_auc(y[idx], s[idx])
                part["f1"] = prf_at(y[idx], s[idx], thr[idx])["f1"]
                part["fpr_human"] = fpr_at(y[idx], s[idx], thr[idx])
            breakdown[str(value)] = part
        m[key] = breakdown

    checks = {}
    for name, limit in CRITERIA.items():
        value = m.get(name)
        if name.startswith("fpr"):
            passed = value is not None and value <= limit
            op = "<="
        else:
            passed = value is not None and value >= limit
            op = ">="
        checks[name] = {"value": value, "threshold": limit, "op": op, "pass": bool(passed)}
    m["criteria"] = checks
    m["model_params"] = detector.params

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

    ci = m["roc_auc_ci95"]
    lines = [
        "# Метрики DW1 v1 (публичная часть теста) — features-детектор",
        "",
        "Детектор: sentence TF-IDF (word 1–2, char 2–4) + document LR, адаптирован из",
        "`lexndra/DoctorWeb1` (разрешение авторов; см. `reference/doctorweb1_v1/NOTICE.md`).",
        "Данные: `reference/doctorweb1_v1/test.jsonl` (1903 публичных записи; 144 частных",
        "письма кейса Заказчика в репозиторий не входят и здесь не оцениваются).",
        "",
        "| Метрика (табл. 3 ТЗ) | Значение | Требование | Статус |",
        "|---|---:|---:|:---:|",
        f"| ROC-AUC по бинарной метке | {_fmt(m['roc_auc'])} | ≥ 0.70 | {'PASS' if checks['roc_auc']['pass'] else 'FAIL'} |",
        f"| F1 на калиброванном пороге | {_fmt(m['f1'])} | ≥ 0.70 | {'PASS' if checks['f1']['pass'] else 'FAIL'} |",
        f"| FPR на письмах человека | {_fmt(m['fpr_human'])} | ≤ 0.20 | {'PASS' if checks['fpr_human']['pass'] else 'FAIL'} |",
        f"| FPR на легитимных рассылках | {_fmt(m['fpr_marketing'])} | ≤ 0.20 | {'PASS' if checks['fpr_marketing']['pass'] else 'FAIL'} |",
        f"| ROC-AUC: частично сгенерированные vs человек | {_fmt(m['roc_auc_partial'])} | ≥ 0.70 | {'PASS' if checks['roc_auc_partial']['pass'] else 'FAIL'} |",
        f"| Локализация: F1 по символам (mixed) | {_fmt(m['char_f1_partial'])} | ≥ 0.60 | {'PASS' if checks['char_f1_partial']['pass'] else 'FAIL'} |",
        f"| Полнота выявления сгенерированных зон | {_fmt(m['zone_recall'])} | не предъявляется | — |",
        "",
        f"Precision {_fmt(m['precision'])}, recall {_fmt(m['recall'])}, accuracy {_fmt(m['accuracy'])}; "
        f"пороги по языкам: {m['threshold_by_lang']}; 95% ДИ ROC-AUC "
        f"[{_fmt(ci['low'])}; {_fmt(ci['high'])}] (bootstrap, {ci['iters']} итераций).",
        f"Среднее время: {m['sec_per_text']} с/текст (CPU). Порог локализации: {sthr}.",
        "",
        "## Разрез по языку",
        "",
        "| Язык | n | human | ai | ROC-AUC | F1 | FPR human |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for value, part in m["language"].items():
        lines.append(
            f"| {value} | {part['n']} | {part['human']} | {part['ai']} | "
            f"{_fmt(part.get('roc_auc'))} | {_fmt(part.get('f1'))} | {_fmt(part.get('fpr_human'))} |"
        )
    lines += [
        "",
        "## Разрез по источнику",
        "",
        "| Источник | n | human | ai | ROC-AUC | F1 | FPR human |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for value, part in m["source"].items():
        lines.append(
            f"| {value} | {part['n']} | {part['human']} | {part['ai']} | "
            f"{_fmt(part.get('roc_auc'))} | {_fmt(part.get('f1'))} | {_fmt(part.get('fpr_human'))} |"
        )
    lines += [
        "",
        "Примечания: `features` — адаптированная модель с весами `reference/doctorweb1_v1/models/feature_model.json`",
        "(не переобучалась под наш бенчмарк; калибровка порогов из `calibration.json`, подобрана на их val).",
        "Char-F1 — микро-P/R/F1 по непробельным символам против `ai_char_intervals` (определение DoctorWeb1).",
        "Частная часть теста (144 письма кейса Заказчика) в публичный набор не входит.",
        "",
        "Полные метрики: `data/runs/dw1_v1/metrics.json`.",
    ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": checks, "char_partial": m["char_partial"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
