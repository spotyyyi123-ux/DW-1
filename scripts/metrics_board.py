"""Metric booster: сводный лидерборд метрик + стекинг-ансамбль (Sprint 6, задача 4).

Собирает текущие метрики проекта из артефактов в один JSON/Markdown и считает
стекинг TF-IDF + Fast-DetectGPT на письмах (LR на train, метрики на test),
включая рабочую точку FPR<=1% на validation.

Выход: data/runs/sprint6/metrics_board.json + docs/notes/sprint6-metrics-board.md

Запуск: python scripts/metrics_board.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "data" / "runs" / "sprint6" / "metrics_board.json"
OUT_MD = ROOT / "docs" / "notes" / "sprint6-metrics-board.md"


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default if default is not None else {}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    total = len(y)
    score = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (p >= lo) & (p <= 1.0 if i == bins - 1 else p < hi)
        if mask.any():
            score += mask.sum() / total * abs(y[mask].mean() - p[mask].mean())
    return float(score)


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    out = {
        "n": int(len(y)),
        "auc": round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) == 2 else None,
        "f1": round(float(f1_score(y, (p >= thr).astype(int), zero_division=0)), 4),
        "ece": round(ece(y, p), 4),
    }
    return out


def best_threshold_fpr(y: np.ndarray, p: np.ndarray, max_fpr: float = 0.01) -> tuple[float, dict]:
    thresholds = np.unique(np.round(p, 4))
    best = (1.0, None)
    for thr in thresholds:
        pred = (p >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fpr = fp / max(1, int((y == 0).sum()))
        if fpr <= max_fpr:
            tpr = tp / max(1, int((y == 1).sum()))
            if best[1] is None or tpr > best[1]["tpr"]:
                best = (float(thr), {"tpr": round(tpr, 4), "fpr": round(fpr, 4)})
    return best


def stack_emails() -> list[dict]:
    fd_path = ROOT / "data/runs/sprint3/alina_email_scores.parquet"
    tf_path = ROOT / "data/runs/sprint3/tfidf_email_scores_aligned.parquet"
    rows = []
    if not (fd_path.exists() and tf_path.exists()):
        return rows
    fd = pd.read_parquet(fd_path)
    tf = pd.read_parquet(tf_path)
    merged = fd[["message_id", "label", "split", "criterion"]].merge(
        tf[["message_id", "criterion"]], on="message_id", suffixes=("_fd", "_tf")
    )
    tr = merged[merged.split == "train"]
    va = merged[merged.split == "validation"]
    te = merged[merged.split == "test"]
    X_tr = tr[["criterion_tf", "criterion_fd"]].to_numpy()
    X_va = va[["criterion_tf", "criterion_fd"]].to_numpy()
    X_te = te[["criterion_tf", "criterion_fd"]].to_numpy()
    clf = LogisticRegression().fit(X_tr, tr["label"])
    p_va = clf.predict_proba(X_va)[:, 1]
    p_te = clf.predict_proba(X_te)[:, 1]

    base = metrics_at(te["label"].to_numpy(), p_te)
    rows.append({"task": "emails", "method": "stack (LR на train)", **base})
    thr, point = best_threshold_fpr(va["label"].to_numpy(), p_va)
    y_te = te["label"].to_numpy()
    pred = (p_te >= thr).astype(int)
    if point:
        rows.append(
            {
                "task": "emails",
                "method": f"stack @ FPR<=1% (thr={thr:.2f})",
                "n": base["n"],
                "auc": base["auc"],
                "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
                "ece": base["ece"],
                "operating_point": point,
            }
        )
    return rows


def board() -> list[dict]:
    rows: list[dict] = []

    # RU: sprint5 (train_direction) + sprint4/sprint3 для сравнения
    ru5 = read_json(ROOT / "reports/sprint5-ru/metrics.json", {})
    cell5 = ((ru5.get("metrics") or {}).get("train_direction") or {})
    after5 = cell5.get("after") or {}
    if after5:
        rows.append({"task": "RU", "method": "Qwen2.5-0.5B, train_direction (Sprint 5)",
                     "auc": after5.get("roc_auc"), "f1": after5.get("f1"),
                     "ece": after5.get("ece"), "n": cell5.get("n_test")})
    # RU v4 (Sprint 6): методы из reports/sprint6-ru/metrics.json
    ru6 = read_json(ROOT / "reports/sprint6-ru/metrics.json", {})
    for label, key in (
        ("RU TF-IDF (Sprint 6)", "tfidf_ru"),
        ("RU ensemble TF-IDF+Qwen (Sprint 6)", "ensemble_tfidf_qwen"),
        ("RU ensemble RuBERT+TF-IDF+Qwen (Sprint 6)", "ensemble_rubert_tfidf_qwen"),
    ):
        cell = (ru6.get("metrics") or {}).get(key) or {}
        if cell:
            rows.append({"task": "RU", "method": label, "auc": cell.get("roc_auc"),
                         "f1": cell.get("f1"), "ece": cell.get("ece"),
                         "n": ru6.get("n_test")})
    # RU v5 (Sprint 6, ветка w2): лексический ансамбль на CoAT
    ruv5 = read_json(ROOT / "reports/ru-v5/coat-lexical-large.metrics.json", {})
    v5 = (ruv5.get("test") or {}).get("lexical") or {}
    if v5:
        rows.append({"task": "RU", "method": "RU v5 лексический ансамбль (CoAT, 110k)",
                     "auc": v5.get("roc_auc"), "f1": v5.get("f1_at_0_5"),
                     "ece": None, "n": (ruv5.get("split_counts") or {}).get("test")})

    llm3 = read_json(ROOT / "reports/sprint3-llm/metrics.json", {})
    for det in ("gptneo", "qwen"):
        cell = ((llm3.get(det) or {}).get("ru") or {}).get("after") or {}
        if cell:
            rows.append({"task": "RU", "method": f"{det} (Sprint 3)",
                         "auc": cell.get("roc_auc"), "f1": cell.get("f1"),
                         "ece": cell.get("ece")})

    # Images: v3 (Sprint 6) с дельтой от v2, если есть
    im3 = read_json(ROOT / "data/runs/sprint6/images/metrics.json", {})
    if im3.get("metrics"):
        for m in im3["metrics"]:
            if m.get("attack") in ("clean", "resize25", "crop80"):
                v3 = m.get("v3") or {}
                v2 = m.get("v2") or {}
                rows.append({"task": "images",
                             "method": f"CIFAKE v3 {m['attack']} (v2 {v2.get('auc')} → {v3.get('auc')})",
                             "auc": v3.get("auc"), "f1": v3.get("f1"),
                             "ece": v3.get("ece"), "n": v3.get("n")})
    else:
        im = read_json(ROOT / "data/runs/sprint5/images/metrics.json", {})
        for m in im.get("metrics", []):
            if m.get("attack") in ("clean", "resize25", "crop80"):
                rows.append({"task": "images", "method": f"CIFAKE {m['attack']}",
                             "auc": m.get("auc"), "f1": m.get("f1"), "ece": m.get("ece"),
                             "n": m.get("n")})

    # QR: raw vs v2
    qr = read_json(ROOT / "reports/sprint5-qr/metrics.json", {})
    q = qr.get("summary") or {}
    for name, label in (("raw", "QR raw"), ("v2", "QR v2")):
        if name in q:
            rows.append({"task": "QR", "method": label,
                         "correct": q[name].get("correct"), "total": q[name].get("total"),
                         "accuracy": round(q[name].get("correct", 0) / max(1, q[name].get("total", 1)), 4)})

    # BCubed (прокси-gold, Sprint 3)
    cb = read_json(ROOT / "data/runs/sprint3/campaigns/eval/metrics.json", {})
    base = cb.get("baseline_bcubed") or {}
    v2 = cb.get("bcubed") or {}
    for label, b in (("BCubed baseline", base), ("BCubed LSH+HDBSCAN", v2)):
        if b:
            rows.append({"task": "campaigns", "method": label,
                         "bcubed_f1": b.get("f1"), "precision": b.get("precision"),
                         "recall": b.get("recall")})

    # Атаки: intent-деградация (600 писем)
    att = ROOT / "data/runs/sprint2/attacks/attack_summary.csv"
    if att.exists():
        worst = 0.0
        with open(att, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                worst = max(worst, float(r["degradation_intent_pct"]))
        rows.append({"task": "attacks", "method": "intent max degradation (7 атак, 600)",
                     "degradation_pct": round(worst, 2)})

    # Атаки v2: локальная часть на лицензионном subset (390 писем)
    partial = read_json(ROOT / "data/runs/sprint6/attacks/partial_eval.json", {})
    prow = partial.get("rows") or []
    if prow:
        clean = next((r for r in prow if r["attack"] == "clean"), None)
        base_intent = clean["intent_tpr"] if clean else None
        worst = min(prow, key=lambda r: r["intent_tpr"])
        drop = round(100 * (base_intent - worst["intent_tpr"]), 2) if base_intent else None
        rows.append({
            "task": "attacks",
            "method": f"v2 локально (390): худшая intent-атака {worst['attack']}",
            "intent_tpr": worst["intent_tpr"], "intent_drop_pp": drop,
            "prov_tpr": worst["prov_tpr"],
        })

    rows.extend(stack_emails())
    return rows


def main() -> int:
    rows = board()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Sprint 6 — лидерборд метрик", "",
             "Собрано из артефактов (`data/runs/*`, `reports/*`).", "",
             "| Задача | Метод | Показатель |", "|---|---|---|"]
    for r in rows:
        for key in ("auc", "f1", "ece", "bcubed_f1", "precision", "recall", "accuracy"):
            if isinstance(r.get(key), float):
                r[key] = round(r[key], 4)
        if r.get("task") in ("emails", "RU", "images"):
            detail = f"AUC {r.get('auc')} · F1 {r.get('f1')} · ECE {r.get('ece')}"
            if r.get("n"):
                detail += f" · n={r['n']}"
        elif r.get("task") == "QR":
            detail = f"{r.get('correct')}/{r.get('total')} ({r.get('accuracy')})"
        elif r.get("task") == "campaigns":
            detail = f"BCubed F1 {r.get('bcubed_f1')} · P {r.get('precision')} · R {r.get('recall')}"
        elif "intent_drop_pp" in r:
            detail = (f"intent TPR {r.get('intent_tpr')} · падение {r.get('intent_drop_pp')} п.п. · "
                      f"prov TPR {r.get('prov_tpr')}")
        else:
            detail = f"деградация {r.get('degradation_pct')}%"
        lines.append(f"| {r.get('task')} | {r.get('method')} | {detail} |")
    lines += ["", "## Примечания", "",
              "- QR: accuracy — доля корректно декодированных QR на синтетическом наборе.",
              "- BCubed — прокси-gold (TF-IDF cosine); human gold — задача Жеки.",
              "- Атаки: intent max degradation по 7 атакам на 600 письмах.",
              "- emails: стекинг TF-IDF + Fast-DetectGPT (LR на train), test — общие письма."]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{'задача':10}{'метод':38}{'AUC':>7}{'F1':>7}{'ECE':>7}")
    print("-" * 70)
    for r in rows:
        print(f"{str(r.get('task')):10}{str(r.get('method'))[:38]:38}"
              f"{str(r.get('auc', '—')):>7}{str(r.get('f1', '—')):>7}{str(r.get('ece', '—')):>7}")
    print(f"\nлидерборд: {OUT_JSON}\nотчёт: {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
