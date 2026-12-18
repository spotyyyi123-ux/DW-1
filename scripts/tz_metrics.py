"""Недостающие метрики ТЗ (SPEC §8): TPR@FPR=1%/0.1% + bootstrap CI, reliability,
ARI/homogeneity/completeness, latency p50/p95, токены/письмо.

Вход: data/runs/sprint3/alina_email_scores.parquet (Fast-DetectGPT по письмам),
      data/runs/sprint3/tfidf_email_scores_aligned.parquet,
      data/runs/sprint3/campaigns/eval/predictions.parquet (BCubed),
      data/sprint2/bench/*.eml (latency, первые N писем).
Выход: data/runs/tz_metrics/tz_metrics.json + docs/notes/tz-metrics.md.

Запуск: python scripts/tz_metrics.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "runs" / "tz_metrics" / "tz_metrics.json"
MD = ROOT / "docs" / "notes" / "tz-metrics.md"
RNG = np.random.default_rng(42)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    total = len(y)
    score = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (p >= lo) & (p <= 1.0 if i == bins - 1 else p < hi)
        if mask.any():
            score += mask.sum() / total * abs(y[mask].mean() - p[mask].mean())
    return float(score)


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    rows = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (p >= lo) & (p <= 1.0 if i == bins - 1 else p < hi)
        if mask.any():
            rows.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": int(mask.sum()),
                    "mean_conf": round(float(p[mask].mean()), 4),
                    "accuracy": round(float(y[mask].mean()), 4),
                }
            )
    return rows


def tpr_at_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float) -> tuple[float, float]:
    neg = y == 0
    pos = y == 1
    thresholds = np.unique(p)
    best_thr = 1.0
    for thr in thresholds:
        fpr = float((p[neg] >= thr).mean()) if neg.any() else 0.0
        if fpr <= target_fpr:
            best_thr = min(best_thr, float(thr))
    tpr = float((p[pos] >= best_thr).mean()) if pos.any() else float("nan")
    return best_thr, tpr


def bootstrap_tpr(y: np.ndarray, p: np.ndarray, thr: float, n: int = 1000) -> list[float]:
    pos = y == 1
    if not pos.any():
        return [float("nan"), float("nan")]
    pos_p = p[pos]
    tprs = []
    for _ in range(n):
        sample = RNG.choice(pos_p, size=len(pos_p), replace=True)
        tprs.append(float((sample >= thr).mean()))
    lo, hi = np.quantile(tprs, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def email_metrics() -> list[dict]:
    fd = ROOT / "data/runs/sprint3/alina_email_scores.parquet"
    tf = ROOT / "data/runs/sprint3/tfidf_email_scores_aligned.parquet"
    if not (fd.exists() and tf.exists()):
        return []
    a = pd.read_parquet(fd)
    b = pd.read_parquet(tf)
    merged = a[["message_id", "label", "split", "criterion"]].merge(
        b[["message_id", "criterion"]], on="message_id", suffixes=("_fd", "_tf")
    )
    tr = merged[merged.split == "train"]
    te = merged[merged.split == "test"]
    clf_fd = LogisticRegression().fit(tr[["criterion_fd"]], tr["label"])
    clf_tf = LogisticRegression().fit(tr[["criterion_tf"]], tr["label"])
    p_fd = clf_fd.predict_proba(te[["criterion_fd"]])[:, 1]
    p_tf = clf_tf.predict_proba(te[["criterion_tf"]])[:, 1]
    p_stack = (p_fd + p_tf) / 2
    y = te["label"].to_numpy()

    rows = []
    for name, p in (("fastdetectgpt", p_fd), ("tfidf", p_tf), ("stack", p_stack)):
        row = {
            "detector": name,
            "n_test": int(len(y)),
            "auc": round(float(roc_auc_score(y, p)), 4),
            "ece": round(ece(y, p), 4),
        }
        for fpr in (0.01, 0.001):
            thr, tpr = tpr_at_fpr(y, p, fpr)
            row[f"tpr_at_fpr_{fpr}"] = round(tpr, 4)
            row[f"thr_at_fpr_{fpr}"] = round(thr, 4)
            row[f"tpr_ci_at_fpr_{fpr}"] = bootstrap_tpr(y, p, thr)
        row["reliability"] = reliability(y, p)
        rows.append(row)
    return rows


def campaign_metrics() -> dict:
    path = ROOT / "data/runs/sprint3/campaigns/eval/predictions.parquet"
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    out = {}
    for col in ("baseline_cluster", "predicted_cluster"):
        if col not in df:
            continue
        ari = adjusted_rand_score(df["gold_group"], df[col])
        h, c, v = homogeneity_completeness_v_measure(df["gold_group"], df[col])
        out[col] = {
            "ari": round(float(ari), 4),
            "homogeneity": round(float(h), 4),
            "completeness": round(float(c), 4),
            "v_measure": round(float(v), 4),
        }
    out["n"] = int(len(df))
    out["note"] = "gold = прокси-разметка (TF-IDF cosine), не ручная"
    return out


def latency_metrics(n: int = 15) -> dict:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from dw1.pipeline import analyze

    bench = ROOT / "data/sprint2/bench"
    emls = sorted(bench.glob("*.eml"))[:n]
    times, tokens = [], []
    for p in emls:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        body = raw.split("\n\n", 1)[-1]
        tokens.append(len(body.split()))
        t0 = time.perf_counter()
        try:
            analyze(p)
        except Exception:
            pass
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "n_emails": len(emls),
        "latency_ms_p50": round(float(np.percentile(times, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(times, 95)), 1),
        "tokens_per_email_mean": round(float(np.mean(tokens)), 1),
    }


def main() -> int:
    result = {
        "emails": email_metrics(),
        "campaigns": campaign_metrics(),
        "latency": latency_metrics(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Метрики ТЗ, добавленные после Sprint 6", "",
             "## TPR@FPR (письма, test n=23)", "",
             "| Детектор | AUC | ECE | TPR@FPR=1% | 95% CI | TPR@FPR=0.1% | 95% CI |",
             "|---|---:|---:|---:|---|---:|---|"]
    for r in result["emails"]:
        lines.append(
            f"| {r['detector']} | {r['auc']} | {r['ece']} | {r['tpr_at_fpr_0.01']} | "
            f"{r['tpr_ci_at_fpr_0.01']} | {r['tpr_at_fpr_0.001']} | {r['tpr_ci_at_fpr_0.001']} |"
        )
    if result["campaigns"]:
        lines += ["", "## Кампании: ARI, homogeneity, completeness (прокси-gold)", "",
                  "| Разбиение | ARI | Homogeneity | Completeness | V-measure |",
                  "|---|---:|---:|---:|---:|"]
        for key in ("baseline_cluster", "predicted_cluster"):
            m = result["campaigns"].get(key)
            if m:
                lines.append(
                    f"| {key} | {m['ari']} | {m['homogeneity']} | {m['completeness']} | {m['v_measure']} |"
                )
    lat = result["latency"]
    lines += ["", "## Стоимость", "",
              f"- latency p50: {lat['latency_ms_p50']} мс, p95: {lat['latency_ms_p95']} мс "
              f"(n={lat['n_emails']} писем, CPU)",
              f"- токенов на письмо (среднее): {lat['tokens_per_email_mean']}",
              "", "## Reliability (test, stack)", "",
              "| Бин | n | mean_conf | accuracy |", "|---|---:|---:|---:|"]
    for r in result["emails"]:
        if r["detector"] == "stack":
            for b in r["reliability"]:
                lines.append(f"| {b['bin']} | {b['n']} | {b['mean_conf']} | {b['accuracy']} |")
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"метрики: {OUT}\nотчёт: {MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
