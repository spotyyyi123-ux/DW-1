"""Локальная предварительная оценка атак v2 (без LLM-перефраза).

Считает TF-IDF provenance и intent на вариантах из package/variants.jsonl
(clean + 7 скриптовых атак), порог — clean validation при FPR<=1%, метрики на test.
LLM-перефраз (requests.jsonl) требует внешнего прогона и здесь не считается.

Выход: data/runs/sprint6/attacks/partial_eval.json + таблица в stdout.

Запуск: python scripts/attacks_v2_partial.py --package data/runs/sprint6/attacks/package
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.attacks_v2 import read_json, read_rows, verify_models  # noqa: E402


def tpr_fpr(y: np.ndarray, p: np.ndarray, thr: float) -> tuple[float, float]:
    pred = p >= thr
    pos = y == 1
    neg = y == 0
    tpr = float(pred[pos].mean()) if pos.any() else float("nan")
    fpr = float(pred[neg].mean()) if neg.any() else float("nan")
    return tpr, fpr


def threshold_fpr(y: np.ndarray, p: np.ndarray, max_fpr: float = 0.01) -> float:
    best_thr, best_tpr = 1.0, -1.0
    neg = y == 0
    for thr in np.unique(np.round(p, 6)):
        pred = p >= thr
        fpr = float(pred[neg].mean()) if neg.any() else 0.0
        if fpr <= max_fpr:
            tpr = float(pred[y == 1].mean())
            if tpr > best_tpr:
                best_thr, best_tpr = float(thr), tpr
    return best_thr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", default=str(ROOT / "data/runs/sprint6/attacks/package"))
    ap.add_argument("--models", default=str(ROOT / "data/runs/sprint6/attack_models/models.json"))
    ap.add_argument("--out", default=str(ROOT / "data/runs/sprint6/attacks/partial_eval.json"))
    args = ap.parse_args()

    package = Path(args.package)
    variants = read_rows(package / "variants.jsonl")
    const_pkg = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    cfg, models = verify_models(Path(args.models), variants)

    prov = models["provenance"]
    intent = models["intent"]
    p_ai = np.asarray(prov.predict_proba([r["text"] for r in variants])[:, 1])
    p_mal = np.asarray(intent.predict_proba([r["text"] for r in variants])[:, 1])
    for r, a, m in zip(variants, p_ai, p_mal, strict=True):
        r["p_ai"] = float(a)
        r["p_mal"] = float(m)

    clean_val = [r for r in variants if r["attack"] == "clean" and r["split"] == "validation"]
    thr_prov = threshold_fpr(np.array([r["y_provenance"] for r in clean_val]),
                             np.array([r["p_ai"] for r in clean_val]))
    thr_intent = threshold_fpr(np.array([r["y_intent"] for r in clean_val]),
                               np.array([r["p_mal"] for r in clean_val]))

    rows = []
    for attack in ["clean", "paraphrase", "back_translation", "synonym_replacement",
                   "sentence_reordering", "typo_injection", "homoglyphs_zerowidth",
                   "burstiness_split_merge"]:
        sel = [r for r in variants if r["attack"] == attack and r["split"] == "test"]
        if not sel:
            continue
        yp = np.array([r["y_provenance"] for r in sel])
        yi = np.array([r["y_intent"] for r in sel])
        tpr_p, fpr_p = tpr_fpr(yp, np.array([r["p_ai"] for r in sel]), thr_prov)
        tpr_i, fpr_i = tpr_fpr(yi, np.array([r["p_mal"] for r in sel]), thr_intent)
        rows.append({"attack": attack, "n": len(sel),
                     "prov_tpr": round(tpr_p, 4), "prov_fpr": round(fpr_p, 4),
                     "intent_tpr": round(tpr_i, 4), "intent_fpr": round(fpr_i, 4)})

    out = {"package_id": const_pkg["package_id"], "scope": "local scripted attacks only",
           "thresholds": {"provenance": thr_prov, "intent": thr_intent},
           "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'атака':24}{'n':>5}{'prov TPR':>10}{'prov FPR':>9}{'intent TPR':>11}{'intent FPR':>11}")
    print("-" * 72)
    for r in rows:
        print(f"{r['attack']:24}{r['n']:>5}{r['prov_tpr']:>10}{r['prov_fpr']:>9}"
              f"{r['intent_tpr']:>11}{r['intent_fpr']:>11}")
    print(f"\nпороги: prov={thr_prov:.3f}, intent={thr_intent:.3f}; отчёт: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
