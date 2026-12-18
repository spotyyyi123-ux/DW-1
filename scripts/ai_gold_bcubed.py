"""AI-assisted gold для BCubed: группировка по шаблону (typed skeleton) без людей.

НЕ человеческая разметка: группы строятся алгоритмом по нормализованному шаблону
(dw1.campaigns.template.typed). Служит дополнительной проверкой BCubed к прокси-gold.
Считает BCubed precision/recall/F1, ARI/homogeneity/completeness для baseline и v2.

Выход: data/runs/tz_metrics/ai_gold_bcubed.json + docs/notes/ai-gold-bcubed.md.
Запуск: python scripts/ai_gold_bcubed.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, homogeneity_completeness_v_measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.campaigns.template import typed  # noqa: E402

PKG = ROOT / "data/runs/sprint3/campaigns/review"
PRED = ROOT / "data/runs/sprint3/campaigns/eval/predictions.parquet"
OUT = ROOT / "data/runs/tz_metrics/ai_gold_bcubed.json"
MD = ROOT / "docs/notes/ai-gold-bcubed.md"


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def ai_gold_groups(docs: dict[str, str]) -> dict[str, str]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for doc_id, text in docs.items():
        try:
            skeleton, _ = typed(text)
        except Exception:
            skeleton = text
        buckets[norm(skeleton)].append(doc_id)
    gold: dict[str, str] = {}
    for n, (_key, ids) in enumerate(sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        for doc_id in ids:
            gold[doc_id] = f"aig-{n}"
    return gold


def bcubed(gold: dict[str, str], pred: dict[str, str]) -> dict:
    gold_members: dict[str, set[str]] = defaultdict(set)
    pred_members: dict[str, set[str]] = defaultdict(set)
    for item in gold:
        gold_members[gold[item]].add(item)
        pred_members[pred[item]].add(item)
    p_vals, r_vals = [], []
    for item in gold:
        inter = len(gold_members[gold[item]] & pred_members[pred[item]])
        p_vals.append(inter / len(pred_members[pred[item]]))
        r_vals.append(inter / len(gold_members[gold[item]]))
    precision = float(np.mean(p_vals))
    recall = float(np.mean(r_vals))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def main() -> int:
    docs = {
        json.loads(line)["id"]: json.loads(line)["text"]
        for line in (PKG / "documents.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    pred = pd.read_parquet(PRED)
    gold = ai_gold_groups(docs)
    ids = [str(i) for i in pred["id"] if str(i) in gold]
    gold_vec = [gold[i] for i in ids]

    result: dict = {
        "note": "AI-assisted gold (typed skeleton), НЕ человеческая разметка",
        "n_documents": len(docs),
        "n_groups": len(set(gold.values())),
        "cluster_sizes_top10": sorted(
            (len(v) for v in _sizes(gold).values()), reverse=True
        )[:10],
        "methods": {},
    }
    for column in ("baseline_cluster", "predicted_cluster"):
        pred_vec = [str(x) for x in pred.set_index("id").loc[[int(i) if i.isdigit() else i for i in ids], column]] if False else None
        mapping = dict(zip(pred["id"].astype(str), pred[column].astype(str)))
        pred_vec = [mapping[i] for i in ids]
        bc = bcubed({i: gold[i] for i in ids}, {i: p for i, p in zip(ids, pred_vec)})
        ari = adjusted_rand_score(gold_vec, pred_vec)
        h, c, v = homogeneity_completeness_v_measure(gold_vec, pred_vec)
        result["methods"][column] = {
            **bc,
            "ari": round(float(ari), 4),
            "homogeneity": round(float(h), 4),
            "completeness": round(float(c), 4),
            "v_measure": round(float(v), 4),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# AI-assisted gold BCubed (шаблонная группировка, НЕ люди)", "",
             f"Документов: {result['n_documents']}; групп по typed-скелету: {result['n_groups']}.", "",
             "| Разбиение | BCubed P | BCubed R | BCubed F1 | ARI | Homogeneity | Completeness |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, m in result["methods"].items():
        lines.append(
            f"| {name} | {m['precision']} | {m['recall']} | **{m['f1']}** | {m['ari']} | "
            f"{m['homogeneity']} | {m['completeness']} |"
        )
    lines += ["", "Оговорка: gold построен алгоритмически (typed skeleton, переменные заменены "
              "слотами); это не человеческая разметка и не заменяет её — дополнительная "
              "проверка BCubed к прокси-gold (`docs/notes/sprint3-campaigns.md`)."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _sizes(gold: dict[str, str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for item, group in gold.items():
        out[group].append(item)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
