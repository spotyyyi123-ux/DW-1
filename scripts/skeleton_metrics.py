"""Точность скелета шаблона (SPEC §8): покрытие участников литеральными токенами скелета.

На пакете review (50 кластеров / 600 писем) для каждого кластера строится skeleton()
и считается, какая доля участников покрыта его литеральными токенами (без слотов).
Читаемость человеком автоматически не измеряется — приводится выборка скелетов.

Выход: data/runs/tz_metrics/skeleton.json + docs/notes/skeleton-metrics.md.
Запуск: python scripts/skeleton_metrics.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.campaigns.template import skeleton  # noqa: E402

PKG = ROOT / "data/runs/sprint3/campaigns/review"
OUT = ROOT / "data/runs/tz_metrics/skeleton.json"
MD = ROOT / "docs/notes/skeleton-metrics.md"

SLOT_RE = re.compile(r"\{[^}]+\}")


def literal_tokens(text: str) -> list[str]:
    return [t for t in SLOT_RE.sub(" ", text.lower()).split() if len(t) > 2]


def main() -> int:
    docs = {
        json.loads(line)["id"]: json.loads(line)["text"]
        for line in (PKG / "documents.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    campaigns = json.loads((PKG / "campaigns.json").read_text(encoding="utf-8"))
    clusters = campaigns.get("clusters", campaigns if isinstance(campaigns, list) else [])

    rows = []
    for c in clusters:
        members = [str(m["id"]) if isinstance(m, dict) else str(m) for m in c.get("members", [])]
        texts = [docs[i] for i in members if i in docs]
        if len(texts) < 2:
            continue
        sk = skeleton(texts)
        lit = literal_tokens(sk.get("text", ""))
        if not lit:
            rows.append({"cluster_id": c.get("cluster_id"), "size": len(texts), "literal_tokens": 0,
                         "mean_coverage": 0.0, "covered_ge_0_8": 0.0, "skeleton": sk.get("text", "")[:200]})
            continue
        lit_set = set(lit)
        covs = []
        for t in texts:
            tokens = set(t.lower().split())
            covs.append(len(lit_set & tokens) / len(lit_set))
        rows.append(
            {
                "cluster_id": c.get("cluster_id"),
                "size": len(texts),
                "literal_tokens": len(lit),
                "mean_coverage": round(sum(covs) / len(covs), 4),
                "covered_ge_0_8": round(sum(1 for x in covs if x >= 0.8) / len(covs), 4),
                "skeleton": sk.get("text", "")[:200],
            }
        )

    total = len(rows)
    mean_cov = round(sum(r["mean_coverage"] for r in rows) / total, 4) if total else 0.0
    good = sum(1 for r in rows if r["covered_ge_0_8"] >= 0.8)
    summary = {
        "clusters": total,
        "mean_coverage": mean_cov,
        "clusters_with_coverage_ge_0_8": good,
        "share_good": round(good / total, 4) if total else 0.0,
        "note": "покрытие — доля литеральных токенов скелета, встречающихся у участника; "
                "читаемость человеком автоматически не измеряется",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "clusters": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    lines = ["# Точность скелета шаблона (прокси-метрика)", "",
             f"Кластеров: {total}; среднее покрытие литеральными токенами: **{mean_cov:.2%}**; "
             f"кластеров с покрытием ≥80% участников: **{good}/{total}** ({summary['share_good']:.0%}).", "",
             "| Кластер | size | literal tokens | mean coverage | ≥0.8 |", "|---|---:|---:|---:|---:|"]
    for r in rows[:15]:
        lines.append(f"| {r['cluster_id']} | {r['size']} | {r['literal_tokens']} | "
                     f"{r['mean_coverage']:.2f} | {r['covered_ge_0_8']:.2f} |")
    lines += ["", "Примеры скелетов:", ""]
    for r in rows[:5]:
        lines.append(f"- `{r['skeleton']}`")
    lines += ["", "Оговорка: это автоматическая прокси-метрика точности скелета; "
              "читаемость и семантическая корректность требуют человеческой оценки."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("отчёт:", MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
