"""Метрики по элементам письма (SPEC §8): точность сигналов каждого экстрактора.

На выборке бенчмарка (по N писем на источник) для каждого из 9 экстракторов
считается accuracy / F1 / coverage его сигнала по осям provenance и intent.

Выход: data/runs/tz_metrics/elements.json + docs/notes/element-metrics.md.
Запуск: python scripts/element_metrics.py [--per-source 20]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.pipeline import analyze  # noqa: E402

OUT = ROOT / "data/runs/tz_metrics/elements.json"
MD = ROOT / "docs/notes/element-metrics.md"

PROV_POSITIVE = {"ai_generated", "ai_polished"}
INTENT_POSITIVE = {"phishing", "spam"}


def score(rows: list[tuple[str, bool]], positive: set[str]) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    correct = sum(1 for label, gold in rows if ((label in positive) == gold) and label != "unknown")
    covered = sum(1 for label, _ in rows if label != "unknown")
    tp = sum(1 for label, gold in rows if label in positive and gold)
    fp = sum(1 for label, gold in rows if label in positive and not gold)
    fn = sum(1 for label, gold in rows if label not in positive and gold)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "accuracy": round(correct / n, 4),
        "f1": round(f1, 4),
        "coverage": round(covered / n, 4),
        "n": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=20)
    args = ap.parse_args()
    bench = ROOT / "data/sprint2/bench"
    labels = list(csv.DictReader((bench / "labels.csv").open(encoding="utf-8-sig")))
    rng = random.Random(42)
    by_source: dict[str, list[dict]] = {}
    for row in labels:
        by_source.setdefault(row.get("source", "?"), []).append(row)
    sample = []
    for rows in by_source.values():
        rng.shuffle(rows)
        sample.extend(rows[: args.per_source])

    prov: dict[str, list[tuple[str, bool]]] = {}
    intent: dict[str, list[tuple[str, bool]]] = {}
    for row in sample:
        try:
            ev = analyze(bench / row["file"])
        except Exception:
            continue
        for name, block in ev.signals.items():
            if not isinstance(block, dict):
                continue
            p_label = str((block.get("ai_provenance") or {}).get("label", "unknown"))
            i_label = str((block.get("intent") or {}).get("label", "unknown"))
            prov.setdefault(name, []).append((p_label, row["provenance"] == "ai_generated"))
            intent.setdefault(name, []).append((i_label, row["intent"] in ("phishing", "spam")))

    result = {
        "provenance": {name: score(rows, PROV_POSITIVE) for name, rows in sorted(prov.items())},
        "intent": {name: score(rows, INTENT_POSITIVE) for name, rows in sorted(intent.items())},
        "n_emails": len(sample),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Метрики по элементам (SPEC §8)", "",
             f"Выборка: {len(sample)} писем (по {args.per_source} на источник).", "",
             "## Provenance", "",
             "| Экстрактор | accuracy | F1 | coverage |", "|---|---:|---:|---:|"]
    for name, m in result["provenance"].items():
        lines.append(f"| {name} | {m.get('accuracy')} | {m.get('f1')} | {m.get('coverage')} |")
    lines += ["", "## Intent", "", "| Экстрактор | accuracy | F1 | coverage |", "|---|---:|---:|---:|"]
    for name, m in result["intent"].items():
        lines.append(f"| {name} | {m.get('accuracy')} | {m.get('f1')} | {m.get('coverage')} |")
    lines += ["", "Оговорка: метрики сигналов отдельных экстракторов (не фузии); "
              "unknown считается «не покрыто» и ошибкой accuracy."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"отчёт: {MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
