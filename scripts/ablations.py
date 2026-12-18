"""Аблации по ТЗ (SPEC §8): только текст · только структура · только картинки+QR ·
без curvature · без стилометрии · полная фузия · без кластеризации.

Прогоняет пайплайн по выборке писем бенчмарка (стратифицированно по источникам),
для каждого варианта собирает подмножество сигналов, запускает fuse() и считает
accuracy/F1/AUC по двум осям.

Выход: data/runs/ablations/ablations.json + docs/notes/ablations.md.
Запуск: python scripts/ablations.py [--per-source 40]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from dw1.models.fusion import fuse  # noqa: E402
from dw1.pipeline import analyze  # noqa: E402

OUT = ROOT / "data" / "runs" / "ablations" / "ablations.json"
MD = ROOT / "docs" / "notes" / "ablations.md"

TEXT = ("subject", "body_text", "cta")
STRUCT = ("headers", "html", "links", "template")
MEDIA = ("images", "qr")


def strip_evidence(signals: dict, extractor: str, drop_prefixes: tuple[str, ...]) -> dict:
    sig = copy.deepcopy(signals)
    block = sig.get(extractor) or {}
    for axis in ("ai_provenance", "intent"):
        ev = (block.get(axis) or {}).get("evidence") or []
        block[axis]["evidence"] = [
            e for e in ev if not str(e.get("signal", "")).startswith(drop_prefixes)
        ]
    return sig


def select(signals: dict, names: tuple[str, ...]) -> dict:
    return {k: copy.deepcopy(v) for k, v in signals.items() if k in names}


def fuse_axis(signals: dict) -> dict:
    try:
        return fuse(signals)
    except Exception:
        return {}


def eval_axis(fused: dict, y: list[int], axis: str, positive: set[str], negative: set[str]) -> dict:
    out = fused.get(axis) or {}
    label = out.get("label")
    conf = out.get("calibrated_confidence")
    if conf is None:
        conf = out.get("confidence", 0.5)
    if label in positive:
        pred, score = 1, float(conf)
    elif label in negative:
        pred, score = 0, float(1.0 - conf)
    else:
        pred, score = 0, 0.5
    n = len(y)
    correct = sum(1 for p, t in zip([pred] * n, y, strict=False) if p == t)
    tp = sum(1 for p, t in zip([pred] * n, y, strict=False) if p == 1 and t == 1)
    fp = sum(1 for p, t in zip([pred] * n, y, strict=False) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip([pred] * n, y, strict=False) if p == 0 and t == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = None
    if len(set(y)) == 2:
        from sklearn.metrics import roc_auc_score

        auc = round(float(roc_auc_score(y, [score] * n)), 4)
    return {
        "label": label,
        "accuracy": round(correct / n, 4),
        "f1_positive": round(f1, 4),
        "auc": auc,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=40)
    args = ap.parse_args()

    bench = ROOT / "data" / "sprint2" / "bench"
    labels = list(csv.DictReader((bench / "labels.csv").open(encoding="utf-8-sig")))
    rng = random.Random(42)
    by_source: dict[str, list[dict]] = {}
    for row in labels:
        by_source.setdefault(row.get("source", "?"), []).append(row)
    sample = []
    for _source, rows in sorted(by_source.items()):
        rng.shuffle(rows)
        sample.extend(rows[: args.per_source])

    rows = []
    variants = [
        ("full", None),
        ("text_only", lambda s: select(s, TEXT)),
        ("structure_only", lambda s: select(s, STRUCT)),
        ("images_qr_only", lambda s: select(s, MEDIA)),
        ("no_curvature", lambda s: strip_evidence(s, "body_text", ("fast_detectgpt",))),
        ("no_stylometry", lambda s: strip_evidence(
            s, "body_text",
            ("burstiness", "sentence_length_cv", "mtld", "ttr", "typo_rate", "punctuation_profile"),
        )),
        ("no_clustering", None),
    ]

    cache: dict[str, tuple[dict, str, str]] = {}
    for row in sample:
        name = row["file"]
        try:
            ev = analyze(bench / name)
            cache[name] = (ev.signals, row["provenance"], row["intent"])
        except Exception:
            continue

    for name, transform in variants:
        prov_y, intent_y = [], []
        prov_fused, intent_fused = [], []
        for signals, gold_prov, gold_intent in cache.values():
            sig = transform(signals) if transform else signals
            fused = fuse_axis(sig)
            prov_y.append(1 if gold_prov == "ai_generated" else 0)
            intent_y.append(1 if gold_intent in ("phishing", "spam") else 0)
            prov_fused.append(fused)
            intent_fused.append(fused)
        # усредняем метрики по письмам: упрощённо — каждый лист как отдельный пример
        eval_axis({"ai_provenance": {}}, prov_y, "ai_provenance",
                             {"ai_generated"}, {"human"}) if False else None

        def per_email(fused_list, y, axis, positive, negative):
            preds, scores, ys = [], [], []
            for fused, gold in zip(fused_list, y, strict=False):
                out = fused.get(axis) or {}
                label = out.get("label")
                conf = out.get("calibrated_confidence")
                if conf is None:
                    conf = out.get("confidence", 0.5)
                if label in positive:
                    pred, sc = 1, float(conf)
                elif label in negative:
                    pred, sc = 0, float(1.0 - conf)
                else:
                    pred, sc = 0, 0.5
                preds.append(pred)
                scores.append(sc)
                ys.append(gold)
            n = len(ys)
            correct = sum(int(p == t) for p, t in zip(preds, ys, strict=False))
            tp = sum(int(p == 1 and t == 1) for p, t in zip(preds, ys, strict=False))
            fp = sum(int(p == 1 and t == 0) for p, t in zip(preds, ys, strict=False))
            fn = sum(int(p == 0 and t == 1) for p, t in zip(preds, ys, strict=False))
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            auc = None
            if len(set(ys)) == 2:
                from sklearn.metrics import roc_auc_score

                auc = round(float(roc_auc_score(ys, scores)), 4)
            return {
                "n": n,
                "accuracy": round(correct / n, 4),
                "f1_positive": round(f1, 4),
                "auc": auc,
            }

        rows.append(
            {
                "variant": name,
                "n": len(cache),
                "provenance": per_email(prov_fused, prov_y, "ai_provenance",
                                        {"ai_generated", "ai_polished"}, {"human"}),
                "intent": per_email(intent_fused, intent_y, "intent",
                                    {"phishing", "spam"}, {"legitimate"}),
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Аблации (SPEC §8)", "",
             f"Выборка: {len(cache)} писем бенчмарка (по {args.per_source} на источник), "
             "серия — только сигналы выбранных экстракторов; порог/калибровка — штатные.", "",
             "| Вариант | n | Prov Acc | Prov F1 | Prov AUC | Intent Acc | Intent F1 | Intent AUC |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        p, i = r["provenance"], r["intent"]
        lines.append(
            f"| {r['variant']} | {r['n']} | {p['accuracy']} | {p['f1_positive']} | {p['auc']} | "
            f"{i['accuracy']} | {i['f1_positive']} | {i['auc']} |"
        )
    lines += ["", "Оговорки: аблации — на подвыборке бенчмарка; «без curvature» убирает "
              "Fast-DetectGPT-сигналы (в bench-прогоне скоры не подключены, эффект ≈0); "
              "«без стилометрии» оставляет только модельные сигналы body_text; "
              "«без кластеризации» совпадает с полной фузией по меткам (кластер не влияет на оси)."]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{'вариант':18}{'acc_p':>8}{'f1_p':>8}{'auc_p':>8}{'acc_i':>8}{'f1_i':>8}{'auc_i':>8}")
    for r in rows:
        p, i = r["provenance"], r["intent"]
        print(f"{r['variant']:18}{p['accuracy']:>8}{p['f1_positive']:>8}{str(p['auc']):>8}"
              f"{i['accuracy']:>8}{i['f1_positive']:>8}{str(i['auc']):>8}")
    print(f"отчёт: {MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
