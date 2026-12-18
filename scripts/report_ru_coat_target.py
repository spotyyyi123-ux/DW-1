"""Generate a reviewer-facing CoAT report from saved paired predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dw1.models.ru_detector import sha256

NAMES = {
    "lexical": "Расширенные лексические признаки",
    "surprisal": "Лексика и предсказуемость токенов",
    "lexical_large": "Лексические признаки, 110 тыс. текстов",
}


def paired_interval(
    labels: np.ndarray, candidate: np.ndarray, baseline: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    random = np.random.default_rng(20261216)
    negative, positive = (np.flatnonzero(labels == label) for label in (0, 1))
    values = np.empty((1500, 2))
    for row in values:
        rows = np.concatenate((
            random.choice(negative, len(negative), replace=True),
            random.choice(positive, len(positive), replace=True),
        ))
        auc = roc_auc_score(labels[rows], candidate[rows])
        row[:] = auc, auc - roc_auc_score(labels[rows], baseline[rows])
    return tuple(np.quantile(values, [0.025, 0.975], axis=0).T)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical", type=Path, required=True)
    parser.add_argument("--surprisal", type=Path)
    parser.add_argument("--lexical-large", type=Path)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    cohorts = []
    best = None
    test = pd.read_parquet(args.raw / "coat-validation.parquet", columns=["id", "text"])
    lengths = test.set_index("id").text.str.len()
    previous: set = set()
    for name in NAMES:
        directory = getattr(args, name)
        if directory is None:
            continue
        meta = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        path = directory / "predictions.parquet"
        if sha256(path) != meta["predictions_sha256"]:
            raise ValueError(f"Predictions differ from manifest for {name}")
        frame = pd.read_parquet(path)
        ids = set(frame.id)
        if ids & previous or len(ids) != len(frame) or frame.fingerprint.duplicated().any():
            raise ValueError(f"Non-independent test IDs in {name}")
        previous.update(ids)
        labels, baseline = (frame[key].to_numpy() for key in ("label", "previous_stack"))
        reference = roc_auc_score(labels, baseline)
        methods = [(NAMES[name], "p_ai")]
        if "lexical_reference" in frame:
            methods.append(("Лексическая модель на том же тесте", "lexical_reference"))
        for title, column in methods:
            candidate = frame[column].to_numpy()
            auc = roc_auc_score(labels, candidate)
            interval, delta = paired_interval(labels, candidate, baseline)
            rows.append(
                f"| {title} | {len(frame)} | {reference:.4f} | **{auc:.4f}** | "
                f"[{interval[0]:.4f}, {interval[1]:.4f}] | [{delta[0]:+.4f}, {delta[1]:+.4f}] |"
            )
            if best is None or auc > best[0]:
                best = auc, title, frame, column
    if best is None:
        raise ValueError("No CoAT runs")
    auc, title, frame, column = best
    groups = pd.cut(frame.id.map(lengths), bins=[0, 199, 599, np.inf],
                    labels=["До 200", "200–599", "600 и больше"])
    for label, group in frame.groupby(groups, observed=True):
        if group.label.nunique() != 2:
            continue
        cohorts.append(
            f"| {label} | {sum(group.label == 0)} | {sum(group.label == 1)} | "
            f"{roc_auc_score(group.label, group.previous_stack):.4f} | "
            f"{roc_auc_score(group.label, group[column]):.4f} |"
        )
    goal = "достигнута по точечной оценке ROC-AUC" if auc >= 0.9 else "не достигнута"
    text = [
        "# RU‑детектор на CoAT",
        "",
        f"Лучший результат — **{auc:.4f}** ({title.lower()}). Цель 0,90 {goal}.",
        "",
        "| Модель | Текстов | База | ROC-AUC | 95% ДИ | 95% ДИ прироста |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "База — расширенный CPU-ансамбль v2. В каждой строке новая модель и база "
        "проверены на одной выборке. Дополнительная строка с лексическим контролем "
        "использует тот же тест, что и ансамбль над ней. Между прогонами тестовые ID не пересекаются.",
        "",
        f"## Длина текста — {title.lower()}",
        "",
        "| Символов | Human | AI | База | ROC-AUC |",
        "|---|---:|---:|---:|---:|",
        *cohorts,
        "",
        "Ансамбли обучались и сравнивались на раздельных частях официального train. "
        "Подвыборки официальной validation использовались для итоговых проверок. "
        "Нормализованные дубликаты удалены. Поиск близких повторов между частями приближённый. "
        "Интервалы рассчитаны парным стратифицированным bootstrap по текстам. "
        "Оценка относится к CoAT. Качество на русской почте требует отдельного теста.",
        "",
        "Команды, версии весов и артефакты перечислены в [протоколе](../../docs/notes/ru-v5-coat-target.md).",
        "",
    ]
    args.out.write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()
