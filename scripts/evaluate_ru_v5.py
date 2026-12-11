"""Вычисляет RU-метрики из реальных ONNX-прогнозов, отдельно по двум корпусам."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from dw1.eval.llm_calibration import expected_calibration_error
from dw1.models.llm_detectors import text_hash
from dw1.models.ru_detector import VERSION, RussianDetector, sha256, utf8_console


def summarize(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    return dict(n=len(y), roc_auc=float(roc_auc_score(y, p)),
                accuracy=float(accuracy_score(y, p >= 0.5)),
                f1=float(f1_score(y, p >= 0.5)), ece=expected_calibration_error(y, p),
                false_positive_rate=float(fp / (tn + fp)),
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def log_odds(probabilities):
    p = np.clip(np.asarray(probabilities), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def intervals(frame, p):
    groups = [np.flatnonzero(frame.group_id.to_numpy() == g) for g in frame.group_id.unique()]
    rng = np.random.default_rng(20261211)
    y = frame.label.to_numpy()
    values = []
    for _ in range(1000):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[ix])) == 2:
            values.append([roc_auc_score(y[ix], p[ix]), expected_calibration_error(y[ix], p[ix])])
    bounds = np.quantile(values, [0.025, 0.975], axis=0)
    return dict(roc_auc=bounds[:, 0].tolist(), ece=bounds[:, 1].tolist())


def score(model, frame, path):
    if not frame.text.map(text_hash).equals(frame.text_sha256):
        raise ValueError("SHA-256 не соответствует исходному тексту")
    metadata = frame.drop(columns="text").reset_index(drop=True)
    if path.is_file():
        cached = pd.read_parquet(path)
        if (cached.attrs.get("model_sha256") == model.manifest["sha256"]["model.onnx"]
                and set(metadata.columns) <= set(cached.columns)
                and cached[metadata.columns].reset_index(drop=True).equals(metadata)):
            return cached
    output = metadata.copy()
    values = []
    start = time.monotonic()
    for i in range(0, len(frame), 8):
        values.extend(model.predict(frame.text.iloc[i:i + 8].tolist()).tolist())
        if i % 400 == 0:
            print(f"{path.stem}: {i}/{len(frame)}, {time.monotonic()-start:.0f} сек.", flush=True)
    output["p_ai_raw"] = values
    output.attrs["model_sha256"] = model.manifest["sha256"]["model.onnx"]
    output.to_parquet(path, index=False)
    return output


def run(root: Path, model_dir: Path):
    model = RussianDetector(model_dir)
    if model.manifest.get("variant", "pretrained") != "pretrained":
        raise ValueError("Для дообученной модели нужен отдельный протокол оценки адаптации")
    coat = pd.read_json(root / "coat.jsonl", lines=True)
    old = pd.read_parquet(root / "qwen_scores.parquet")
    # Тот же состав, что в Sprint 6, без удаления неудобных коротких текстов сверх прежнего фильтра.
    coat = coat[coat.text_sha256.isin(old.text_sha256)].reset_index(drop=True)
    trace = pd.read_parquet(root / "llmtrace_holdout.parquet")
    results, predictions, calibrations = {}, [], {}
    for name, frame in [("coat_legacy", coat), ("llmtrace", trace)]:
        if frame.groupby("group_id").split.nunique().max() > 1:
            raise ValueError("Тема пересекает validation/test")
        scored = score(model, frame, root / f"{name}_predictions.parquet")
        val = scored[scored.split == "validation"]
        test = scored[scored.split == "test"].copy()
        calibrator = LogisticRegression(C=1.0, random_state=20261211).fit(
            log_odds(val.p_ai_raw), val.label)
        if calibrator.coef_[0, 0] <= 0:
            raise ValueError("Направление модели не подтверждено validation")
        test["p_ai"] = calibrator.predict_proba(log_odds(test.p_ai_raw))[:, 1]
        test["corpus"] = name
        predictions.append(test)
        p = test.p_ai.to_numpy()
        results[name] = dict(raw=summarize(test.label, test.p_ai_raw.to_numpy()),
                            calibrated=summarize(test.label, p), ci95=intervals(test, p),
                            n_calibration=len(val), target_met=roc_auc_score(test.label, p) >= 0.9)
        calibrations[name] = dict(coefficient=float(calibrator.coef_[0, 0]),
                                 intercept=float(calibrator.intercept_[0]),
                                 model_sha256=model.manifest["sha256"]["model.onnx"],
                                 source=name, method="Platt(validation)", n_validation=len(val))
    # Для новых текстов используем один явно указанный калибратор общего RU-корпуса.
    calibration = root / "calibration.json"
    calibration.write_text(json.dumps(calibrations["llmtrace"], indent=2), encoding="utf-8")
    pd.concat(predictions).to_parquet(root / "predictions.parquet", index=False)
    result = dict(model_version=VERSION, model=model.manifest, metrics=results,
                  protocol="fixed external model; Platt on validation; threshold 0.5; test only report",
                  platform="ONNX CPU: Windows/Linux/macOS", ru_emails_evaluated=False,
                  hashes={name: sha256(root / name) for name in
                          ["coat.jsonl", "qwen_scores.parquet", "llmtrace_holdout.parquet",
                           "predictions.parquet"]})
    (root / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    rows = ["# RU v5 · Проверка дообученного русского детектора", "",
            "Использована готовая mini-frida, дообученная автором на LLMTrace; это не наше обучение с нуля.",
            "Числа ниже получены нашим ONNX-прогоном. Корпуса оцениваются отдельно.", "",
            "| Корпус | test | ROC-AUC | Accuracy | F1 | ECE | FPR |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        m = r["calibrated"]
        rows.append(f"| {name} | {m['n']} | {m['roc_auc']:.4f} | {m['accuracy']:.4f} | "
                    f"{m['f1']:.4f} | {m['ece']:.4f} | {m['false_positive_rate']:.4f} |")
    rows += ["", "До калибровки, интервалы AUC/ECE и матрицы ошибок сохранены в metrics.json.",
             "Platt обучается отдельно на validation каждого корпуса; test не меняет модель и порог.",
             "CoAT: те же 158 текстов Sprint 6, без подмены новым LLMTrace-тестом.",
             "LLMTrace: 2000 текстов исходного test, по одному на тему; темы train/validation исключены.",
             "LLMTrace знаком автору готовой модели: это репликация на heldout, не новый слепой бенчмарк.",
             "Высокий результат на LLMTrace не доказывает такой же результат на CoAT и почте.",
             "Русских писем с подтверждённым происхождением нет; почтовый критерий не закрыт.",
             "Предсказание происхождения текста не меняет отдельную ось фишингового намерения.",
             "Веса и тексты находятся вне Git. ONNX работает на CPU без torch/transformers и сетевых запросов."]
    report = "\n".join(rows) + "\n"
    (root / "report.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/runs/ru-v5"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/ru-v5"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.root, args.model_dir)


if __name__ == "__main__":
    main()
