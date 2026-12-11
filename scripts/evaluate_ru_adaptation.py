"""Выбор CPU-экспорта по общей validation; независимая проверка CoAT и переноса."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_ru_v5 import intervals, log_odds, score, summarize
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from dw1.models.ru_detector import RussianDetector, sha256, utf8_console


def evaluate(root: Path, large_root: Path, small: Path, large: Path):
    small_data = pd.read_parquet(root / "coat_fresh.parquet")
    large_data = pd.read_parquet(large_root / "coat_fresh.parquet")
    common = set(small_data.loc[small_data.split == "validation", "id"]) & set(
        large_data.loc[large_data.split == "validation", "id"])
    validation = large_data[(large_data.split == "validation") & large_data.id.isin(common)]
    validation = validation.sort_values("id").reset_index(drop=True)
    for data in [small_data, large_data]:
        if set(data.loc[data.split == "train", "group_id"]) & set(validation.group_id):
            raise ValueError("Общая validation пересекает train")
    candidates = {"coat_20k": RussianDetector(small), "coat_60k": RussianDetector(large)}
    validation_auc, validation_predictions = {}, {}
    for name, model in candidates.items():
        p = score(model, validation, root / f"{name}_validation.parquet")
        validation_predictions[name] = p.p_ai_raw.to_numpy()
        from sklearn.metrics import roc_auc_score
        validation_auc[name] = float(roc_auc_score(validation.label, p.p_ai_raw))
    selected = max(candidates, key=lambda name: validation_auc[name])
    selection = dict(selected=selected, validation_auc=validation_auc,
                     n_common_validation=len(validation),
                     common_validation_ids_sha256=hashlib.sha256(
                         validation.id.to_json(orient="values").encode()).hexdigest(),
                     rule="max validation AUC; test labels not consulted")
    # Решение о модели записывается до загрузки меток test в расчёт метрик.
    (root / "selected_model.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    model = candidates[selected]
    platt = LogisticRegression(C=1.0, random_state=20261211).fit(
        log_odds(validation_predictions[selected]), validation.label)
    if platt.coef_[0, 0] <= 0:
        raise ValueError("Не подтверждено направление классификатора")
    calibration = dict(coefficient=float(platt.coef_[0, 0]),
                        intercept=float(platt.intercept_[0]),
                        model_sha256=model.manifest["sha256"]["model.onnx"],
                        source="coat_fresh_validation", method="Platt(validation)",
                        n_validation=len(validation))
    model_dir = small if selected == "coat_20k" else large
    (model_dir / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    results, predictions = {}, []
    fresh = large_data[large_data.split == "test"].sort_values("id").reset_index(drop=True)
    legacy = pd.read_json(root / "coat.jsonl", lines=True)
    hashes = set(pd.read_parquet(root / "qwen_scores.parquet").text_sha256)
    legacy = legacy[(legacy.split == "test") & legacy.text_sha256.isin(hashes)]
    trace = pd.read_parquet(root / "llmtrace_holdout.parquet")
    trace = trace[trace.split == "test"].reset_index(drop=True)
    for name, frame in [("coat_fresh", fresh), ("coat_legacy", legacy), ("llmtrace_transfer", trace)]:
        p = score(model, frame, root / f"adapted_{name}.parquet")
        p["p_ai"] = platt.predict_proba(log_odds(p.p_ai_raw))[:, 1]
        p["corpus"] = name
        probability = p.p_ai.to_numpy()
        results[name] = dict(raw=summarize(p.label, p.p_ai_raw.to_numpy()),
                            calibrated=summarize(p.label, probability),
                            ci95=intervals(p, probability))
        predictions.append(p)
    base = RussianDetector(Path("data/models/ru-v5"))
    base_val = score(base, validation, root / "pretrained_common_validation.parquet")
    base_platt = LogisticRegression(C=1.0, random_state=20261211).fit(
        log_odds(base_val.p_ai_raw), base_val.label)
    before = score(base, fresh, root / "pretrained_coat_fresh.parquet")
    base_probability = base_platt.predict_proba(log_odds(before.p_ai_raw))[:, 1]
    results["pretrained_coat_fresh"] = dict(
        raw=summarize(before.label, before.p_ai_raw.to_numpy()),
        calibrated=summarize(before.label, base_probability))
    linear = pd.read_parquet(root / "linear_predictions.parquet")
    linear_val = linear[linear.split == "validation"].set_index("id").loc[validation.id]
    linear_test = linear[linear.split == "test"].set_index("id").loc[fresh.id]
    if not np.array_equal(linear_test.label.to_numpy(), fresh.label.to_numpy()):
        raise ValueError("Baseline использует другие test-метки")
    linear_platt = LogisticRegression(C=1.0, random_state=20261211).fit(
        log_odds(linear_val.p_ai), linear_val.label)
    linear_probability = linear_platt.predict_proba(log_odds(linear_test.p_ai))[:, 1]
    results["linear_coat_fresh"] = dict(
        raw=summarize(linear_test.label, linear_test.p_ai.to_numpy()),
        calibrated=summarize(linear_test.label, linear_probability))
    # Парные интервалы сравнения: одинаковые строки каждой bootstrap-подвыборки.
    y = fresh.label.to_numpy()
    selected_p = predictions[0].p_ai.to_numpy()
    rng = np.random.default_rng(20261211)
    differences = []
    from sklearn.metrics import roc_auc_score
    for _ in range(1000):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) == 2:
            auc = roc_auc_score(y[ix], selected_p[ix])
            differences.append([auc - roc_auc_score(y[ix], base_probability[ix]),
                                auc - roc_auc_score(y[ix], linear_probability[ix])])
    bounds = np.quantile(differences, [0.025, 0.975], axis=0)
    pd.concat(predictions, ignore_index=True).to_parquet(
        root / "adaptation_predictions.parquet", index=False)
    result = dict(selection=selection, model_version=RussianDetector(model_dir).version,
                   model=model.manifest,
                   calibration=calibration, metrics=results, emails_evaluated=False,
                   paired_auc_delta_ci95=dict(vs_pretrained=bounds[:, 0].tolist(),
                                              vs_linear=bounds[:, 1].tolist()),
                   fresh_target_met=results["coat_fresh"]["calibrated"]["roc_auc"] >= 0.9,
                   legacy_target_met=results["coat_legacy"]["calibrated"]["roc_auc"] >= 0.9,
                   pretrained_reference="reports/ru-v5/metrics.json",
                   hashes={"small_data": sha256(root / "coat_fresh.parquet"),
                           "large_data": sha256(large_root / "coat_fresh.parquet"),
                           "predictions": sha256(root / "adaptation_predictions.parquet")})
    (root / "adaptation_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = ["# RU v5 · Собственное дообучение под CoAT", "",
            f"Выбран CPU-экспорт {selected} по общей validation из {len(validation)} текстов.",
            "Нормализация и исходная модель одинаковы; test не выбирал модель, эпоху или порог.",
            "Platt обучается на общей CoAT validation; этот же калибратор применяется при переносе на LLMTrace.",
            "", "| Проверка | n test | ROC-AUC | Accuracy | F1 | ECE | FPR |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        m = r.get("calibrated", r["raw"])
        rows.append(f"| {name} | {m['n']} | {m['roc_auc']:.4f} | {m['accuracy']:.4f} | "
                    f"{m['f1']:.4f} | {m['ece']:.4f} | {m['false_positive_rate']:.4f} |")
    rows += ["", "Цель AUC≥0.9 на свежем CoAT: " + ("достигнута." if result["fresh_target_met"] else "не достигнута."),
             "Цель AUC≥0.9 на прежнем CoAT: " + ("достигнута точечная оценка." if result["legacy_target_met"] else "не достигнута."),
             "", "Полные validation-результаты, bootstrap-CI и матрицы ошибок — в adaptation_metrics.json.",
             "CoAT train исключает прежние 600 ID. Fresh test взят из исходной validation CoAT.",
             "Приближённые межчастные повторы удалены; исходные семейства вариантов неизвестны.",
             "Старый тест уже использовался в прежних спринтах: его результат дополнительный.",
             "Адаптированный детектор не заменяет проверку на RU-письмах: их достоверной разметки нет.",
             "Высокий показатель на одном корпусе не является гарантией на любом русском тексте."]
    report = "\n".join(rows) + "\n"
    (root / "adaptation_report.md").write_text(report, encoding="utf-8")
    print(report)
    shutil.copy2(model_dir / "calibration.json", root / "adapted_calibration.json")


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/runs/ru-v5"))
    parser.add_argument("--large-root", type=Path, default=Path("data/runs/ru-v5-large"))
    parser.add_argument("--small", type=Path, default=Path("data/models/ru-v5-coat"))
    parser.add_argument("--large", type=Path, default=Path("data/models/ru-v5-coat-large"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        evaluate(args.root, args.large_root, args.small, args.large)


if __name__ == "__main__":
    main()
