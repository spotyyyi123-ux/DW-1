"""RU v4: TF-IDF, замороженный RuBERT и фиксированные ансамбли с Qwen."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dw1.eval.llm_calibration import calibrate, expected_calibration_error
from dw1.models.llm_detectors import LLMScoreStore, text_hash, validate_scores

VERSION = "ru-v4-tfidf-qwen-equal-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, p):
    return {"roc_auc": float(roc_auc_score(y, p)),
            "ece": expected_calibration_error(y, p),
            "f1": float(f1_score(y, p >= 0.5, zero_division=0)),
            "brier": float(brier_score_loss(y, p))}


def bootstrap(frame, probabilities, baseline, repeats=1000):
    """Парный групповой bootstrap: одни индексы для всех сравниваемых методов."""
    groups = [np.flatnonzero(frame.group_id.to_numpy() == g)
              for g in frame.group_id.unique()]
    rng = np.random.default_rng(42)
    values = []
    y = frame.label.to_numpy()
    for _ in range(repeats):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[ix])) != 2:
            continue
        m = metrics(y[ix], probabilities[ix])
        values.append([m["roc_auc"], m["ece"], m["f1"],
                       m["roc_auc"] - roc_auc_score(y[ix], baseline[ix])])
    bounds = np.quantile(values, [0.025, 0.975], axis=0)
    return {name: bounds[:, i].tolist() for i, name in enumerate(
        ["roc_auc", "ece", "f1", "paired_auc_delta"])}


def align(benchmark, scores):
    """Не допускаем незаметной замены теста, меток или родственных групп."""
    validate_scores(scores)
    if not benchmark.text.map(text_hash).equals(benchmark.text_sha256):
        raise ValueError("Хэши не соответствуют полному тексту")
    keys = ["message_id", "text_sha256", "group_id", "dataset", "language", "label", "split"]
    if benchmark.text_sha256.duplicated().any():
        raise ValueError("Повтор текста в benchmark")
    indexed = benchmark.set_index("text_sha256", drop=False)
    if not set(scores.text_sha256) <= set(indexed.index):
        raise ValueError("Qwen-скоры относятся к другим текстам")
    aligned = indexed.loc[scores.text_sha256].reset_index(drop=True)
    pd.testing.assert_frame_equal(aligned[keys], scores[keys].reset_index(drop=True),
                                  check_dtype=False)
    if set(aligned.language) != {"ru"} or set(aligned.dataset) != {"coat"}:
        raise ValueError("Этот протокол рассчитан только на публичный RU CoAT")
    return aligned


def run(root, *, with_rubert=False, repeats=1000):
    benchmark = pd.read_json(root / "benchmark.jsonl", lines=True)
    scores = pd.read_parquet(root / "qwen_scores.parquet").reset_index(drop=True)
    frame = align(benchmark, scores)
    source_manifest = root / "qwen_scores.manifest.json"
    if source_manifest.exists():
        source = json.loads(source_manifest.read_text())
        if (source.get("status") != "completed"
                or source.get("benchmark_sha256") != digest(root / "benchmark.jsonl")
                or source.get("n_scored") != len(scores)
                or source.get("detector") != scores.model_version.iloc[0]):
            raise ValueError("Нарушено происхождение прежних Qwen-скоров")
    train = frame.split.eq("train").to_numpy()
    val = frame.split.eq("validation").to_numpy()
    test = frame.split.eq("test").to_numpy()
    y = frame.label.to_numpy()
    # Все параметры и равные веса зафиксированы до расчёта тестовых метрик.
    tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=20000,
                                        min_df=2, sublinear_tf=True),
                         LogisticRegression(C=1.0, max_iter=1000, random_state=42))
    tfidf.fit(frame.text[train], y[train])
    platt = LogisticRegression(random_state=42).fit(scores.loc[train, ["criterion"]], y[train])
    direction = 1 if platt.coef_[0, 0] >= 0 else -1
    raw = {"tfidf_ru": tfidf.predict_proba(frame.text)[:, 1],
           "qwen_platt": platt.predict_proba(scores[["criterion"]])[:, 1]}
    raw["ensemble_tfidf_qwen"] = (raw["tfidf_ru"] + raw["qwen_platt"]) / 2
    models = {"tfidf": tfidf, "qwen_platt": platt}
    embedding_info = {"status": "not_run", "reason": "Требуется GPU-экспорт RuBERT из Colab"}
    if with_rubert:
        path = root / "rubert_embeddings.npz"
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        if (manifest["output_sha256"] != digest(path)
                or manifest["input_sha256"] != digest(root / "benchmark.jsonl")
                or manifest["status"] != "completed"
                or manifest["model"] != "cointegrated/rubert-tiny2"
                or manifest["revision"] != "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"):
            raise ValueError("RuBERT-манифест не соответствует входу и эмбеддингам")
        with np.load(path, allow_pickle=False) as saved:
            hashes = saved["text_sha256"].tolist()
            matrix = saved["embeddings"]
        if (len(set(hashes)) != len(hashes) or matrix.ndim != 2
                or matrix.shape[0] != len(hashes) or not np.isfinite(matrix).all()):
            raise ValueError("Повреждены эмбеддинги RuBERT")
        positions = {key: i for i, key in enumerate(hashes)}
        x = matrix[[positions[key] for key in frame.text_sha256]]
        rubert = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, max_iter=1000, random_state=42))
        rubert.fit(x[train], y[train])
        raw["rubert_ru"] = rubert.predict_proba(x)[:, 1]
        raw["ensemble_rubert_tfidf_qwen"] = (
            raw["rubert_ru"] + raw["tfidf_ru"] + raw["qwen_platt"]) / 3
        models["rubert"] = rubert
        embedding_info = manifest
    baseline_config, _, baseline_test = calibrate(
        scores, languages=("ru",), direction_from_train=True)
    baseline = baseline_test.p_ai_after.to_numpy()
    test_frame = frame.loc[test].copy()
    output = [test_frame.drop(columns="text").assign(
        method="sprint5_qwen_isotonic", p_ai=baseline)]
    results = {"sprint5_qwen_isotonic": {
        **metrics(y[test], baseline), "ci95": bootstrap(test_frame, baseline, baseline, repeats)}}
    # Isotonic учится исключительно на validation. Test не выбирает ни веса, ни порог.
    calibrators = {}
    for name, probability in raw.items():
        iso = IsotonicRegression(out_of_bounds="clip").fit(probability[val], y[val])
        p = iso.predict(probability[test])
        calibrators[name] = iso
        results[name] = {**metrics(y[test], p),
                         "ci95": bootstrap(test_frame, p, baseline, repeats)}
        output.append(test_frame.drop(columns="text").assign(method=name, p_ai=p))
    primary = ("ensemble_rubert_tfidf_qwen" if with_rubert else "ensemble_tfidf_qwen")
    # Экспортируем сырой ансамбль и отдельный калибратор, без двойной калибровки.
    exported = scores.copy()
    exported["criterion"] = raw[primary]
    exported["model_version"] = VERSION + ("-rubert" if with_rubert else "")
    exported.to_parquet(root / "ru_scores.parquet", index=False)
    iso = calibrators[primary]
    config = dict(schema_version=1, model_version=exported.model_version.iloc[0],
                  calibration_version="isotonic-validation-v1", signal_name="ru_ensemble",
                  evaluation_scope="public_ru_coat_only_not_emails",
                  score_sha256=digest(root / "ru_scores.parquet"),
                  languages={"ru": dict(score_direction=1,
                      isotonic_x=iso.X_thresholds_.tolist(),
                      isotonic_y=iso.y_thresholds_.tolist(), n_calibration=int(val.sum()))})
    (root / "calibration.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    store = LLMScoreStore(root / "ru_scores.parquet", root / "calibration.json")
    for text, probability in zip(frame.text[test], iso.predict(raw[primary][test]), strict=True):
        found = store.lookup(text)
        if found is None or not np.isclose(found["evidence"][0]["value"]["p_ai"], probability):
            raise ValueError("Загруженный калибратор расходится с прогнозами")
    joblib.dump(dict(models=models, calibrators=calibrators, primary=primary), root / "model.joblib")
    pd.concat(output).to_parquet(root / "predictions.parquet", index=False)
    summary = dict(primary=primary, model_version=exported.model_version.iloc[0],
                   n_input=len(benchmark), n_common=len(frame), n_excluded=len(benchmark)-len(frame),
                   split_counts=frame.groupby(["split", "label"]).size().rename("n")
                   .reset_index().to_dict("records"), n_test=int(test.sum()),
                   qwen_train_direction=direction, ru_encoder=embedding_info,
                   python=platform.python_version(),
                   integration={"checked_texts": int(test.sum()),
                                "mode": "exact_hash_cache", "signal": "ru_ensemble"},
                   hashes={name: digest(root / name) for name in
                           ["benchmark.jsonl", "qwen_scores.parquet", "predictions.parquet"]},
                   metrics=results,
                   target_met=results[primary]["roc_auc"] >= 0.65 and results[primary]["ece"] <= 0.05,
                   ru_email_transfer="not_evaluated_no_licensed_ru_emails",
                   protocol="train: fit; validation: isotonic; test: metrics only; threshold=0.5; equal weights")
    (root / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    rows = ["# Sprint 6 · RU v4 и ансамбль", "",
            f"Вход: {len(benchmark)} русских CoAT-текстов (Apache-2.0). Общих скоров: {len(frame)}.",
            f"Test: {test.sum()}; состав и разбиение точно совпадают с доступными скорами Sprint 5.",
            "Исключены тексты без прежних Qwen-скоров; показатели относятся к этой общей подвыборке.",
            "Train обучает классификаторы и направление Qwen; validation — isotonic.",
            "Параметры, равные веса ансамбля и порог 0.5 фиксированы до оценки test.",
            "Основной метод заранее определён: " + primary + ".", "",
            "| Метод | AUC | ECE | F1 | AUC 95% CI |", "|---|---:|---:|---:|---|"]
    for name, m in results.items():
        lo, hi = m["ci95"]["roc_auc"]
        rows.append(f"| {name} | {m['roc_auc']:.4f} | {m['ece']:.4f} | {m['f1']:.4f} | [{lo:.4f}, {hi:.4f}] |")
    delta_lo, delta_hi = results[primary]["ci95"]["paired_auc_delta"]
    delta_note = ("Интервал разности AUC включает 0: статистически убедительный рост не установлен."
                  if delta_lo <= 0 <= delta_hi else
                  "Интервал парной разности AUC не включает 0; направление разности — в metrics.json.")
    rows += ["", "Критерий AUC≥0.65 и ECE≤0.05: " + ("выполнен." if summary["target_met"] else "не выполнен; фиксируем честный предел."),
             "", f"Интервалы: {repeats} повторов группового bootstrap (seed=42); парная разность AUC — в metrics.json.",
             delta_note,
             "Test уже использовался в отчёте Sprint 5; это сопоставимое сравнение, не новый независимый корпус.",
             "Исходные группы вариантов CoAT неизвестны: остаточная тематическая утечка возможна.",
             "Русских писем с подтверждённой лицензией нет: перенос на RU-почту НЕ проверен.",
             "Модель оценивает происхождение текста, не фишинговое намерение и не личность автора.",
             "Кэш проверен на всех test-текстах: отдельное имя ru_ensemble, повторная калибровка в fusion не применяется.",
             "Для незнакомого текста кэш не выдаёт прогноз: нужен новый расчёт обученной моделью.",
             "RuBERT: " + ("замороженный cointegrated/rubert-tiny2 (MIT), CLS + L2, 512 токенов; обучается только классификатор." if with_rubert else "GPU-прогон ещё не выполнен; результатов для RuBERT нет."),
             "Все исходные тексты, веса и parquet передаются вне Git."]
    report = "\n".join(rows) + "\n"
    (root / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/runs/sprint6/ru"))
    parser.add_argument("--with-rubert", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.root, with_rubert=args.with_rubert)


if __name__ == "__main__":
    main()
