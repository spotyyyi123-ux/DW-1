"""Paired Sprint 7 evaluation of a frozen email cohort with and without curvature."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from attacks_v2 import normalized_hash, verify_models
from prepare_email_llm_benchmark import body_of, split_for
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from dw1.eval.llm_calibration import expected_calibration_error
from dw1.models.llm_detectors import LLMScoreStore, text_hash

ROOT = Path(__file__).resolve().parents[1]
AXES = ("provenance", "intent")
VARIANTS = ("full", "no_curvature")
THRESHOLD = 0.5
PROVENANCE_LABELS = {"human": 0, "ai_generated": 1}
INTENT_LABELS = {"legitimate": 0, "spam": 1, "phishing": 1}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match_benchmark(scores: pd.DataFrame, archive: Path) -> pd.DataFrame:
    """Reconstruct only the scored bodies and check their labels, splits and hashes."""
    if set(scores.dataset) != {"emails"} or set(scores.language) != {"en"}:
        raise ValueError("Expected the English Sprint 3 email cohort")
    if len(scores) != 185:
        raise ValueError(f"Expected 185 scored emails, got {len(scores)}")
    records = []
    with ZipFile(archive) as packet, TemporaryDirectory() as temp:
        labels = {}
        with io.TextIOWrapper(packet.open("labels.csv"), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row["file"]
                if Path(name).name != name or Path(name).suffix != ".eml":
                    raise ValueError("Invalid benchmark file name")
                key = Path(name).stem
                if key in labels:
                    raise ValueError("Duplicate benchmark message ID")
                labels[key] = row
        eml = Path(temp) / "message.eml"
        for score in scores.itertuples(index=False):
            label = labels.get(score.message_id)
            if label is None or label["source"] not in {"nazario", "llmgen"}:
                raise ValueError(f"No licensed benchmark record for {score.message_id}")
            if PROVENANCE_LABELS.get(label["provenance"]) != score.label:
                raise ValueError(f"Provenance mismatch for {score.message_id}")
            eml.write_bytes(packet.read(label["file"]))
            body = body_of(eml)
            digest = text_hash(body)
            if digest != score.text_sha256 or digest != score.group_id or split_for(digest) != score.split:
                raise ValueError(f"Text identity or split mismatch for {score.message_id}")
            records.append({
                "text": body, "text_sha256": digest, "source": label["source"],
                "y_intent": INTENT_LABELS[label["intent"]],
            })
    frame = scores.reset_index(drop=True).copy()
    frame[["text", "source", "y_intent"]] = pd.DataFrame(records)[["text", "source", "y_intent"]]
    groups = frame.text.map(normalized_hash)
    if (frame.groupby(groups).split.nunique() > 1).any():
        raise ValueError("Normalized duplicates cross the original benchmark splits")
    return frame


def metrics(y: pd.Series, p: pd.Series) -> dict:
    positives = int(y.sum())
    return {
        "n": len(y), "positive": positives, "negative": len(y) - positives,
        "roc_auc": float(roc_auc_score(y, p)) if y.nunique() == 2 else None,
        "f1": float(f1_score(y, p >= THRESHOLD, zero_division=0)),
        "ece": expected_calibration_error(y, p),
    }


def predict(frame: pd.DataFrame, p_ai: np.ndarray, p_intent: np.ndarray) -> pd.DataFrame:
    """Train matching provenance heads, holding frozen intent constant."""
    predictions = frame[["message_id", "text_sha256", "split", "source", "label", "y_intent"]].rename(
        columns={"label": "y_provenance"},
    ).copy()
    features = pd.DataFrame({"tfidf": p_ai, "curvature": frame.criterion})
    train = frame.split.eq("train")
    for mode, columns in (("full", ["tfidf", "curvature"]), ("no_curvature", ["tfidf"])):
        x = features[columns]
        head = LogisticRegression().fit(x.loc[train], frame.loc[train, "label"])
        predictions[f"provenance_{mode}"] = head.predict_proba(x)[:, 1]
        predictions[f"intent_{mode}"] = p_intent
    predictions["tfidf_provenance"] = p_ai
    return predictions


def summarize(predictions: pd.DataFrame) -> dict:
    return {
        split: {
            axis: {
                mode: metrics(part[f"y_{axis}"], part[f"{axis}_{mode}"])
                for mode in VARIANTS
            }
            for axis in AXES
        }
        for split, part in (
            ("validation", predictions.loc[predictions.split.eq("validation")]),
            ("test", predictions.loc[predictions.split.eq("test")]),
        )
    }


def report(result: dict) -> str:
    test = result["metrics"]["test"]
    prov = test["provenance"]["full"]
    valid = result["metrics"]["validation"]["provenance"]
    counts = result["split_counts"]
    lines = [
        "# Sprint 7, задача 2 — вклад Fast-DetectGPT",
        "",
        f"Совпали все {result['cohort_size']} оценённых писем. Исходные части Sprint 3: "
        f"{counts['train']} train, {counts['validation']} validation, {counts['test']} test.",
        "",
        "| Ось | Вариант | n | ROC-AUC | F1 при 0,5 | ECE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for axis in AXES:
        for mode in VARIANTS:
            row = test[axis][mode]
            score = row["roc_auc"]
            auc = "не определён" if score is None else f"{score:.4f}"
            lines.append(f"| {axis} | {mode} | {row['n']} | {auc} | {row['f1']:.4f} | {row['ece']:.4f} |")
    lines += [
        "",
        f"На test Fast-DetectGPT изменил ECE provenance с "
        f"{test['provenance']['no_curvature']['ece']:.4f} до {prov['ece']:.4f}. "
        f"На validation направление обратное: {valid['no_curvature']['ece']:.4f} "
        f"без curvature и {valid['full']['ece']:.4f} с curvature. "
        "Устойчивого улучшения калибровки эти две выборки не подтверждают.",
        "",
        f"На test для provenance {prov['positive']} примеров с меткой ИИ и "
        f"{prov['negative']} с меткой human. Малый тест и различие источников по классам "
        "ограничивают переносимость оценки. Метка human у исторических писем Nazario — допущение корпуса.",
        "",
        "На оси intent все 185 писем размечены как фишинг. ROC-AUC требует обоих классов. "
        "F1 описывает этот положительный набор, а ECE отражает средний дефицит уверенности "
        "на положительном классе. Для оценки ложных срабатываний и калибровки нужен набор с обоими классами.",
        "",
        "Обе версии используют одну замороженную intent-модель. Для provenance две логистические головы "
        "обучены на одном train: full получает TF-IDF и сырую оценку Fast-DetectGPT, "
        "no_curvature получает только TF-IDF. Порог 0,5 фиксирован. Validation и test использованы "
        "только для оценки. У входов сверены идентификаторы, метки, нормализованные и точные хэши "
        "относительно истории обучения замороженных моделей.",
        "",
        "Когорту составляют LLMGen-Phishing (Apache‑2.0) и Nazario (CC BY 4.0). "
        "Локальный вывод: `predictions.parquet`, `metrics.json` и этот отчёт. "
        "В Git опубликованы только агрегаты. См. [протокол Sprint 3](../../reports/sprint3-llm/report.md).",
        "",
        "## Внешний LLM-перефраз",
        "",
        "Подтверждённого внешнего результата для пакета из 390 писем пока нет. "
        "Доступен [локальный прогон Sprint 6](sprint6-attacks-partial.md). "
        "Проверка внешнего перефраза и критерий на 600 письмах остаются открытыми.",
        "",
        "## Воспроизведение",
        "",
        "Взять оригинальный `email_scores.parquet` Sprint 3, `bench_licensed.zip` "
        "и манифест с двумя замороженными моделями из доверенного командного архива Sprint 6.",
        "",
        "```bash",
        "make eval ABLA_CURVATURE=1 CURVATURE_SCORES=/path/email_scores.parquet "
        "CURVATURE_BENCH=/path/bench_licensed.zip CURVATURE_MODELS=/path/models/models.json",
        "```",
        "",
        "На Windows можно использовать вызов `python scripts/evaluate_sprint7_curvature.py` "
        "с аргументами из Makefile.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True, help="Original bench_licensed.zip")
    parser.add_argument("--models", type=Path, required=True, help="Trusted team model manifest")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    calibration = ROOT / "reports/sprint3-llm/email_calibration.json"
    receipt = json.loads(calibration.with_name("run_provenance.json").read_text(encoding="utf-8"))
    benchmark_sha256 = sha256(args.benchmark)
    if benchmark_sha256 != receipt["email_zip_sha256"]:
        raise ValueError("Benchmark archive differs from the original Sprint 3 cohort")
    frozen_scores = LLMScoreStore(args.scores, calibration)
    frame = match_benchmark(frozen_scores.frame, args.benchmark)
    manifest, models = verify_models(args.models, frame[["text", "text_sha256"]].to_dict("records"))
    with threadpool_limits(limits=2):
        p_ai = models["provenance"].predict_proba(frame.text)[:, 1]
        p_intent = models["intent"].predict_proba(frame.text)[:, 1]
        predictions = predict(frame, p_ai, p_intent)
    result = {
        "cohort_size": len(frame),
        "split_counts": frame.split.value_counts().to_dict(),
        "threshold": THRESHOLD,
        "metrics": summarize(predictions),
        "fast_detectgpt_version": frozen_scores.model_version,
        "model_versions": {name: manifest["models"][name]["version"] for name in AXES},
        "input_sha256": {name: sha256(path) for name, path in (
            ("scores", args.scores), ("models", args.models),
        )},
    }
    result["input_sha256"]["benchmark"] = benchmark_sha256
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "predictions.parquet"
    predictions.to_parquet(path, index=False)
    result["predictions_sha256"] = sha256(path)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.out / "report.md").write_text(report(result), encoding="utf-8")
    print(f"Evaluated {len(predictions)} emails. Report: {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
