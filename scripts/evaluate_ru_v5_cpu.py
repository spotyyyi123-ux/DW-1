"""Compare portable Russian provenance classifiers on a fresh CoAT holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from prepare_w1 import clean_exact, remove_near_leaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from threadpoolctl import threadpool_limits

from dw1.models.ru_cpu_ensemble import MAX_CHARS, VERSION, style
from dw1.models.ru_detector import RussianDetector

SEED = 20261211
REVISION = "a2698e9e441144d39bedbc1d5812bb6351102d06"
LLMTRACE_REVISION = "252e21e3dca713bc82bc3c1ef73bf533d7c9fc7e"
COMPONENTS = ["word_char", "style", "mini_frida"]


def load_splits(raw: Path, legacy_ids: Path) -> tuple[pd.DataFrame, dict]:
    excluded = set(json.loads(legacy_ids.read_text(encoding="utf-8")))
    train_raw, test_raw = (raw / f"coat-{split}.parquet" for split in ("train", "validation"))
    inputs = []
    for path in (train_raw, test_raw):
        frame = pd.read_parquet(path, columns=["id", "text", "label"])
        if set(frame.label.unique()) != {0, 1} or frame.id.duplicated().any():
            raise ValueError(f"Expected unique CoAT IDs and binary labels in {path}")
        frame = clean_exact(frame.loc[~frame.id.isin(excluded)])
        inputs.append(frame)
    train, test = inputs
    test = test.loc[~test.id.isin(train.id)].copy()
    test = test.loc[~test.fingerprint.isin(train.fingerprint)].assign(split="test")
    train["split"] = train.fingerprint.map(
        lambda value: "validation" if int(value[:8], 16) % 10 == 0 else "train"
    )
    parts = []
    for name, pool, limit in (
        ("train", train, 6000), ("validation", train, 800), ("test", test, 800),
    ):
        parts.append(
            pool.loc[pool.split == name].groupby("label").sample(n=limit, random_state=SEED)
        )
    frame = pd.concat(parts, ignore_index=True)
    frame, removed = remove_near_leaks(frame)
    if frame.id.duplicated().any() or frame.fingerprint.duplicated().any():
        raise ValueError("Duplicate benchmark ID or text")
    return frame.reset_index(drop=True), {
        "revision": REVISION,
        "dataset": "RussianNLP/coat",
        "seed": SEED,
        "legacy_ids_excluded": len(excluded),
        "near_duplicates_removed": removed,
        "input_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (train_raw, test_raw)
        },
        "split_policy": "official validation held out; development from official train",
    }


def fit_scores(frame: pd.DataFrame, model_dir: Path) -> dict:
    training = frame.split == "train"
    development = frame.loc[training]
    evaluation = frame.loc[~training]
    dev_text = development.text.str.slice(0, MAX_CHARS).tolist()
    eval_text = evaluation.text.str.slice(0, MAX_CHARS).tolist()
    words = TfidfVectorizer(ngram_range=(1, 2), max_features=40000, min_df=2, sublinear_tf=True)
    characters = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), max_features=85000, min_df=3,
        sublinear_tf=True, dtype=np.float32,
    )
    fitted = {}
    for name, features in (
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)),
        ("word_char", FeatureUnion([("words", words), ("characters", characters)])),
    ):
        model = make_pipeline(features, LogisticRegression(max_iter=500, random_state=SEED))
        model.fit(dev_text, development.label)
        frame.loc[~training, name] = model.predict_proba(eval_text)[:, 1]
        fitted[name] = model
        print(f"Scored {name}", flush=True)
    stylometry = HistGradientBoostingClassifier(
        max_iter=160, min_samples_leaf=30, random_state=SEED,
    ).fit([style(text) for text in dev_text], development.label)
    frame.loc[~training, "style"] = stylometry.predict_proba([style(t) for t in eval_text])[:, 1]
    print("Scored style", flush=True)

    frame.loc[~training, "mini_frida"] = frida_scores(evaluation.text.tolist(), model_dir)
    return {"word_char": fitted["word_char"], "style": stylometry}


def frida_scores(texts: list[str], model_dir: Path) -> np.ndarray:
    detector = RussianDetector(model_dir)
    scores = np.empty(len(texts))
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    for start in range(0, len(order), 32):
        indexes = order[start:start + 32]
        scores[indexes] = detector.predict([texts[index] for index in indexes])
        if start % 640 == 0:
            print(f"Mini-FRIDA: {start + len(indexes)}/{len(texts)}", flush=True)
    return scores


def llmtrace_test(path: Path, model_dir: Path) -> tuple[pd.DataFrame, dict]:
    # Read the released test split without retaining prompts or English rows.
    with path.open(encoding="utf-8") as handle:
        rows = (json.loads(line) for line in handle if line.strip())
        frame = pd.DataFrame.from_records(
            (row["topic_id"], row["data_type"], row["text"], row["label"])
            for row in rows if row["lang"] == "ru"
        )
    frame.columns = ["topic_id", "domain", "text", "label"]
    frame["label"] = frame.label.map({"human": 0, "ai": 1})
    if frame.label.isna().any():
        raise ValueError("Unexpected LLMTrace label")
    frame = clean_exact(frame).drop_duplicates(["topic_id", "label"])
    frame = frame.groupby("label").sample(n=400, random_state=SEED).assign(split="test")
    frame["mini_frida"] = frida_scores(frame.text.tolist(), model_dir)
    auc = float(roc_auc_score(frame.label, frame.mini_frida))
    return frame, {
        "dataset": {
            "dataset": "iitolstykh/LLMTrace_classification",
            "revision": LLMTRACE_REVISION,
            "seed": SEED,
            "source_split": "test",
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "scope": "in-domain test of a model trained on LLMTrace train",
        },
        "split_counts": {"test": len(frame)},
        "target_auc": 0.90,
        "target_met": auc >= 0.90,
        "methods": {"mini_frida": {
            "test_auc": auc,
            "test_f1_at_0_5": float(f1_score(frame.label, frame.mini_frida >= 0.5)),
            "test_brier": float(brier_score_loss(frame.label, frame.mini_frida)),
        }},
    }


def paired_interval(test: pd.DataFrame, selected: str) -> list[float]:
    labels = test.label.to_numpy()
    baseline = test.word.to_numpy()
    candidate = test[selected].to_numpy()
    by_label = [np.flatnonzero(labels == label) for label in (0, 1)]
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(300):
        indexes = np.concatenate([rng.choice(rows, len(rows), replace=True) for rows in by_label])
        differences.append(
            roc_auc_score(labels[indexes], candidate[indexes])
            - roc_auc_score(labels[indexes], baseline[indexes])
        )
    return np.quantile(differences, [0.025, 0.975]).tolist()


def fit_stack(frame: pd.DataFrame) -> LogisticRegression:
    validation = frame.loc[frame.split == "validation"]
    return LogisticRegression(C=1, random_state=SEED).fit(
        validation[COMPONENTS].to_numpy(), validation.label,
    )


def evaluate(frame: pd.DataFrame, *, stack: LogisticRegression | None = None) -> dict:
    validation = frame.loc[frame.split == "validation"]
    test = frame.loc[frame.split == "test"]
    # Fit the stack only on validation predictions from frozen base models.
    if stack is None:
        stack = fit_stack(frame)
    for part in (validation, test):
        frame.loc[part.index, "stack"] = stack.predict_proba(part[COMPONENTS].to_numpy())[:, 1]
    validation = frame.loc[validation.index]
    test = frame.loc[test.index]
    methods = ["word", *COMPONENTS, "stack"]
    val_auc = {name: float(roc_auc_score(validation.label, validation[name])) for name in methods}
    selected = max(methods, key=val_auc.__getitem__)
    results = {
        name: {
            "validation_auc": val_auc[name],
            "test_auc": float(roc_auc_score(test.label, test[name])),
            "test_f1_at_0_5": float(f1_score(test.label, test[name] >= 0.5)),
            "test_brier": float(brier_score_loss(test.label, test[name])),
        } for name in methods
    }
    return {
        "selected_on_validation": selected,
        "target_auc": 0.90,
        "target_met": results[selected]["test_auc"] >= 0.90,
        "paired_delta_auc_ci95": paired_interval(test, selected),
        "methods": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--raw", type=Path)
    inputs.add_argument("--llmtrace-test", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--legacy-ids", type=Path, default=Path("reports/ru-v5/legacy_ids.json"))
    parser.add_argument("--out", type=Path, default=Path("data/runs/ru-v5/cpu-evaluation"))
    args = parser.parse_args()
    start = time.monotonic()
    fitted = None
    with threadpool_limits(limits=3):
        if args.llmtrace_test is not None:
            frame, result = llmtrace_test(args.llmtrace_test, args.model_dir)
        else:
            frame, metadata = load_splits(args.raw, args.legacy_ids)
            counts = frame.groupby("split").size().to_dict()
            print(f"Frozen split sizes: {counts}", flush=True)
            fitted = fit_scores(frame, args.model_dir)
            fitted["stack"] = fit_stack(frame)
            result = evaluate(frame, stack=fitted["stack"])
            result.update(dataset=metadata, split_counts=counts)
    result.update(
        mini_frida=json.loads((args.model_dir / "manifest.json").read_text(encoding="utf-8")),
        elapsed_seconds=round(time.monotonic() - start, 2),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "predictions.parquet"
    frame.loc[frame.split != "train"].drop(columns="text").to_parquet(output, index=False)
    result["predictions_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    if fitted is not None:
        weights = args.out / "ensemble.joblib"
        joblib.dump(fitted, weights, compress=3)
        receipt = {
            "version": VERSION,
            "sklearn": sklearn.__version__,
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "predictions_sha256": result["predictions_sha256"],
            "mini_frida": result["mini_frida"],
        }
        (args.out / "ensemble.manifest.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8",
        )
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
