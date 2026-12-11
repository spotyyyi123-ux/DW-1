"""Fit stronger CPU CoAT candidates and evaluate one selection on a fresh holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from evaluate_ru_v5_cpu import REVISION, frida_scores
from prepare_w1 import clean_exact, remove_near_leaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from dw1.models.ru_coat_features import FEATURES, expanded_components, expanded_style
from dw1.models.ru_cpu_ensemble import EXPANDED_VERSION, MAX_CHARS, component_scores

SEED = 20261212


def read_coat_pools(
    raw: Path, legacy_ids: Path, seen: tuple[Path, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    excluded = set(json.loads(legacy_ids.read_text(encoding="utf-8")))
    previous = pd.concat(
        [pd.read_parquet(path, columns=["id", "fingerprint", "split"]) for path in seen],
        ignore_index=True,
    )
    previous = previous.loc[previous.split == "test"]
    train_path = raw / "coat-train.parquet"
    test_path = raw / "coat-validation.parquet"
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    for frame in (train, test):
        if set(frame.label.unique()) != {0, 1} or frame.id.duplicated().any():
            raise ValueError("Invalid CoAT labels or duplicate IDs in source parquet")
    train = clean_exact(train.loc[~train.id.isin(excluded | set(previous.id))])
    forbidden = set(train.fingerprint) | set(previous.fingerprint)
    test = clean_exact(test.loc[~test.id.isin(excluded | set(previous.id) | set(train.id))])
    test = test.loc[~test.fingerprint.isin(forbidden)]
    return train, test, {
        "revision": REVISION,
        "seen_test_ids_excluded": len(previous),
        "legacy_ids_excluded": len(excluded),
        "input_sha256": {
            (path.name if path in {train_path, test_path} else f"prior-{i - 1}"):
            hashlib.sha256(path.read_bytes()).hexdigest()
            for i, path in enumerate((train_path, test_path, *seen))
        },
    }


def build_splits(
    raw: Path, legacy_ids: Path, *seen: Path, seed: int = SEED, stack_per_class: int = 800,
    test_per_class: int = 1300, train_per_class: int = 22000,
) -> tuple[pd.DataFrame, dict]:
    train, test, audit = read_coat_pools(raw, legacy_ids, seen)
    bucket = train.fingerprint.map(lambda value: int(value[:8], 16) % 20)
    groups = [
        ("train", train.loc[bucket >= 4], train_per_class),
        ("stack", train.loc[bucket < 2], stack_per_class),
        ("selection", train.loc[(bucket >= 2) & (bucket < 4)], 800),
        ("test", test, test_per_class),
    ]
    frame = pd.concat([
        pool.groupby("label").sample(n=count, random_state=seed).assign(split=split)
        for split, pool, count in groups
    ], ignore_index=True)
    # Reuse the repository's LSH check without folding the two development roles.
    frame["role"] = frame.split
    frame["split"] = frame.split.replace({"stack": "validation", "selection": "validation"})
    frame, removed = remove_near_leaks(frame)
    frame["split"] = frame.pop("role")
    if frame.id.duplicated().any() or frame.fingerprint.duplicated().any():
        raise ValueError("Overlapping CoAT benchmark rows")
    return frame.reset_index(drop=True), {**audit, "seed": seed, "near_duplicates_removed": removed}


def fit_candidates(
    train: pd.DataFrame, dev: pd.DataFrame, model_dir: Path,
) -> tuple[dict, pd.DataFrame]:
    labels = train.label.to_numpy()
    texts = train.text.str.slice(0, MAX_CHARS).tolist()
    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2), max_features=95000, min_df=3,
            sublinear_tf=True, dtype=np.float32,
        )),
        ("char", TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), max_features=140000, min_df=5,
            sublinear_tf=True, dtype=np.float32,
        )),
    ])
    x = vectorizer.fit_transform(texts)
    print(f"Lexical matrix: {x.shape}, {x.nnz} nonzero", flush=True)
    lexical = LogisticRegression(C=8, max_iter=500, random_state=SEED).fit(x, labels)
    pos = np.asarray(x[labels == 1].sum(axis=0)).ravel() + 1
    neg = np.asarray(x[labels == 0].sum(axis=0)).ravel() + 1
    ratio = np.log((pos / pos.sum()) / (neg / neg.sum())).astype(np.float32)
    nbsvm = LinearSVC(C=3, dual="auto", max_iter=4000, random_state=SEED).fit(
        x.multiply(ratio).tocsr(), labels,
    )
    del x
    print("Lexical classifiers fitted", flush=True)
    stylometry = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.07, min_samples_leaf=30, random_state=SEED,
    ).fit([expanded_style(text) for text in texts], labels)
    print("Expanded stylometry fitted", flush=True)
    fitted = dict(vectorizer=vectorizer, lexical=lexical, nbsvm=nbsvm,
                  ratio=ratio, stylometry=stylometry)
    return fitted, add_scores(dev, fitted, model_dir)


def add_scores(frame: pd.DataFrame, fitted: dict, model_dir: Path) -> pd.DataFrame:
    texts = frame.text.tolist()
    scores = frame.drop(columns="text").copy()
    scores[FEATURES[:-1]] = expanded_components(fitted, texts)
    scores["mini_frida"] = frida_scores(texts, model_dir)
    return scores


def select_stack(dev: pd.DataFrame) -> tuple[str, LogisticRegression, list[str], dict]:
    fit = dev.loc[dev.split == "stack"]
    selection = dev.loc[dev.split == "selection"]
    results = {}
    candidates = {}
    for name, columns in (
        ("style", ["stylometry"]),
        ("sparse", ["lexical", "nbsvm"]),
        ("sparse_style", FEATURES[:-1]),
        ("all", FEATURES),
    ):
        model = LogisticRegression(C=10, max_iter=500, random_state=SEED)
        model.fit(fit[columns].to_numpy(), fit.label)
        p = model.predict_proba(selection[columns].to_numpy())[:, 1]
        results[name] = float(roc_auc_score(selection.label, p))
        candidates[name] = (model, columns)
    selected = max(results, key=results.__getitem__)
    model, columns = candidates[selected]
    return selected, model, columns, results


def summarize(y: pd.Series, p: pd.Series | np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "f1_at_0_5": float(f1_score(y, p >= 0.5)),
        "brier": float(brier_score_loss(y, p)),
    }


def write_bundle(out: Path, fitted: dict, model_dir: Path, version: str) -> dict:
    weights = out / "ensemble.joblib"
    joblib.dump(fitted, weights, compress=3)
    receipt = {
        "version": version,
        "sklearn": sklearn.__version__,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256((out / "predictions.parquet").read_bytes()).hexdigest(),
        "mini_frida": json.loads((model_dir / "manifest.json").read_text(encoding="utf-8")),
    }
    (out / "ensemble.manifest.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8",
    )
    return receipt


def read_bundle(directory: Path) -> dict:
    """Read an ensemble produced by a trusted local run."""
    manifest = json.loads((directory / "ensemble.manifest.json").read_text(encoding="utf-8"))
    weights = directory / "ensemble.joblib"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError(f"Hash mismatch in {directory}")
    return joblib.load(weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--legacy-ids", type=Path, default=Path("reports/ru-v5/legacy_ids.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    previous_predictions = args.previous / "predictions.parquet"
    frame, audit = build_splits(args.raw, args.legacy_ids, previous_predictions)
    print(f"Frozen split sizes: {frame.groupby('split').size().to_dict()}", flush=True)
    with threadpool_limits(limits=4):
        fitted, dev = fit_candidates(
            frame.loc[frame.split == "train"],
            frame.loc[frame.split.isin(["stack", "selection"])], args.model_dir,
        )
        selected, stack, columns, development = select_stack(dev)
        print(f"Frozen selection: {selected} {development}", flush=True)
        test = frame.loc[frame.split == "test"]
        scores = add_scores(test, fitted, args.model_dir)
        scores["p_ai"] = stack.predict_proba(scores[columns].to_numpy())[:, 1]
        old = read_bundle(args.previous)
        previous_features = component_scores(old["word_char"], old["style"], test.text.tolist())
        scores["previous_stack"] = old["stack"].predict_proba(
            np.column_stack((previous_features, scores.mini_frida))
        )[:, 1]
    score = summarize(scores.label, scores.p_ai)
    result = {
        "dataset": "RussianNLP/coat",
        "audit": audit,
        "split_counts": frame.groupby("split").size().to_dict(),
        "validation_auc": development,
        "selected_on_validation": selected,
        "target_auc": 0.90,
        "target_met": score["roc_auc"] >= 0.90,
        "test": {"expanded": score, "previous_stack": summarize(scores.label, scores.previous_stack)},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    predictions = args.out / "predictions.parquet"
    scores.to_parquet(predictions, index=False)
    receipt = write_bundle(
        args.out, {**fitted, "stack": stack, "columns": columns}, args.model_dir, EXPANDED_VERSION,
    )
    result.update(predictions_sha256=receipt["predictions_sha256"],
                  model_sha256=receipt["sha256"], sklearn=receipt["sklearn"])
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
