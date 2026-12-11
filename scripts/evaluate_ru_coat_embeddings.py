"""Fit frozen Mini-FRIDA embedding heads and test on unseen CoAT records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from evaluate_ru_coat_expanded import build_splits, read_bundle, summarize, write_bundle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dw1.models.ru_coat_features import expanded_components
from dw1.models.ru_cpu_ensemble import EMBEDDING_VERSION
from dw1.models.ru_frida_embeddings import FridaEmbeddings

SEED = 20261213
COMBINATIONS = {
    "embeddings": ["embedding_linear", "embedding_tree"],
    "embeddings_lexical": ["lexical", "nbsvm", "stylometry", "embedding_linear", "embedding_tree"],
    "all": [
        "lexical", "nbsvm", "stylometry", "mini_frida", "embedding_linear", "embedding_tree",
    ],
}


def embed(encoder: FridaEmbeddings, texts: list[str], stage: str) -> tuple[np.ndarray, np.ndarray]:
    result = np.empty((len(texts), 936), dtype=np.float32)
    probabilities = np.empty(len(texts))
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    for start in range(0, len(texts), 32):
        indexes = order[start:start + 32]
        result[indexes], probabilities[indexes] = encoder.features([texts[i] for i in indexes])
        if start % 1600 == 0:
            print(f"{stage} embeddings: {start + len(indexes)}/{len(texts)}", flush=True)
    return result, probabilities


def score(frame, encoder, prior, linear, tree):
    texts = frame.text.tolist()
    hidden, probability = embed(encoder, texts, str(frame.split.iloc[0]))
    lexical = expanded_components(prior, texts)
    scores = frame.drop(columns="text").copy()
    scores[["lexical", "nbsvm", "stylometry"]] = lexical
    scores["mini_frida"] = probability
    scores["embedding_linear"] = linear.predict_proba(hidden)[:, 1]
    scores["embedding_tree"] = tree.booster_.predict(hidden)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--legacy-ids", type=Path, default=Path("reports/ru-v5/legacy_ids.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frame, audit = build_splits(
        args.raw, args.legacy_ids, args.previous / "predictions.parquet",
        args.expanded / "predictions.parquet", seed=SEED,
    )
    train = frame.loc[frame.split == "train"].groupby("label").sample(n=6500, random_state=SEED)
    print(f"Frozen split sizes: {frame.groupby('split').size().to_dict()}", flush=True)
    prior = read_bundle(args.expanded)
    encoder = FridaEmbeddings(args.model_dir)
    with threadpool_limits(limits=4):
        vectors, _ = embed(encoder, train.text.tolist(), "train")
        linear = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=500, random_state=SEED),
        ).fit(vectors, train.label)
        tree = lgb.LGBMClassifier(
            n_estimators=440, learning_rate=0.05, num_leaves=23, min_child_samples=35,
            colsample_bytree=0.75, reg_lambda=2, random_state=SEED, n_jobs=4, verbosity=-1,
        ).fit(vectors, train.label)
        dev = score(frame.loc[frame.split.isin(["stack", "selection"])], encoder, prior,
                    linear, tree)
        fit = dev.loc[dev.split == "stack"]
        selection = dev.loc[dev.split == "selection"]
        stacks = {}
        validation = {}
        for candidate, features in COMBINATIONS.items():
            estimator = LogisticRegression(C=10, max_iter=500, random_state=SEED)
            estimator.fit(fit[features].to_numpy(), fit.label)
            validation[candidate] = float(roc_auc_score(
                selection.label, estimator.predict_proba(selection[features].to_numpy())[:, 1],
            ))
            stacks[candidate] = estimator
        chosen = max(validation, key=validation.__getitem__)
        print(f"Frozen selection: {chosen} {validation}", flush=True)
        test = score(frame.loc[frame.split == "test"], encoder, prior, linear, tree)
        test["p_ai"] = stacks[chosen].predict_proba(test[COMBINATIONS[chosen]].to_numpy())[:, 1]
        test["previous_stack"] = prior["stack"].predict_proba(
            test[prior["columns"]].to_numpy()
        )[:, 1]
    metrics = summarize(test.label, test.p_ai)
    result = {
        "dataset": "RussianNLP/coat", "audit": audit, "train_embeddings": len(train),
        "split_counts": frame.groupby("split").size().to_dict(), "validation_auc": validation,
        "selected_on_validation": chosen, "target_auc": 0.90,
        "target_met": metrics["roc_auc"] >= 0.90,
        "test": {"embeddings_stack": metrics, "previous_stack": summarize(
            test.label, test.previous_stack,
        )},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    test.to_parquet(args.out / "predictions.parquet", index=False)
    receipt = write_bundle(args.out, {
        **prior, "embedding_linear": linear, "embedding_tree": tree,
        "stack": stacks[chosen], "columns": COMBINATIONS[chosen],
    }, args.model_dir, EMBEDDING_VERSION)
    result.update(predictions_sha256=receipt["predictions_sha256"],
                  model_sha256=receipt["sha256"], sklearn=receipt["sklearn"])
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
