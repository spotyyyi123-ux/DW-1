"""CoAT trial with character and word profile scores fitted only on train."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_ru_coat_embeddings import COMBINATIONS, score
from evaluate_ru_coat_expanded import build_splits, read_bundle, summarize, write_bundle
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dw1.models.ru_coat_features import profile_matrix
from dw1.models.ru_cpu_ensemble import MAX_CHARS, PROFILE_VERSION
from dw1.models.ru_frida_embeddings import FridaEmbeddings

SEED = 20261214
NGRAMS = [("char", (2, 3)), ("char", (4, 5)), ("word", (1, 1)), ("word", (2, 2))]


def fit_profiles(train: pd.DataFrame) -> list:
    labels = train.label.to_numpy()
    texts = train.text.str.slice(0, MAX_CHARS).tolist()
    profiles = []
    for analyzer, grams in NGRAMS:
        vectorizer = HashingVectorizer(
            analyzer=analyzer, ngram_range=grams, n_features=2**20, norm=None,
            alternate_sign=False, dtype=np.float32, token_pattern=r"(?u)\b\w+\b",
        )
        totals = np.zeros((2, vectorizer.n_features), dtype=np.float64)
        document_counts = np.zeros_like(totals)
        for start in range(0, len(texts), 1024):
            batch = vectorizer.transform(texts[start:start + 1024])
            batch_labels = labels[start:start + len(batch.indptr) - 1]
            for label in (0, 1):
                matches = batch[batch_labels == label]
                totals[label] += np.asarray(matches.sum(axis=0)).ravel()
                document_counts[label] += np.bincount(matches.indices, minlength=totals.shape[1])
        notes = []
        for counts in (totals, document_counts):
            logs = np.log((counts + 0.1) / (counts + 0.1).sum(axis=1, keepdims=True))
            notes.extend((logs[0], logs[1], logs[1] - logs[0]))
        for counts in (document_counts, totals):
            notes.extend((counts[0] == 0, counts[1] == 0, counts.sum(axis=0) <= 5))
        profiles.append((vectorizer, np.column_stack(notes).astype(np.float32)))
        print(f"Fitted profile {analyzer} {grams}", flush=True)
    return profiles


def add_profiles(frame, scores, profiles):
    matrix = profile_matrix(profiles, frame.text.tolist())
    names = [f"profile_{i}" for i in range(matrix.shape[1])]
    table = pd.DataFrame(matrix, columns=names, index=scores.index)
    table["log_length"] = np.log1p(frame.text.str.len())
    return pd.concat([scores, table], axis=1), names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frame, audit = build_splits(
        args.raw, Path("reports/ru-v5/legacy_ids.json"),
        *(path / "predictions.parquet" for path in (args.previous, args.expanded, args.embeddings)),
        seed=SEED, stack_per_class=2000,
    )
    prior = read_bundle(args.expanded)
    head = read_bundle(args.embeddings)
    encoder = FridaEmbeddings(args.model_dir)
    print(f"Frozen split sizes: {frame.groupby('split').size().to_dict()}", flush=True)
    with threadpool_limits(limits=4):
        profiles = fit_profiles(frame.loc[frame.split == "train"])
        dev_frame = frame.loc[frame.split.isin(["stack", "selection"])]
        dev = score(dev_frame, encoder, prior, head["embedding_linear"], head["embedding_tree"])
        dev, profile_names = add_profiles(dev_frame, dev, profiles)
        features = [*COMBINATIONS["all"], "log_length", *profile_names]
        split = dev.split == "stack"
        training, selection = dev.loc[split], dev.loc[~split]
        candidates = {
            "linear": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
            "trees": HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.05, max_leaf_nodes=12,
                min_samples_leaf=40, l2_regularization=1, random_state=SEED,
            ),
        }
        selection_auc = {}
        for name, model in candidates.items():
            model.fit(training[features].to_numpy(), training.label)
            selection_auc[name] = float(roc_auc_score(
                selection.label, model.predict_proba(selection[features].to_numpy())[:, 1],
            ))
        chosen = max(selection_auc, key=selection_auc.__getitem__)
        print(f"Frozen selection: {chosen} {selection_auc}", flush=True)
        test_frame = frame.loc[frame.split == "test"]
        test = score(test_frame, encoder, prior, head["embedding_linear"], head["embedding_tree"])
        test, _ = add_profiles(test_frame, test, profiles)
        test["p_ai"] = candidates[chosen].predict_proba(test[features].to_numpy())[:, 1]
        test["previous_stack"] = head["stack"].predict_proba(test[head["columns"]].to_numpy())[:, 1]
    metrics = summarize(test.label, test.p_ai)
    result = {
        "dataset": "RussianNLP/coat", "audit": audit,
        "split_counts": frame.groupby("split").size().to_dict(), "validation_auc": selection_auc,
        "selected_on_validation": chosen, "target_auc": 0.90,
        "target_met": metrics["roc_auc"] >= 0.90,
        "test": {"profiles_stack": metrics, "previous_stack": summarize(
            test.label, test.previous_stack,
        )},
    }
    args.out.mkdir(parents=True, exist_ok=False)
    pred = args.out / "predictions.parquet"
    test.drop(columns=[name for name in test if name.startswith("profile_")]).to_parquet(
        pred, index=False,
    )
    receipt = write_bundle(args.out, {
        **head, "profile_model": candidates[chosen], "profiles": profiles,
    }, args.model_dir, PROFILE_VERSION)
    result.update(predictions_sha256=receipt["predictions_sha256"],
                  model_sha256=receipt["sha256"], sklearn=receipt["sklearn"])
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
