"""Train expanded lexical features and measure a paired CoAT holdout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from evaluate_ru_coat_embeddings import COMBINATIONS, score
from evaluate_ru_coat_expanded import build_splits, read_bundle, summarize, write_bundle
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from dw1.models.ru_coat_features import expanded_style
from dw1.models.ru_coat_lexical import lexical_features, shape_terms, word_terms
from dw1.models.ru_cpu_ensemble import LEXICAL_VERSION
from dw1.models.ru_frida_embeddings import FridaEmbeddings

SEED = 20261215
BASE = COMBINATIONS["all"]


def train_lexical(texts, labels):
    models = []
    for analyzer, grams, dimension in (
        (word_terms, (1, 1), 2**21),
        (shape_terms, (1, 1), 2**20),
        ("char", (4, 6), 2**21),
    ):
        vectorizer = HashingVectorizer(analyzer=analyzer, ngram_range=grams,
                                       n_features=dimension, norm=None,
                                       alternate_sign=False, dtype=np.float32)
        counts = vectorizer.transform(texts)
        class_counts = [np.asarray(counts[labels == k].sum(axis=0)).ravel() for k in (0, 1)]
        raw0, raw1 = class_counts
        occurrence_ratio = np.log((raw1 + 4) / (raw0 + 4)) - np.log(raw1.sum() / raw0.sum())
        tfidf = TfidfTransformer(sublinear_tf=True)
        features = tfidf.fit(counts).transform(counts, copy=False)
        linear = LogisticRegression(C=8, max_iter=230, random_state=SEED).fit(features, labels)
        neg, pos = [np.asarray(features[labels == k].sum(axis=0)).ravel() + 1 for k in (0, 1)]
        ratio = np.log((pos / pos.sum()) / (neg / neg.sum())).astype(np.float32)
        nb = LinearSVC(C=3, dual="auto", max_iter=2500, random_state=SEED).fit(
            features.multiply(ratio).tocsr(), labels,
        )
        models.append(dict(vectorizer=vectorizer, tfidf=tfidf, ratio=ratio,
                           occurrence_ratio=occurrence_ratio, linear=linear, nb=nb))
        print(f"Fitted lexical family {len(models)}: {features.shape}, {features.nnz} nnz", flush=True)
    return models


def design(frame, encoder, prior, lexical):
    scores = score(frame, encoder, prior, prior["embedding_linear"], prior["embedding_tree"])
    texts = frame.text.tolist()
    extra = lexical_features(lexical, texts)
    style = np.array([expanded_style(text) for text in texts])
    return scores, np.column_stack((scores[BASE], extra)), style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--seen", type=Path, nargs="+", required=True)
    parser.add_argument("--train-per-class", type=int, default=22000)
    parser.add_argument("--test-per-class", type=int, default=1300)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--legacy-ids", type=Path, default=Path("reports/ru-v5/legacy_ids.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frame, audit = build_splits(
        args.raw, args.legacy_ids, *(path / "predictions.parquet" for path in args.seen),
        seed=args.seed, stack_per_class=2600, train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
    )
    train = frame.loc[frame.split == "train"]
    print(f"Frozen split sizes: {frame.groupby('split').size().to_dict()}", flush=True)
    prior = read_bundle(args.embeddings)
    baseline = read_bundle(args.expanded)
    encoder = FridaEmbeddings(args.model_dir)
    with threadpool_limits(limits=5):
        lexical = train_lexical(train.text.str.slice(0, 6000).tolist(), train.label.to_numpy())
        dev = frame.loc[frame.split.isin(["stack", "selection"])]
        scores, features, style = design(dev, encoder, prior, lexical)
        stack = dev.split.eq("stack").to_numpy()
        labels = dev.label.to_numpy()
        selection = {}
        fitted = {}
        for name, classifier, use_style in (
            ("linear", make_pipeline(StandardScaler(), LogisticRegression(C=0.1)), False),
            ("tree", lgb.LGBMClassifier(n_estimators=300, learning_rate=0.035, num_leaves=12,
                                       max_depth=4, min_child_samples=85, reg_lambda=5,
                                       n_jobs=5, random_state=SEED, verbosity=-1), True),
        ):
            matrix = np.column_stack((features, style)) if use_style else features
            classifier.fit(matrix[stack], labels[stack])
            selection[name] = roc_auc_score(labels[~stack], classifier.predict_proba(matrix[~stack])[:, 1])
            fitted[name] = (classifier, use_style)
        selection["expanded_reference"] = roc_auc_score(
            labels[~stack], baseline["stack"].predict_proba(scores[baseline["columns"]].to_numpy()[~stack])[:, 1],
        )
        chosen = max(fitted, key=selection.__getitem__)
        classifier, use_style = fitted[chosen]
        print(f"Frozen selection: {chosen} {selection}", flush=True)
        scores, features, style = design(frame.loc[frame.split.eq("test")], encoder, prior, lexical)
        matrix = np.column_stack((features, style)) if use_style else features
        scores["p_ai"] = classifier.predict_proba(matrix)[:, 1]
        scores["previous_stack"] = baseline["stack"].predict_proba(scores[baseline["columns"]].to_numpy())[:, 1]
    metrics = summarize(scores.label, scores.p_ai)
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_parquet(args.out / "predictions.parquet", index=False)
    receipt = write_bundle(args.out, {
        **prior, "extra_lexical": lexical, "lexical_stack": classifier, "lexical_style": use_style,
    }, args.model_dir, LEXICAL_VERSION)
    result = {
        "dataset": "RussianNLP/coat", "audit": audit, "split_counts": frame.groupby("split").size().to_dict(),
        "validation_auc": selection, "selected_on_validation": chosen, "target_auc": 0.90,
        "target_met": metrics["roc_auc"] >= 0.90,
        "test": {"lexical": metrics, "expanded_reference": summarize(scores.label, scores.previous_stack)},
        "predictions_sha256": receipt["predictions_sha256"], "model_sha256": receipt["sha256"],
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
