"""Evaluate causal language-model statistics on an unseen CoAT validation subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from evaluate_ru_coat_expanded import (
    build_splits,
    read_bundle,
    read_coat_pools,
    summarize,
    write_bundle,
)
from evaluate_ru_coat_lexical import design
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dw1.models.ru_coat_surprisal import CausalSurprisal
from dw1.models.ru_detector import sha256
from dw1.models.ru_frida_embeddings import FridaEmbeddings

SEED = 20261216
TEST_PER_CLASS = 2200
VERSION = "ru-cpu-coat-stack-v6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--causal-dir", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--lexical", type=Path, required=True)
    parser.add_argument("--seen", type=Path, nargs="+", required=True)
    parser.add_argument("--legacy-ids", type=Path, default=Path("reports/ru-v5/legacy_ids.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reserve-only", action="store_true", help="Write test-ID reservation before evaluation.")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    seen = tuple(path / "predictions.parquet" for path in [*args.seen, args.lexical])
    if args.reserve_only:
        _, pool, _ = read_coat_pools(args.raw, args.legacy_ids, seen)
        reserved = pool.groupby("label").sample(n=TEST_PER_CLASS, random_state=SEED).assign(split="test")
        args.out.mkdir(parents=True, exist_ok=False)
        reserved[["id", "fingerprint", "split"]].to_parquet(args.out / "predictions.parquet", index=False)
        return
    frame, audit = build_splits(
        args.raw, args.legacy_ids, *seen, seed=SEED, stack_per_class=1500,
        test_per_class=TEST_PER_CLASS,
    )
    print(f"Frozen split sizes: {frame.groupby('split').size().to_dict()}", flush=True)
    causal = CausalSurprisal(args.causal_dir)
    base = read_bundle(args.expanded)
    prior = read_bundle(args.lexical)
    encoder = FridaEmbeddings(args.model_dir)
    with threadpool_limits(limits=5):
        dev = frame.loc[frame.split.isin(["stack", "selection"])]
        scores, lexical, style = design(dev, encoder, prior, prior["extra_lexical"])
        stack = dev.split.eq("stack").to_numpy()
        y = dev.label.to_numpy()
        lex_only = np.column_stack((lexical, style)) if prior["lexical_style"] else lexical
        references = {
            "expanded_reference": base["stack"].predict_proba(scores[base["columns"]].to_numpy())[:, 1],
            "lexical_reference": prior["lexical_stack"].predict_proba(lex_only)[:, 1],
        }
        lm = causal.features(dev.text.tolist(), "development")
        versions = {
            "linear": make_pipeline(StandardScaler(), LogisticRegression(C=0.1)),
            "tree": lgb.LGBMClassifier(n_estimators=260, learning_rate=0.035, num_leaves=12,
                                       max_depth=4, min_child_samples=80, reg_lambda=6,
                                       n_jobs=5, random_state=SEED, verbosity=-1),
        }
        validation = {name: roc_auc_score(y[~stack], p[~stack]) for name, p in references.items()}
        for name, model in versions.items():
            x = np.column_stack((lexical, lm, style)) if name == "tree" else np.column_stack((lexical, lm))
            model.fit(x[stack], y[stack])
            validation[name] = roc_auc_score(y[~stack], model.predict_proba(x[~stack])[:, 1])
        validation["surprisal_only"] = roc_auc_score(y[~stack], -lm[~stack, 0])
        chosen = max(versions, key=validation.__getitem__)
        classifier = versions[chosen]
        print(f"Frozen selection: {chosen} {validation}", flush=True)

        test = frame.loc[frame.split.eq("test")]
        scores, lexical, style = design(test, encoder, prior, prior["extra_lexical"])
        lm = causal.features(test.text.tolist(), "test")
        matrix = np.column_stack((lexical, lm, style)) if chosen == "tree" else np.column_stack((lexical, lm))
        lex_only = np.column_stack((lexical, style)) if prior["lexical_style"] else lexical
        scores["p_ai"] = classifier.predict_proba(matrix)[:, 1]
        scores["lexical_reference"] = prior["lexical_stack"].predict_proba(lex_only)[:, 1]
        scores["previous_stack"] = base["stack"].predict_proba(scores[base["columns"]].to_numpy())[:, 1]
    metrics = {
        key: summarize(scores.label, scores[column])
        for key, column in (("surprisal", "p_ai"), ("lexical_reference", "lexical_reference"),
                            ("expanded_reference", "previous_stack"))
    }
    causal_files = {name: sha256(args.causal_dir / name)
                    for name in ("tokenizer.json", "onnx/model_quantized.onnx")}
    args.out.mkdir(parents=True, exist_ok=False)
    scores.to_parquet(args.out / "predictions.parquet", index=False)
    receipt = write_bundle(args.out, {
        **prior, "surprisal_stack": classifier, "surprisal_style": chosen == "tree",
        "causal_files": causal_files,
    }, args.model_dir, VERSION)
    result = {
        "dataset": "RussianNLP/coat", "audit": audit, "split_counts": frame.groupby("split").size().to_dict(),
        "validation_auc": validation, "selected_on_validation": chosen, "target_auc": 0.90,
        "target_met": metrics["surprisal"]["roc_auc"] >= 0.90,
        "test": metrics, "causal_files": causal_files,
        "predictions_sha256": receipt["predictions_sha256"], "model_sha256": receipt["sha256"],
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
