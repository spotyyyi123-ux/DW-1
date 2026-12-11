"""Expand only the stack training sample and validate before a new CoAT test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from dw1.models.ru_detector import digest
from dw1.models.ru_style import stack_margin
from scripts.audit_ru_style_holdout import overlapping
from scripts.prepare_w1 import clean_exact
from scripts.train_ru_detector import write
from scripts.train_ru_style import read_source, restore_prior, transform

SEED = 20261222
GRID = ((15, 290, 0.1, 2.0), (31, 400, 0.08, 3.0))


def prepare(raw, baseline, forward, out):
    source, frames = read_source(raw, baseline)
    known, confirmation = restore_prior(baseline, frames)
    frozen = pd.read_parquet(forward / "private_population.parquet")
    previous = pd.concat([known, confirmation, frozen], ignore_index=True)
    extra = clean_exact(frames["train"])
    extra = extra[~extra.fingerprint.isin(previous.fingerprint) & ~extra.id.isin(previous.id)]
    extra = extra[extra.fingerprint.map(lambda s: int(s[:8], 16) % 10 != 0)]
    extra = extra.groupby("label", group_keys=False).sample(n=12000, random_state=SEED)
    extra["split"] = "stack"
    fresh = clean_exact(frames["validation"])
    fresh = fresh[~fresh.fingerprint.isin(previous.fingerprint) & ~fresh.id.isin(previous.id)]
    fresh = fresh.groupby("label", group_keys=False).sample(n=4000, random_state=SEED)
    fresh["split"] = "confirmation"
    data = pd.concat([frozen[frozen.split != "confirmation"], extra, fresh], ignore_index=True)
    if data.id.duplicated().any() or data.fingerprint.duplicated().any():
        raise ValueError("Repeated identities")
    data["message_id"] = "coat-" + data.id.astype(str)
    val = data[data.split == "validation"]
    trained = data[data.split.isin(["profile", "stack"])]
    duplicates = overlapping(pd.concat([val, fresh]), trained.text)
    seen = previous[~previous["split"].isin(["profile", "stack", "train"])]
    final_duplicates = overlapping(fresh, seen.text)
    val_bad = sorted(int(i) for i in duplicates & set(val.id))
    test_bad = sorted(int(i) for i in (duplicates | final_duplicates) & set(fresh.id))
    data.to_parquet(out / "private_population.parquet", index=False)
    write(
        out / "holdout_audit.json",
        dict(
            rule="Jaccard >= .8 on normalized word 5-shingles",
            validation_excluded=val_bad,
            confirmation_excluded=test_bad,
        ),
    )
    write(
        out / "source.json",
        dict(
            dataset="RussianNLP/coat",
            license="Apache-2.0",
            revision=source["revision"],
            raw_sha256=source["raw_sha256"],
            seed=SEED,
            population_counts=data.groupby("split").size().to_dict(),
            observed_prior_test_ids_excluded=True,
        ),
    )
    print("Fixed splits", data.groupby("split").size().to_dict(), flush=True)
    return data, val_bad


def run(raw, baseline, forward, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "release_policy.json").exists():
        raise ValueError("Choose a fresh run directory")
    write(
        out / "release_policy.json",
        dict(
            test_observed_from_earlier_round=True,
            target_auc=0.9,
            candidates=GRID,
            merge="equal margin average",
            selection="max AUC on fixed audited validation only, ties by trial order",
            previous_models_test_inaccessible_during_selection=True,
        ),
    )
    data, excluded = prepare(raw, baseline, forward, out)
    receipt = json.loads((forward / "model.json").read_text())
    path = forward / "model.joblib"
    if receipt["model_sha256"] != digest(path):
        raise ValueError("Earlier candidate receipt mismatch")
    old = joblib.load(path)
    if len(old["profiles"]) != 4:
        raise ValueError("Expected the trained word and character profiles")
    development = data[data.split.isin(["stack", "validation"]) & ~data.id.isin(excluded)]
    is_val = development.split.eq("validation").to_numpy()
    values = transform(development, old["word_model"], old["profiles"])
    labels = development.label.to_numpy()
    x, y = values[~is_val], labels[~is_val]
    xv, yv = values[is_val], labels[is_val]
    del values
    trials = []
    best = None
    best_auc = -1.0
    models = [(old["stack"], old["char_stack"])]
    char_dim = old["char_stack"].n_features_in_
    for leaves, rounds, rate, l2 in GRID:
        for inputs, typ in ((x, "char_word"), (x[:, :char_dim], "char")):
            print("Fitting", typ, leaves, rounds, flush=True)
            model = HistGradientBoostingClassifier(
                max_leaf_nodes=leaves,
                max_iter=rounds,
                learning_rate=rate,
                l2_regularization=l2,
                early_stopping=False,
                random_state=SEED,
            ).fit(inputs, y)
            if typ == "char_word":
                word = model
            else:
                models.append((word, model))
    for k, (word, char) in enumerate(models):
        choices = [
            (f"pair_{k}", dict(old, stack=word, char_stack=char)),
        ]
        if k:
            choices.append((f"new_char_{k}", dict(old, stack=old["stack"], char_stack=char)))
            choices.append((f"new_word_{k}", dict(old, stack=word, char_stack=old["char_stack"])))
        for name, bundle in choices:
            margin = stack_margin(bundle, xv)
            auc = float(roc_auc_score(yv, margin))
            trials.append(dict(name=name, auc=auc))
            print(name, auc, flush=True)
            if auc > best_auc:
                best = (name, bundle, margin)
                best_auc = auc
    if best is None:
        raise RuntimeError("No validation scores")
    name, bundle, margin = best
    calibration = LogisticRegression().fit(np.asarray(margin)[:, None], yv)
    if calibration.coef_[0, 0] <= 0:
        raise ValueError("Invalid calibration")
    bundle.update(
        platt_coef=float(calibration.coef_[0, 0]), platt_intercept=float(calibration.intercept_[0])
    )
    model_path = out / "model.joblib"
    joblib.dump(bundle, model_path, compress=3)
    write(
        out / "model.json",
        dict(
            model_version=receipt["model_version"],
            model_sha256=digest(model_path),
            earlier_round_sha256=digest(path),
        ),
    )
    write(
        out / "release_selection.json",
        dict(
            selected=name,
            validation_n=len(yv),
            trial_results=trials,
            audit_sha256=digest(out / "holdout_audit.json"),
            new_test_scores_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/runs/ru-style-stack-expanded"))
    parser.add_argument("--baseline", type=Path, default=Path("data/runs/ru-word-char-expanded"))
    parser.add_argument("--prior", type=Path, default=Path("data/runs/ru-style-stack-release"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/coat"))
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.raw, args.baseline, args.prior, args.out)
