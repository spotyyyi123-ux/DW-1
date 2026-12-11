"""Compare linear mixing of frozen component scores using CV on validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dw1.models.ru_detector import digest
from dw1.models.ru_style import mix_inputs, stack_margin
from scripts.audit_ru_style_holdout import overlapping
from scripts.prepare_w1 import clean_exact
from scripts.train_ru_detector import write
from scripts.train_ru_style import read_source, restore_prior, transform

SEED = 20261223


def load_model(run):
    meta = json.loads((run / "model.json").read_text())
    artifact = run / "model.joblib"
    if meta["model_sha256"] != digest(artifact):
        raise ValueError("Frozen component hash mismatch")
    return joblib.load(artifact), meta


def run(raw, baseline, first, expanded, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "release_policy.json").exists():
        raise ValueError("Use a new run directory")
    write(
        out / "release_policy.json",
        dict(
            prior_tests_observed=True,
            candidate_set=["equal_margin", "linear_mix", "length_mix"],
            selection="max AUC on previous audited validation; fitted mixers use 5-fold OOF",
            final_test="remaining independent CoAT validation IDs; seed 20261223, 3000 per class",
        ),
    )
    source, frames = read_source(raw, baseline)
    old, old_confirmation = restore_prior(baseline, frames)
    initial = pd.read_parquet(first / "private_population.parquet")
    latest = pd.read_parquet(expanded / "private_population.parquet")
    previous = pd.concat([old, old_confirmation, initial, latest], ignore_index=True)
    test = clean_exact(frames["validation"])
    test = test[~test.id.isin(previous.id) & ~test.fingerprint.isin(previous.fingerprint)]
    test = test.groupby("label", group_keys=False).sample(n=3000, random_state=SEED)
    excluded = overlapping(test, previous.drop_duplicates("id").text)
    test["split"], test["message_id"] = "confirmation", "coat-" + test.id.astype(str)
    test.to_parquet(out / "private_population.parquet", index=False)
    audit = json.loads((expanded / "holdout_audit.json").read_text())
    write(
        out / "holdout_audit.json",
        dict(
            rule="Jaccard >= .8 on normalized word 5-shingles",
            validation_excluded=audit["validation_excluded"],
            confirmation_excluded=sorted(int(i) for i in excluded),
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
            n_test_candidates=len(test),
            prior_coat_test_ids_excluded=True,
        ),
    )
    previous_model, prior_cfg = load_model(expanded)
    earlier, earlier_cfg = load_model(first)
    val = latest[latest.split.eq("validation") & ~latest.id.isin(audit["validation_excluded"])]
    x = transform(val, previous_model["word_model"], previous_model["profiles"])
    if not np.array_equal(previous_model["profiles"][0], earlier["profiles"][0]):
        raise ValueError("Mismatched character profiles")
    y = val.label.to_numpy()
    base = float(roc_auc_score(y, stack_margin(previous_model, x)))
    trials = [dict(name="equal_margin", auc=base)]
    winner = dict(previous_model)
    mix = dict(previous_model, earlier_char_stack=earlier["char_stack"])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, lengths in (("linear_mix", False), ("length_mix", True)):
        inputs = mix_inputs(mix, x, lengths)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1))
        margin = cross_val_predict(model, inputs, y, cv=cv, method="decision_function")
        auc = float(roc_auc_score(y, margin))
        trials.append(dict(name=name, auc=auc))
        if auc > base:
            base = auc
            winner = dict(
                mix,
                meta=model.fit(inputs, y),
                mix_lengths=lengths,
                platt_coef=1.0,
                platt_intercept=0.0,
            )
    selected = max(trials, key=lambda item: item["auc"])
    path = out / "model.joblib"
    joblib.dump(winner, path, compress=3)
    write(
        out / "model.json",
        dict(
            model_version=prior_cfg["model_version"],
            model_sha256=digest(path),
            component_sha256=[prior_cfg["model_sha256"], earlier_cfg["model_sha256"]],
        ),
    )
    write(
        out / "release_selection.json",
        dict(
            selected=selected["name"],
            validation_n=len(val),
            trial_results=trials,
            audit_sha256=digest(out / "holdout_audit.json"),
            new_test_scores_used=False,
        ),
    )
    print(trials, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/runs/ru-style-stack-mixed"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/coat"))
    parser.add_argument("--baseline", type=Path, default=Path("data/runs/ru-word-char-expanded"))
    parser.add_argument("--first", type=Path, default=Path("data/runs/ru-style-stack-release"))
    parser.add_argument("--expanded", type=Path, default=Path("data/runs/ru-style-stack-expanded"))
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        run(args.raw, args.baseline, args.first, args.expanded, args.out)
