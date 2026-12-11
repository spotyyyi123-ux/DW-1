"""Fit a character profile and style stack on disjoint public CoAT partitions."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from dw1.models.ru_detector import digest  # noqa: E402
from dw1.models.ru_style import feature_rows, fit_profiles  # noqa: E402
from scripts.prepare_w1 import clean_exact, fingerprint  # noqa: E402
from scripts.train_ru_detector import write  # noqa: E402

SEED = 20261221
VERSION = "ru-style-stack-v2"


def read_source(raw, baseline):
    source = json.loads((baseline / "source.json").read_text())
    frames = {}
    for split in ("train", "validation"):
        path = raw / f"binary/{split}-00000-of-00001.parquet"
        if digest(path) != source["raw_sha256"][split]:
            raise ValueError("Pinned CoAT input changed")
        frames[split] = pd.read_parquet(path)
    return source, frames


def restore_prior(baseline, frames):
    catalog = pd.concat(frames.values(), ignore_index=True)
    catalog["message_id"] = "coat-" + catalog.id.astype(str)
    prior = []
    for name in ("population.parquet", "confirmation_population.parquet"):
        manifest = pd.read_parquet(baseline / name)
        matched = manifest.merge(catalog, on=["message_id", "label"], validate="one_to_one")
        if len(matched) != len(manifest):
            raise ValueError("Baseline IDs or labels do not match frozen CoAT")
        matched["fingerprint"] = matched.text.map(fingerprint)
        if not matched["fingerprint"].equals(matched["group_id"]):
            raise ValueError("Baseline text fingerprints do not match frozen CoAT")
        prior.append(
            matched[
                ["id", "text", "label", "fingerprint", *(["split"] if "split" in matched else [])]
            ]
        )
    return tuple(prior)


def prepare(raw, baseline, out):
    source, frames = read_source(raw, baseline)
    known, old_confirmation = restore_prior(baseline, frames)
    prior = pd.concat([known, old_confirmation], ignore_index=True)
    extra = clean_exact(frames["train"])
    extra = extra[~extra.fingerprint.isin(prior.fingerprint) & ~extra.id.isin(prior.id)]
    extra = extra[extra.fingerprint.map(lambda s: int(s[:8], 16) % 10 != 0)]
    extra = extra.groupby("label", group_keys=False).sample(n=21000, random_state=SEED)
    extra["split"] = np.where(extra.groupby("label").cumcount() < 5000, "profile", "stack")
    dev_holdout = known[known.split == "validation"].copy()
    fresh = clean_exact(frames["validation"])
    fresh = fresh[~fresh.fingerprint.isin(prior.fingerprint) & ~fresh.id.isin(prior.id)]
    fresh = fresh.groupby("label", group_keys=False).sample(n=2500, random_state=SEED)
    fresh["split"] = "confirmation"
    # Preserve the fixed test candidate list for the overlap audit before scoring.
    reference = known[known.split == "train"].assign(split="profile")
    stack = pd.concat([reference, extra, dev_holdout, fresh], ignore_index=True)
    if stack.fingerprint.duplicated().any() or stack.id.duplicated().any():
        raise ValueError("Repeated IDs or normalized text")
    stack["message_id"] = "coat-" + stack.id.astype(str)
    stack.to_parquet(out / "private_population.parquet", index=False)
    write(
        out / "source.json",
        dict(
            dataset="RussianNLP/coat",
            license="Apache-2.0",
            revision=source["revision"],
            raw_sha256=source["raw_sha256"],
            seed=SEED,
            baseline_model_sha256=digest(baseline / "model.joblib"),
            population_counts=stack.groupby("split").size().to_dict(),
            prior_confirmation_excluded=True,
        ),
    )
    print("Fixed splits", stack.groupby("split").size().to_dict(), flush=True)
    return stack


def transform(frame, word, profiles):
    blocks = []
    for i in range(0, len(frame), 512):
        blocks.append(feature_rows(frame.text.iloc[i : i + 512], word, profiles))
        if i % 5120 == 0:
            print("Style features", i, "/", len(frame), flush=True)
    return np.concatenate(blocks)


def train(baseline, out, *, enhanced=False):
    out.mkdir(parents=True, exist_ok=True)
    run = pd.read_parquet(out / "private_population.parquet")
    audit = json.loads((out / "holdout_audit.json").read_text())
    excluded = audit["validation_excluded"]
    run = run[~(run.split.eq("validation") & run.id.isin(excluded))]
    protocol = dict(
        candidates=[[15, 0.10, 300], [31, 0.08, 400], [63, 0.07, 430]],
        selection="validation AUC, ties first",
        target_auc=0.90,
        class_profiles="smoothed character frequencies from profile split only",
        word_profiles=enhanced,
        validation_near_duplicates_excluded=excluded,
        stack_fit="disjoint stack split",
        calibration="Platt on validation only",
    )
    write(out / "protocol.json", protocol)
    prior_cfg = json.loads((baseline / "model.json").read_text())
    if prior_cfg["model_sha256"] != digest(baseline / "model.joblib"):
        raise ValueError("Baseline hash mismatch")
    word = joblib.load(baseline / "model.joblib")
    ref = run[run.split == "profile"]
    profiles = fit_profiles(ref.text, ref.label, word_profiles=enhanced)
    dev = run[run.split.isin(["stack", "validation"])]
    x = transform(dev, word, profiles)
    val = dev.split.eq("validation").to_numpy()
    y = dev.label.to_numpy()
    trials = []
    best = None
    best_auc = -1.0
    for leaves, rate, rounds in protocol["candidates"]:
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            learning_rate=rate,
            max_iter=rounds,
            l2_regularization=1,
            early_stopping=False,
            random_state=SEED,
        ).fit(x[~val], y[~val])
        auc = float(roc_auc_score(y[val], model.decision_function(x[val])))
        trials.append(dict(leaves=leaves, rate=rate, rounds=rounds, validation_auc=auc))
        print("Validation", trials[-1], flush=True)
        if auc > best_auc:
            best, best_auc = model, auc
    if best is None:
        raise RuntimeError("No validation candidate")
    scores = best.decision_function(x[val])
    calibration = LogisticRegression().fit(scores[:, None], y[val])
    if calibration.coef_[0, 0] <= 0:
        raise ValueError("Invalid calibration direction")
    write(
        out / "selection.json",
        dict(
            trials=trials,
            chosen=max(trials, key=lambda t: t["validation_auc"]),
            baseline_auc=float(roc_auc_score(y[val], x[val, 0])),
        ),
    )
    bundle = dict(
        word_model=word,
        profiles=profiles,
        stack=best,
        use_lexical=True,
        platt_coef=float(calibration.coef_[0, 0]),
        platt_intercept=float(calibration.intercept_[0]),
    )
    joblib.dump(bundle, out / "model.joblib", compress=3)
    write(
        out / "model.json", dict(model_version=VERSION, model_sha256=digest(out / "model.joblib"))
    )
    del x, bundle, profiles
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/runs/ru-style-stack")
    parser.add_argument("--baseline", type=Path, default=ROOT / "data/runs/ru-word-char-expanded")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/coat")
    parser.add_argument("--enhanced", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        args.out.mkdir(parents=True, exist_ok=True)
        prepare(args.raw, args.baseline, args.out)
        return
    with threadpool_limits(limits=3):
        train(args.baseline, args.out, enhanced=args.enhanced)


if __name__ == "__main__":
    main()
