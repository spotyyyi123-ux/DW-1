"""Larger public CoAT CPU experiment, validation-only selection and calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_sprint6_ru import bootstrap, metrics  # noqa: E402
from prepare_w1 import clean_exact, fingerprint, remove_near_leaks  # noqa: E402

from dw1.models.ru_detector import VERSION, digest, vectorizer  # noqa: E402

SEED = 20261211
CANDIDATES = ("linear_0.01", "linear_0.1", "linear_1", "nb_0.1", "nb_1")


def write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def prepare(raw, out):
    expected = dict(
        train="6a4df1b6fd9aeebb29157d731ab3bfe697b4a6fe68a9115e93fbd0263f52ab2d",
        validation="369844cd5ee46ffabbdf0bbbc1617ac89a298b637dd2d87bd4663aa0f6a3a506",
    )
    chunks = []
    hashes = {}
    for official in ("train", "validation"):
        path = raw / "binary" / f"{official}-00000-of-00001.parquet"
        hashes[official] = digest(path)
        if hashes[official] != expected[official]:
            raise ValueError("Frozen CoAT source hash mismatch")
        frame = clean_exact(pd.read_parquet(path))
        if set(frame.label) != {0, 1}:
            raise ValueError("Only labeled binary CoAT can be used")
        frame["message_id"] = "coat-" + frame.id.astype(str)
        frame["group_id"] = frame.fingerprint
        if official == "train":
            frame["split"] = frame.fingerprint.map(
                lambda s: "validation" if int(s[:8], 16) % 10 == 0 else "train"
            )
            for split, n in (("train", 6000), ("validation", 1000)):
                chunks.append(
                    frame[frame.split == split]
                    .groupby("label", group_keys=False)
                    .sample(n=n, random_state=SEED)
                )
        else:
            frame["split"] = "test"
            chunks.append(
                frame.groupby("label", group_keys=False).sample(n=1000, random_state=SEED)
            )
    data = pd.concat(chunks, ignore_index=True)
    # Remove conflicting labels and normalized duplicates globally, keeping earlier splits.
    conflict = data.groupby("fingerprint").label.nunique()
    data = data[~data.fingerprint.isin(conflict[conflict > 1].index)].drop_duplicates("fingerprint")
    print("Checking near duplicates", len(data), flush=True)
    data, removed = remove_near_leaks(data.reset_index(drop=True))
    if data.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("Grouped split leakage")
    data["text_sha256"] = data.text.map(lambda s: fingerprint(s))
    data["language"] = "ru"
    data.to_parquet(out / "private_population.parquet", index=False)
    manifest = data.drop(columns=["text", "fingerprint", "id"])
    manifest.to_parquet(out / "population.parquet", index=False)
    write(
        out / "source.json",
        dict(
            dataset="RussianNLP/coat",
            license="Apache-2.0",
            revision="a2698e9e441144d39bedbc1d5812bb6351102d06",
            raw_sha256=hashes,
            near_cross_split_removed=removed,
            seed=SEED,
            counts=data.groupby(["split", "label"])
            .size()
            .rename("n")
            .reset_index()
            .to_dict("records"),
            limitations=[
                "CoAT source-pair IDs unknown; approximate near-duplicate filtering can miss matches",
                "Known public benchmark, not real RU mail; old sprint test differs",
            ],
        ),
    )
    return data


def choose(x, frame):
    if set(frame.split) != {"train", "validation"}:
        raise ValueError("Selection requires train/validation only")
    tr = frame.split.eq("train").to_numpy()
    val = ~tr
    trials: list[dict] = []
    models = []
    for name in CANDIDATES:
        kind, c = name.split("_")
        ratio = None
        values = x
        if kind == "nb":
            positive = np.asarray(x[tr & frame.label.eq(1).to_numpy()].sum(axis=0)).ravel() + 1
            negative = np.asarray(x[tr & frame.label.eq(0).to_numpy()].sum(axis=0)).ravel() + 1
            ratio = np.log((positive / positive.sum()) / (negative / negative.sum()))
            values = x.multiply(ratio).tocsr()
        model = LinearSVC(C=float(c), dual="auto", random_state=SEED, max_iter=5000).fit(
            values[tr], frame.label.to_numpy()[tr]
        )
        score = float(
            roc_auc_score(frame.label.to_numpy()[val], model.decision_function(values[val]))
        )
        model.ru_ratio_ = ratio
        trials.append(dict(candidate=name, validation_auc=score))
        models.append(model)
        print("Validation", c, score, flush=True)
    selected = max(range(len(trials)), key=lambda i: trials[i]["validation_auc"])
    return models[selected], trials, selected


def evaluate(out):
    receipt = json.loads((out / "model.json").read_text())
    path = out / "predictions.parquet"
    if receipt["predictions_sha256"] != digest(path):
        raise ValueError("Predictions receipt mismatch")
    frame = pd.read_parquet(path)
    if (
        frame.duplicated(["message_id", "method"]).any()
        or not np.isfinite(frame.p_ai).all()
        or not frame.p_ai.between(0, 1).all()
    ):
        raise ValueError("Invalid probabilities or duplicate predictions")
    test = frame[frame.split == "test"]
    baseline = test[test.method == "word_baseline"].sort_values("message_id").reset_index(drop=True)
    result = {}
    for name in ("word_baseline", "word_char"):
        sub = test[test.method == name].sort_values("message_id").reset_index(drop=True)
        if not sub[["message_id", "label", "group_id"]].equals(
            baseline[["message_id", "label", "group_id"]]
        ):
            raise ValueError("Methods must share the identical test")
        result[name] = {
            **metrics(sub.label.to_numpy(), sub.p_ai.to_numpy()),
            "ci95": bootstrap(sub, sub.p_ai.to_numpy(), baseline.p_ai.to_numpy(), 1000),
        }
    summary = dict(
        status="measured",
        target_auc=0.8,
        target_met=result["word_char"]["roc_auc"] >= 0.8,
        n_test=len(baseline),
        metrics=result,
        predictions_sha256=digest(path),
        scope="Public CoAT; different split/population from Sprint6. No direct improvement claim vs old 0.661; no RU email validation",
    )
    write(out / "metrics.json", summary)
    return summary


def expand(raw, out, previous):
    frozen = pd.read_parquet(previous / "private_population.parquet")
    path = raw / "binary/train-00000-of-00001.parquet"
    old_source = json.loads((previous / "source.json").read_text())
    if digest(path) != old_source["raw_sha256"]["train"]:
        raise ValueError("Frozen training source changed")
    pool = clean_exact(pd.read_parquet(path))
    pool = pool[~pool.fingerprint.isin(frozen.fingerprint)]
    pool = pool[pool.fingerprint.map(lambda s: int(s[:8], 16) % 10 != 0)]
    pool = (
        pool.groupby("label", group_keys=False)
        .sample(n=18000, random_state=SEED + 7)
        .reset_index(drop=True)
    )
    holdout = frozen[frozen.split != "train"].copy()
    holdout["split"] = "train"
    pool["split"] = "validation"
    filtered, removed = remove_near_leaks(pd.concat([holdout, pool], ignore_index=True))
    added = filtered[filtered.split == "validation"].copy()
    added["split"] = "train"
    added["message_id"] = "coat-" + added.id.astype(str)
    added["group_id"] = added.fingerprint
    added["text_sha256"] = added.fingerprint
    added["language"] = "ru"
    data = pd.concat([frozen, added], ignore_index=True)
    assert not data.fingerprint.duplicated().any()
    data.to_parquet(out / "private_population.parquet", index=False)
    data.drop(columns=["text", "fingerprint", "id"]).to_parquet(
        out / "population.parquet", index=False
    )
    write(
        out / "source.json",
        dict(
            old_source,
            expansion_seed=SEED + 7,
            expanded_from_population_sha256=digest(previous / "population.parquet"),
            extra_near_removed=removed,
            counts=data.groupby(["split", "label"])
            .size()
            .rename("n")
            .reset_index()
            .to_dict("records"),
        ),
    )
    print("Expanded training only", len(data), flush=True)
    return data


def run(raw, out, previous=None):
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        seed=SEED,
        candidates=CANDIDATES,
        selection="max raw validation AUC, ties first",
        calibration="positive Platt on validation only",
        threshold=0.5,
        train_per_class=24000 if previous else 6000,
        pilot_test_already_observed=bool(previous),
        val_per_class=1000,
        test_per_class=1000,
        features="word1-2 max40k + char3-5 max80k; min_df3; sublinear; float32",
        test="official labeled validation; official hidden-label test excluded",
    )
    if (out / "protocol.json").exists():
        raise ValueError("Use a new run directory; do not overwrite a frozen experiment")
    write(out / "protocol.json", protocol)
    data = expand(raw, out, previous) if previous else prepare(raw, out)
    dev = data[data.split != "test"].reset_index(drop=True)
    tr = dev.split.eq("train").to_numpy()
    val = ~tr
    print("Vectorizing training texts", flush=True)
    features = vectorizer()
    features.fit(dev.text[tr])
    x = features.transform(dev.text)
    classifier, trials, index = choose(x, dev)
    write(out / "selection.json", dict(trials=trials, chosen=index))
    ratio = classifier.ru_ratio_
    raw_margin = classifier.decision_function(x if ratio is None else x.multiply(ratio).tocsr())
    platt = LogisticRegression().fit(raw_margin[val, None], dev.label.to_numpy()[val])
    if platt.coef_[0, 0] <= 0:
        raise ValueError("Calibration reverses direction; stop before test")
    bundle = dict(
        vectorizer=features,
        classifier=classifier,
        ratio=ratio,
        platt_coef=float(platt.coef_[0, 0]),
        platt_intercept=float(platt.intercept_[0]),
    )
    joblib.dump(bundle, out / "model.joblib", compress=3)
    receipt = dict(
        model_version=VERSION,
        model_sha256=digest(out / "model.joblib"),
        protocol=protocol,
        training_script_sha256=digest(Path(__file__)),
    )
    write(out / "model.json", receipt)
    basevec = vectorizer(False)
    xb = basevec.fit_transform(dev.text[tr])
    base = LinearSVC(C=1, dual="auto", random_state=SEED, max_iter=5000).fit(
        xb, dev.label.to_numpy()[tr]
    )
    bm = base.decision_function(basevec.transform(dev.text[val]))
    bp = LogisticRegression().fit(bm[:, None], dev.label.to_numpy()[val])
    # All choices and both calibration fits are frozen before accessing test texts.
    print("Frozen models; predicting test", flush=True)
    records = []
    for name, vec, model, coef, intercept in [
        ("word_char", features, classifier, bundle["platt_coef"], bundle["platt_intercept"]),
        ("word_baseline", basevec, base, float(bp.coef_[0, 0]), float(bp.intercept_[0])),
    ]:
        values = vec.transform(data.text)
        if name == "word_char" and ratio is not None:
            values = values.multiply(ratio).tocsr()
        margins = model.decision_function(values)
        frame = data.drop(columns=["text", "fingerprint", "id"]).copy()
        frame["method"] = name
        frame["raw_margin"] = margins
        frame["p_ai"] = expit(margins * coef + intercept)
        records.append(frame)
    pd.concat(records).to_parquet(out / "predictions.parquet", index=False)
    receipt["predictions_sha256"] = digest(out / "predictions.parquet")
    write(out / "model.json", receipt)
    return evaluate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/coat")
    ap.add_argument("--out", type=Path, default=ROOT / "data/runs/ru-word-char")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--expand-from", type=Path)
    args = ap.parse_args()
    with threadpool_limits(limits=2):
        result = evaluate(args.out) if args.evaluate else run(args.raw, args.out, args.expand_from)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
