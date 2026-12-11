"""Evaluate saved paired RU predictions or score a frozen confirmation holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from dw1.models.ru_detector import digest
from dw1.models.ru_style import feature_rows, stack_margin
from scripts.evaluate_sprint6_ru import bootstrap, metrics
from scripts.train_ru_detector import write


def evaluate(run):
    path = run / "predictions.parquet"
    receipt = json.loads((run / "predictions.receipt.json").read_text())
    if receipt["predictions_sha256"] != digest(path):
        raise ValueError("Prediction hash mismatch")
    if receipt["audit_sha256"] != digest(run / "holdout_audit.json"):
        raise ValueError("Holdout audit hash mismatch")
    frame = pd.read_parquet(path)
    required = {"message_id", "group_id", "label", "prior_p_ai", "p_ai"}
    if not required <= set(frame) or set(frame) - required - {"reference_p_ai"}:
        raise ValueError("Unexpected predictions schema")
    if frame.empty or frame.message_id.duplicated().any() or set(frame.label) != {0, 1}:
        raise ValueError("Invalid test population")
    for key in set(frame) - {"message_id", "group_id", "label"}:
        if not frame[key].between(0, 1).all():
            raise ValueError("Invalid prediction")
    y = frame.label.to_numpy()
    prior = frame.prior_p_ai.to_numpy()
    current = frame.p_ai.to_numpy()
    new_metrics = metrics(y, current)
    result = dict(
        dataset="CoAT public labeled validation remainder",
        n=len(frame),
        target_auc=0.9,
        target_met=new_metrics["roc_auc"] >= 0.9,
        baseline=metrics(y, prior),
        candidate=new_metrics,
        ci95=bootstrap(frame, current, prior, 1000),
        predictions_sha256=digest(path),
        model_sha256=receipt["model_sha256"],
        scope="New held-out texts in CoAT; no evaluation on real RU email",
    )
    if "reference_p_ai" in frame:
        reference = frame.reference_p_ai.to_numpy()
        result["earlier_stack"] = metrics(y, reference)
        result["paired_auc_delta_vs_earlier_stack_ci95"] = bootstrap(
            frame, current, reference, 1000
        )["paired_auc_delta"]
    write(run / "metrics.json", result)
    return result


def score(run, reference_path=None):
    cfg = json.loads((run / "model.json").read_text())
    path = run / "model.joblib"
    if digest(path) != cfg["model_sha256"]:
        raise ValueError("Model hash mismatch")
    selection = json.loads((run / "release_selection.json").read_text())
    if selection["audit_sha256"] != digest(run / "holdout_audit.json"):
        raise ValueError("Selection and confirmation must use the same audit")
    bundle = joblib.load(path)
    reference = None
    if reference_path is not None:
        reference_cfg = json.loads(reference_path.with_suffix(".json").read_text())
        if digest(reference_path) != reference_cfg["model_sha256"]:
            raise ValueError("Reference model hash mismatch")
        reference = joblib.load(reference_path)
        if any(
            not np.array_equal(a, b)
            for a, b in zip(bundle["profiles"], reference["profiles"], strict=True)
        ):
            raise ValueError("Earlier stack must share the same profiles")
    audit = json.loads((run / "holdout_audit.json").read_text())
    frame = pd.read_parquet(run / "private_population.parquet")
    frame = frame[(frame.split == "confirmation") & ~frame.id.isin(audit["confirmation_excluded"])]
    current, old, historical = [], [], []
    word = bundle["word_model"]
    for i in range(0, len(frame), 512):
        features = feature_rows(frame.text.iloc[i : i + 512], word, bundle["profiles"])
        margin = stack_margin(bundle, features)
        current.extend(expit(bundle["platt_coef"] * margin + bundle["platt_intercept"]))
        old.extend(expit(word["platt_coef"] * features[:, 0] + word["platt_intercept"]))
        if reference is not None:
            scores = stack_margin(reference, features)
            historical.extend(
                expit(reference["platt_coef"] * scores + reference["platt_intercept"])
            )
    result = frame[["message_id", "fingerprint", "label"]].rename(
        columns={"fingerprint": "group_id"}
    )
    result = result.assign(prior_p_ai=np.asarray(old), p_ai=np.asarray(current))
    if reference is not None:
        result = result.assign(reference_p_ai=np.asarray(historical))
    out = run / "predictions.parquet"
    result.to_parquet(out, index=False)
    write(
        run / "predictions.receipt.json",
        dict(
            predictions_sha256=digest(out),
            model_sha256=cfg["model_sha256"],
            audit_sha256=digest(run / "holdout_audit.json"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/runs/ru-style-stack-expanded"))
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        if args.score:
            score(args.run, args.reference)
        print(json.dumps(evaluate(args.run), indent=2))


if __name__ == "__main__":
    main()
