"""One fixed confirmation sample, selected before final model is chosen."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_sprint6_ru import bootstrap, metrics  # noqa: E402
from prepare_w1 import clean_exact, remove_near_leaks  # noqa: E402

from dw1.models.ru_detector import RUDetector, digest  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument(
        "--evaluate", action="store_true", help="Recompute metrics from public saved predictions"
    )
    a = p.parse_args()
    run = a.run
    if a.prepare:
        known = pd.read_parquet(run / "private_population.parquet")
        source = ROOT / "data/raw/coat/binary/validation-00000-of-00001.parquet"
        cfg = json.loads((run / "source.json").read_text())
        if digest(source) != cfg["raw_sha256"]["validation"]:
            raise ValueError("Frozen source mismatch")
        pool = clean_exact(pd.read_parquet(source))
        pool = pool[~pool.fingerprint.isin(known.fingerprint)]
        pool = pool[~pool.id.isin(known.id)]
        pool = pool.groupby("label", group_keys=False).sample(n=1000, random_state=20261218)
        known = known.copy()
        known["split"] = "train"
        pool["split"] = "test"
        safe, removed = remove_near_leaks(pd.concat([known, pool], ignore_index=True))
        frame = safe[safe.split == "test"].copy()
        frame["message_id"] = "coat-" + frame.id.astype(str)
        frame["group_id"] = frame.fingerprint
        frame.to_parquet(run / "private_confirmation.parquet", index=False)
        frame[["message_id", "group_id", "label"]].to_parquet(
            run / "confirmation_population.parquet", index=False
        )
        (run / "confirmation_source.json").write_text(
            json.dumps(
                dict(
                    seed=20261218,
                    near_removed=removed,
                    n=len(frame),
                    known_population_sha256=digest(run / "population.parquet"),
                    population_sha256=digest(run / "confirmation_population.parquet"),
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print("Confirmation prepared", len(frame), flush=True)
        return
    if a.evaluate:
        previous = json.loads((run / "confirmation_metrics.json").read_text())
        path = run / "confirmation_predictions.parquet"
        if digest(path) != previous["predictions_sha256"]:
            raise ValueError("Confirmation receipt mismatch")
        frame = pd.read_parquet(path)
        if (
            frame.message_id.duplicated().any()
            or not np.isfinite(frame.p_ai).all()
            or not frame.p_ai.between(0, 1).all()
        ):
            raise ValueError("Invalid confirmation predictions")
        recomputed = metrics(frame.label.to_numpy(), frame.p_ai.to_numpy())
        for key, value in recomputed.items():
            if not np.isclose(value, previous[key]):
                raise ValueError("Confirmation metrics mismatch")
        intervals = bootstrap(frame, frame.p_ai.to_numpy(), frame.p_ai.to_numpy(), 1000)
        for key, bounds in intervals.items():
            if not np.allclose(bounds, previous["ci95"][key]):
                raise ValueError("Confirmation bootstrap mismatch")
        print(json.dumps(previous, indent=2))
        return
    detector = RUDetector(run / "model.joblib")
    frame = pd.read_parquet(run / "private_confirmation.parquet")
    x = detector.model["vectorizer"].transform(frame.text)
    if detector.model.get("ratio") is not None:
        x = x.multiply(detector.model["ratio"]).tocsr()
    margin = detector.model["classifier"].decision_function(x)
    probability = expit(margin * detector.model["platt_coef"] + detector.model["platt_intercept"])
    frame = frame[["message_id", "group_id", "label"]].assign(p_ai=probability)
    frame.to_parquet(run / "confirmation_predictions.parquet", index=False)
    result = dict(
        n=len(frame),
        target_auc=0.8,
        **metrics(frame.label.to_numpy(), probability),
        ci95=bootstrap(frame, probability, probability, 1000),
        model_sha256=digest(run / "model.joblib"),
        predictions_sha256=digest(run / "confirmation_predictions.parquet"),
        scope="Previously unscored CoAT texts; same dataset/domains/generators, not RU emails or out-of-domain evidence",
    )
    result["target_met"] = result["roc_auc"] >= 0.8
    (run / "confirmation_metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
