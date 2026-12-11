"""Choose between already fitted RU recipes on audited validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from dw1.models.ru_detector import digest
from dw1.models.ru_style import stack_margin
from scripts.train_ru_detector import write
from scripts.train_ru_style import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--char", type=Path, default=Path("data/runs/ru-style-stack"))
    parser.add_argument("--words", type=Path, default=Path("data/runs/ru-style-stack-words"))
    parser.add_argument("--out", type=Path, default=Path("data/runs/ru-style-stack-release"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "release_selection.json").exists():
        raise ValueError("A release has already been selected in this directory")
    raw = args.char / "private_population.parquet"
    audit_path = args.char / "holdout_audit.json"
    if digest(raw) != digest(args.words / raw.name) or digest(audit_path) != digest(
        args.words / audit_path.name
    ):
        raise ValueError("Candidates have different prepared populations")
    audit = json.loads(audit_path.read_text())
    rows = pd.read_parquet(raw)
    val = rows[rows.split.eq("validation") & ~rows.id.isin(audit["validation_excluded"])]
    candidates = []
    with threadpool_limits(limits=3):
        for name, run in (("char", args.char), ("char_word", args.words)):
            manifest = json.loads((run / "model.json").read_text())
            model = run / "model.joblib"
            if digest(model) != manifest["model_sha256"]:
                raise ValueError("Candidate model receipt mismatch")
            bundle = joblib.load(model)
            lineage = json.loads((run / "selection.json").read_text())
            candidates.append((name, bundle, manifest, lineage))
        _, char, char_manifest, _ = candidates[0]
        _, word, word_manifest, _ = candidates[1]
        if not np.array_equal(char["profiles"][0], word["profiles"][0]):
            raise ValueError("The recipes have different character profiles")
        blended = dict(word, char_stack=char["stack"])
        candidates.append(
            (
                "equal_stack_average",
                blended,
                {
                    "model_version": word_manifest["model_version"],
                    "model_sha256": [char_manifest["model_sha256"], word_manifest["model_sha256"]],
                },
                {"recipe": "average of uncalibrated margins"},
            )
        )
        x = transform(val, word["word_model"], word["profiles"])
        scores = []
        best = None
        best_auc = -1.0
        for name, bundle, manifest, lineage in candidates:
            margin = stack_margin(bundle, x[:, : bundle["stack"].n_features_in_])
            auc = float(roc_auc_score(val.label, margin))
            scores.append(dict(name=name, auc=auc, earlier_selection=lineage))
            print(name, auc, flush=True)
            if auc > best_auc:
                best = (name, bundle, margin, manifest)
                best_auc = auc
        if best is None:
            raise RuntimeError("No validation scores")
        name, bundle, margin, manifest = best
        calibration = LogisticRegression().fit(np.asarray(margin)[:, None], val.label)
        if calibration.coef_[0, 0] <= 0:
            raise ValueError("Calibration has the wrong direction")
        bundle["platt_coef"] = float(calibration.coef_[0, 0])
        bundle["platt_intercept"] = float(calibration.intercept_[0])
        path = args.out / "model.joblib"
        joblib.dump(bundle, path, compress=3)
    write(
        args.out / "model.json",
        dict(
            model_version=manifest["model_version"],
            model_sha256=digest(path),
            candidate_model_sha256=manifest["model_sha256"],
        ),
    )
    write(
        args.out / "release_selection.json",
        dict(
            rule="maximum AUC on identical audited validation, ties by order (char, char_word, equal_stack_average)",
            selected=name,
            validation_n=len(val),
            trial_results=scores,
            audit_sha256=digest(audit_path),
            prior_development_metrics_seen=True,
            final_confirmation_scores_used=False,
        ),
    )
    write(args.out / "holdout_audit.json", audit)
    write(args.out / "source.json", json.loads((args.char / "source.json").read_text()))
    rows.to_parquet(args.out / "private_population.parquet", index=False)


if __name__ == "__main__":
    main()
