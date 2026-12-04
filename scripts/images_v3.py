"""Frozen Sprint 5 split; augmented train, validation-only selection and calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from dw1.models.image_detector import VERSION, ImageEncoder, sha256  # noqa: E402
from scripts.images_v2 import ATTACKS, distort, ece  # noqa: E402

AUGMENTATIONS = ("clean", "resize25", "crop80", "resize50")
CANDIDATES = ("linear_0.1", "linear_1", "rbf_1", "rbf_10")


def write(path: Path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def select_model(x, frame):
    """Never pass test rows into this function."""
    if set(frame.split) != {"train", "validation"}:
        raise ValueError("Selection accepts train and validation only")
    train, val = frame.split == "train", frame.split == "validation"
    trials: list[dict] = []
    models = []
    for name in CANDIDATES:
        family, c = name.split("_")
        classifier = (
            LogisticRegression(C=float(c), max_iter=3000, random_state=42)
            if family == "linear"
            else SVC(C=float(c), kernel="rbf", gamma="scale")
        )
        model = make_pipeline(StandardScaler(), classifier)
        with threadpool_limits(limits=2):
            model.fit(x[train], frame.loc[train, "label"])
            margin = model.decision_function(x[val])
        scores = []
        validation = frame[val]
        for attack in AUGMENTATIONS:
            mask = validation.attack.to_numpy() == attack
            scores.append(float(roc_auc_score(validation.loc[mask, "label"], margin[mask])))
        trials.append(
            dict(
                candidate=name,
                validation_auc=dict(zip(AUGMENTATIONS, scores, strict=True)),
                selection_score=float(np.mean(scores[:3])),
            )
        )
        models.append(model)
    # One deterministic choice using clean/resize25/crop80 validation AUC only.
    chosen = max(range(len(trials)), key=lambda i: trials[i]["selection_score"])
    return models[chosen], trials, chosen


def export_model(model, platt, out):
    scale, classifier = model.steps[0][1], model.steps[1][1]
    parameters = dict(
        mean=scale.mean_,
        scale=scale.scale_,
        intercept=classifier.intercept_,
        platt_coef=platt.coef_[0],
        platt_intercept=platt.intercept_,
    )
    if isinstance(classifier, SVC):
        parameters.update(
            support_vectors=classifier.support_vectors_,
            dual_coef=classifier.dual_coef_[0],
            gamma=np.array([classifier._gamma]),
        )
    else:
        parameters["coef"] = classifier.coef_[0]
    np.savez_compressed(out / "model.npz", **parameters)
    return "rbf" if isinstance(classifier, SVC) else "linear"


def evaluate(predictions: Path, baseline: Path, out: Path):
    v3, v2 = pd.read_parquet(predictions), pd.read_parquet(baseline)
    cfg = json.loads(predictions.with_name("model.json").read_text())
    if cfg["predictions_sha256"] != sha256(predictions) or cfg["baseline_sha256"] != sha256(
        baseline
    ):
        raise ValueError("Prediction/baseline receipt mismatch")
    if v3.duplicated(["image_id", "attack"]).any():
        raise ValueError("Duplicate v3 prediction")
    if (v3.groupby("pixel_sha256").split.nunique() != 1).any():
        raise ValueError("Split leakage")
    if (
        not np.isfinite(v3.p_ai).all()
        or not v3.p_ai.between(0, 1).all()
        or not set(v3.label) <= {0, 1}
    ):
        raise ValueError("Invalid image probabilities/labels")
    test = v3[v3.split == "test"]
    old = v2[v2.split == "test"]
    keys = ["image_id", "attack", "original_sha256", "pixel_sha256", "label"]
    if test[keys].sort_values(keys).reset_index(drop=True).to_dict("records") != old[
        keys
    ].sort_values(keys).reset_index(drop=True).to_dict("records"):
        raise ValueError("v2/v3 must evaluate identical test IDs, attacks, labels and hashes")
    if set(test.attack) != set(ATTACKS):
        raise ValueError("Missing test attacks")
    rows: list[dict] = []
    for attack in ATTACKS:
        row: dict = dict(attack=attack)
        for label, frame in (("v2", old), ("v3", test)):
            sub = frame[frame.attack == attack]
            y, p = sub.label.to_numpy(), sub.p_ai.to_numpy()
            row[label] = dict(
                n=len(sub),
                auc=float(roc_auc_score(y, p)),
                f1=float(f1_score(y, p >= 0.5)),
                ece=ece(y, p),
            )
        rows.append(row)
    target = next(r for r in rows if r["attack"] == "resize25")["v3"]["auc"]
    result = dict(
        status="measured",
        target_resize25_auc=0.85,
        achieved_resize25_auc=target,
        target_met=target >= 0.85,
        predictions_sha256=sha256(predictions),
        baseline_sha256=sha256(baseline),
        selected=cfg["selected"],
        selection="Mean clean/resize25/crop80 validation AUC; no test selection",
        metrics=rows,
        scope="Same 400 CIFAKE test originals as Sprint 5; known benchmark, not new independent generalization evidence",
    )
    write(out / "metrics.json", result)
    flat = [
        dict(attack=r["attack"], **{f"{v}_{k}": n for v in ("v2", "v3") for k, n in r[v].items()})
        for r in rows
    ]
    pd.DataFrame(flat).to_csv(out / "comparison.csv", index=False)
    return result


def train(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        augmentations=AUGMENTATIONS,
        candidates=CANDIDATES,
        seed=42,
        selection="mean validation AUC on clean/resize25/crop80; tie by candidate order",
        calibration="Platt on all four validation conditions, one fixed calibrator",
        threshold=0.5,
        baseline_sha256=sha256(args.baseline),
        dataset_sha256=sha256(args.dataset),
    )
    if (out / "protocol.json").exists() and json.loads(
        (out / "protocol.json").read_text()
    ) != json.loads(json.dumps(protocol)):
        raise ValueError("Run directory contains a different experiment protocol")
    write(out / "protocol.json", protocol)
    cfg = json.loads(args.dataset.read_text())
    if cfg["license"] != "MIT" or len({r["pixel_sha256"] for r in cfg["rows"]}) != len(cfg["rows"]):
        raise ValueError("Unlicensed or duplicated image population")
    encoder_cfg = json.loads(args.encoder.with_name("model-source.json").read_text())
    encoder = ImageEncoder(args.encoder, encoder_cfg["sha256"])
    args.cache.mkdir(parents=True, exist_ok=True)

    def features(splits):
        vectors, records = [], []
        population = [r for r in cfg["rows"] if r["split"] in splits]
        for i, row in enumerate(population):
            path = args.dataset.parent / "cifake" / row["path"]
            if (
                not path.resolve().is_relative_to((args.dataset.parent / "cifake").resolve())
                or sha256(path) != row["sha256"]
            ):
                raise ValueError("Input image mismatch/path escape")
            with Image.open(path) as source:
                for attack in ATTACKS if row["split"] == "test" else AUGMENTATIONS:
                    rgb = distort(source, attack)
                    pixels = hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest()
                    key = hashlib.sha256(
                        (encoder_cfg["sha256"] + VERSION + pixels + str(rgb.size)).encode()
                    ).hexdigest()
                    cached = args.cache / (key + ".npy")
                    vector = (
                        np.load(cached, allow_pickle=False)
                        if cached.exists()
                        else encoder.features(rgb)
                    )
                    if vector.shape != (592,) or not np.isfinite(vector).all():
                        raise ValueError("Invalid cached features")
                    if not cached.exists():
                        np.save(cached, vector)
                    vectors.append(vector)
                    records.append(
                        dict(
                            image_id=row["path"],
                            original_sha256=row["sha256"],
                            pixel_sha256=row["pixel_sha256"],
                            variant_pixel_sha256=pixels,
                            split=row["split"],
                            label=row["label"],
                            attack=attack,
                        )
                    )
            if i % 100 == 0:
                print(f"Features {splits}: {i}/{len(population)}", flush=True)
        return np.asarray(vectors), pd.DataFrame(records)

    x, frame = features({"train", "validation"})
    model, trials, chosen = select_model(x, frame)
    write(out / "validation_selection.json", dict(trials=trials, chosen=chosen))
    val = frame.split == "validation"
    margins = model.decision_function(x)
    platt = LogisticRegression(random_state=42).fit(margins[val, None], frame.loc[val, "label"])
    if platt.coef_[0, 0] <= 0:
        raise ValueError("Validation calibration reversed score direction; investigate before test")
    kind = export_model(model, platt, out)
    model_cfg = dict(
        feature_version=VERSION,
        training_version="images-v3-augmented-v1",
        classifier_kind=kind,
        model_sha256=sha256(out / "model.npz"),
        encoder_sha256=encoder_cfg["sha256"],
        selected=trials[chosen]["candidate"],
        protocol=protocol,
        baseline_sha256=sha256(args.baseline),
        training_script_sha256=sha256(Path(__file__)),
    )
    # Test features and scores are accessed only after model and calibrator are frozen.
    write(out / "model.json", model_cfg)
    xt, test = features({"test"})
    for data, values in ((frame, margins), (test, model.decision_function(xt))):
        data["raw_margin"] = values
        data["p_ai"] = expit(values * platt.coef_[0, 0] + platt.intercept_[0])
        data["model_version"] = VERSION + ":" + model_cfg["model_sha256"][:12]
    all_predictions = pd.concat([frame, test], ignore_index=True)
    if (all_predictions.groupby("variant_pixel_sha256").split.nunique() > 1).any():
        raise ValueError("Augmented image pixels cross split boundary")
    all_predictions.to_parquet(out / "predictions.parquet", index=False)
    model_cfg["predictions_sha256"] = sha256(out / "predictions.parquet")
    write(out / "model.json", model_cfg)
    return evaluate(out / "predictions.parquet", args.baseline, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--encoder", type=Path)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/runs/sprint6/images/cache")
    ap.add_argument(
        "--baseline", type=Path, default=ROOT / "data/runs/sprint5/images/predictions.parquet"
    )
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data/runs/sprint6/images")
    a = ap.parse_args()
    if a.predictions:
        result = evaluate(a.predictions, a.baseline, a.out)
    elif a.dataset and a.encoder:
        result = train(a)
    else:
        ap.error("Supply --dataset + --encoder, or --predictions")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
