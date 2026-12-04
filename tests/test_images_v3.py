from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.special import expit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dw1.models.image_detector import VERSION, ImageDetector, sha256
from scripts.images_v2 import ATTACKS
from scripts.images_v3 import AUGMENTATIONS, evaluate, export_model, select_model


def test_test_split_cannot_enter_candidate_selection():
    frame = pd.DataFrame(dict(split=["train", "validation", "test"]))
    with pytest.raises(ValueError, match="train and validation only"):
        select_model(np.ones((3, 592)), frame)


def test_rbf_npz_runtime_replays_sklearn_margin(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 592))
    model = make_pipeline(StandardScaler(), SVC(C=1)).fit(x, np.tile([0, 1], 10))

    class Calibration:
        coef_ = np.array([[0.7]])
        intercept_ = np.array([-0.2])

    class Encoder:
        def __init__(self, *args):
            pass

        def features(self, image):
            return x[0]

    monkeypatch.setattr("dw1.models.image_detector.ImageEncoder", Encoder)
    kind = export_model(model, Calibration(), tmp_path)
    path = tmp_path / "model.npz"
    (tmp_path / "model.json").write_text(
        json.dumps(
            dict(
                feature_version=VERSION,
                model_sha256=sha256(path),
                encoder_sha256="fixture",
                classifier_kind=kind,
                training_version="test-only",
            )
        )
    )
    signal = ImageDetector(path, tmp_path / "unused").predict(Image.new("RGB", (32, 32)))
    expected = expit(model.decision_function(x[:1])[0] * 0.7 - 0.2)
    assert signal["p_ai"] == pytest.approx(expected, abs=1e-12)
    assert signal["intent"] == "unknown"
    assert signal["training_version"] == "test-only"


def test_augmented_originals_keep_their_split():
    from scripts.images_v2 import distort

    image = Image.new("RGB", (32, 32))
    transformed = {name: distort(image, name) for name in AUGMENTATIONS}
    assert transformed["resize25"].size == (8, 8)
    assert transformed["crop80"].size == (26, 26)
    assert transformed["clean"].size == (32, 32)


def test_evaluation_requires_identical_test_population_and_receipts(tmp_path):
    rows = [
        dict(
            image_id=f"image-{label}",
            attack=attack,
            original_sha256=f"file-{label}",
            pixel_sha256=f"pixels-{label}",
            label=label,
            split="test",
            p_ai=0.1 if label == 0 else 0.9,
        )
        for attack in ATTACKS
        for label in (0, 1)
    ]
    frame = pd.DataFrame(rows)
    baseline, predictions = tmp_path / "baseline.parquet", tmp_path / "predictions.parquet"
    frame.to_parquet(baseline, index=False)
    frame.to_parquet(predictions, index=False)

    def receipt():
        (tmp_path / "model.json").write_text(
            json.dumps(
                dict(
                    predictions_sha256=sha256(predictions),
                    baseline_sha256=sha256(baseline),
                    selected="fixture",
                )
            )
        )

    receipt()
    assert evaluate(predictions, baseline, tmp_path)["target_met"]
    frame.loc[0, "label"] = 1
    frame.to_parquet(predictions, index=False)
    with pytest.raises(ValueError, match="receipt mismatch"):
        evaluate(predictions, baseline, tmp_path)
    receipt()
    with pytest.raises(ValueError, match="identical test IDs"):
        evaluate(predictions, baseline, tmp_path)
