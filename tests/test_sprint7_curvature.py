import importlib
from pathlib import Path

import numpy as np
import pandas as pd


def test_curvature_changes_only_provenance_and_single_class_auc_is_undefined(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    benchmark = importlib.import_module("evaluate_sprint7_curvature")
    frame = pd.DataFrame({
        "message_id": [f"email-{i}" for i in range(8)],
        "text_sha256": [str(i) for i in range(8)],
        "split": ["train"] * 4 + ["validation"] * 2 + ["test"] * 2,
        "source": ["fixture"] * 8,
        "label": [0, 0, 1, 1, 0, 1, 0, 1],
        "y_intent": [1] * 8,
        "criterion": [-2, -1, 1, 2, -1, 1, -2, 2],
    })
    frozen_intent = np.linspace(0.1, 0.9, len(frame))
    predictions = benchmark.predict(frame, np.full(len(frame), 0.5), frozen_intent)
    np.testing.assert_array_equal(predictions.intent_full, predictions.intent_no_curvature)
    np.testing.assert_array_equal(predictions.intent_full, frozen_intent)
    result = benchmark.summarize(predictions)["test"]
    assert result["provenance"]["full"]["roc_auc"] == 1
    assert result["provenance"]["no_curvature"]["roc_auc"] == 0.5
    assert result["intent"]["full"]["roc_auc"] is None
    assert result["intent"]["full"] == result["intent"]["no_curvature"]
