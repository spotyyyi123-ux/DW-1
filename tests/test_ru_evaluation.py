"""Кэш прогнозов не должен подменять тексты, метки или разбиение проверки."""
import numpy as np
import pandas as pd
import pytest

from dw1.models.llm_detectors import text_hash
from scripts.evaluate_ru_v5 import score


class ModelFixture:
    manifest = {"sha256": {"model.onnx": "synthetic-fixture-only"}}

    def __init__(self):
        self.calls = 0

    def predict(self, texts):
        self.calls += 1
        return np.full(len(texts), 0.5)


def frame_fixture():
    text = ["Первый искусственный текст для проверки кэша.",
            "Второй искусственный текст для проверки кэша."]
    return pd.DataFrame(dict(text=text, text_sha256=list(map(text_hash, text)),
                             group_id=["first", "second"], split=["validation", "test"],
                             label=[0, 1]))


def test_cache_keeps_current_labels_and_never_exports_text(tmp_path):
    frame = frame_fixture()
    model = ModelFixture()
    path = tmp_path / "scores.parquet"
    score(model, frame, path)
    score(model, frame, path)
    assert model.calls == 1
    frame["label"] = [1, 0]
    actual = score(model, frame, path)
    assert model.calls == 2
    assert actual.label.tolist() == [1, 0]
    assert "text" not in pd.read_parquet(path)


def test_cache_rejects_changed_text_with_stale_hash(tmp_path):
    frame = frame_fixture()
    model = ModelFixture()
    path = tmp_path / "scores.parquet"
    score(model, frame, path)
    frame.loc[0, "text"] = "Подменённое содержимое"
    with pytest.raises(ValueError, match="SHA-256"):
        score(model, frame, path)
