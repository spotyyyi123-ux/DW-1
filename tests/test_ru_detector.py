import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from dw1.models.ru_detector import VERSION, RUDetector, digest, ru_signal
from scripts.train_ru_detector import choose


def test_test_labels_forbidden_for_selection():
    with pytest.raises(ValueError, match="train/validation"):
        choose(np.zeros((3, 2)), pd.DataFrame(dict(split=["train", "validation", "test"])))


def artifact(tmp_path):
    texts = [
        "человек пишет записку другу сегодня",
        "робот создаёт автоматический ответ системе",
    ] * 5
    vec = TfidfVectorizer().fit(texts)
    model = LinearSVC(dual="auto").fit(vec.transform(texts), [0, 1] * 5)
    path = tmp_path / "model.joblib"
    joblib.dump(dict(vectorizer=vec, classifier=model, platt_coef=1.0, platt_intercept=0.0), path)
    path.with_suffix(".json").write_text(
        json.dumps(dict(model_version=VERSION, model_sha256=digest(path)))
    )
    return path


def test_new_ru_text_is_scored_and_other_languages_declined(tmp_path, monkeypatch):
    path = artifact(tmp_path)
    detector = RUDetector(path)
    found = detector.predict("Это совершенно новая записка другу, которой не было в обучении.")
    assert found["status"] == "scored"
    assert 0 <= found["p_ai"] <= 1
    assert found["intent"] == "unknown"
    assert (
        detector.predict("This long English text must not receive a Russian model score.")["label"]
        == "unknown"
    )
    assert detector.predict("Привет")["label"] == "unknown"
    monkeypatch.setenv("DW1_RU_MODEL", str(path))
    assert (
        ru_signal("Это совершенно новая записка другу, которой не было в обучении.")["evidence"][0][
            "signal"
        ]
        == "ru_detector"
    )
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="receipt"):
        RUDetector(path)


def test_ru_fusion_keeps_intent_and_probability(monkeypatch):
    from dw1.models.fusion import fuse

    monkeypatch.delenv("DW1_FUSION_CALIBRATION", raising=False)
    unknown = dict(label="unknown", confidence=0, evidence=[], model_version="fixture")
    intent = dict(label="phishing", confidence=0.7, evidence=[], model_version="fixture")
    initial = fuse({"body_text": dict(ai_provenance=unknown, intent=intent)})
    signal = dict(
        label="ai_generated",
        confidence=0.8,
        model_version=VERSION,
        evidence=[dict(signal="ru_detector", value=dict(p_ai=0.8, language="ru"), weight=1)],
    )
    result = fuse({"body_text": dict(ai_provenance=signal, intent=intent)})
    assert result["intent"] == initial["intent"]
    assert result["ai_provenance"]["components"]["ai"] == 0.8
    assert result["ai_provenance"]["components"]["model"] == "ru-word-char"
