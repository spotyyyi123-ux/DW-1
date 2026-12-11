"""CPU RU provenance classifier; trusted local artifacts only, no intent prediction."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

VERSION = "ru-word-char-v1"
STYLE_VERSION = "ru-style-stack-v2"
log = logging.getLogger(__name__)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vectorizer(combined=True):
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True, dtype=np.float32
    )
    if not combined:
        return word
    return FeatureUnion(
        [
            ("word", word),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=80000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


class RUDetector:
    def __init__(self, path):
        path = Path(path)
        self.config = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if self.config["model_version"] not in {VERSION, STYLE_VERSION} or self.config[
            "model_sha256"
        ] != digest(path):
            raise ValueError("RU model receipt mismatch")
        # Never load an untrusted joblib: SHA detects corruption, not malicious authorship.
        self.model = joblib.load(path)

    def predict(self, text):
        letters = [c for c in text if c.isalpha()]
        if (
            len(text.strip()) < 30
            or not letters
            or sum("а" <= c.lower() <= "я" or c.lower() == "ё" for c in letters) / len(letters)
            < 0.5
        ):
            return dict(status="out_of_scope", label="unknown", intent="unknown")
        if self.config["model_version"] == STYLE_VERSION:
            from dw1.models.ru_style import stack_prediction

            score = stack_prediction(self.model, [text])[0]
        else:
            x = self.model["vectorizer"].transform([text])
            if self.model.get("ratio") is not None:
                x = x.multiply(self.model["ratio"]).tocsr()
            score = self.model["classifier"].decision_function(x)[0]
        p = float(expit(score * self.model["platt_coef"] + self.model["platt_intercept"]))
        return dict(
            status="scored",
            p_ai=p,
            label="ai" if p >= 0.5 else "human",
            intent="unknown",
            model_version=self.config["model_version"],
            evaluation_scope="public_ru_coat_not_email_transfer",
        )


@lru_cache(maxsize=2)
def load_detector(path, mtime, manifest_mtime):
    return RUDetector(path)


def ru_signal(text):
    artifact = os.environ.get("DW1_RU_MODEL")
    if not artifact:
        return None
    try:
        path = Path(artifact)
        detector = load_detector(
            str(path), path.stat().st_mtime_ns, path.with_suffix(".json").stat().st_mtime_ns
        )
        found = detector.predict(text)
        if found["status"] != "scored":
            return None
        p = found["p_ai"]
        return dict(
            label="ai_generated" if p >= 0.5 else "human",
            confidence=max(p, 1 - p),
            calibrated=True,
            model_version=found["model_version"],
            evidence=[
                dict(
                    signal="ru_detector",
                    value=dict(
                        p_ai=p,
                        language="ru",
                        evaluation_scope=found["evaluation_scope"],
                        model_version=found["model_version"],
                    ),
                    weight=1.0,
                )
            ],
        )
    except Exception as exc:  # noqa: BLE001 - optional model must not disable intent extraction
        log.warning("RU model unavailable: %s", type(exc).__name__)
        return None
