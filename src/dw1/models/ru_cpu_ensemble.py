"""Opt-in Russian text provenance inference from a locally trained CPU bundle."""
from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from dw1.models.ru_detector import RussianDetector, is_russian, sha256
from dw1.models.ru_frida_embeddings import FridaEmbeddings

VERSION = "ru-cpu-coat-stack-v1"
EXPANDED_VERSION = "ru-cpu-coat-stack-v2"
EMBEDDING_VERSION = "ru-cpu-coat-stack-v3"
PROFILE_VERSION = "ru-cpu-coat-stack-v4"
LEXICAL_VERSION = "ru-cpu-coat-stack-v5"
EMBEDDING_VERSIONS = {EMBEDDING_VERSION, PROFILE_VERSION, LEXICAL_VERSION}
ENSEMBLE_VERSIONS = frozenset({VERSION, EXPANDED_VERSION, *EMBEDDING_VERSIONS})
MAX_CHARS = 6000
WORDS = re.compile(r"[^\W\d_]+")
SENTENCES = re.compile(r"[.!?…]+")
PUNCTUATION = ("—", "–", "-", "«", '"', "(", ":", ";", ",", "!", "?", "…", "\n")
log = logging.getLogger(__name__)


def style(text: str) -> list[float]:
    words = WORDS.findall(text)
    tokens = [word.casefold() for word in words]
    sizes = [len(word) for word in words] or [0]
    sentences = [len(WORDS.findall(part)) for part in SENTENCES.split(text) if part.strip()]
    length = max(1, len(text))
    count = max(1, len(words))
    return [
        float(np.log1p(length)), float(np.log1p(len(words))),
        float(np.mean(sizes)), float(np.std(sizes)), max(sizes),
        float(np.mean(sentences or [0])), float(np.std(sentences or [0])),
        len(set(tokens)) / count,
        len(set(pairwise(tokens))) / count,
        sum(word.isupper() for word in words) / count,
        sum(char.isdigit() for char in text) / length,
        sum(char.isspace() for char in text) / length,
        sum(char.isascii() for char in text) / length,
        *(text.count(mark) / length for mark in PUNCTUATION),
    ]


def component_scores(lexical: Any, stylometry: Any, texts: list[str]) -> np.ndarray:
    limited = [text[:MAX_CHARS] for text in texts]
    return np.column_stack((
        lexical.predict_proba(limited)[:, 1],
        stylometry.predict_proba([style(text) for text in limited])[:, 1],
    ))


@lru_cache(maxsize=2)
def _load(
    artifact_dir: Path, onnx_dir: Path, artifact_stamp: int, onnx_stamp: int,
) -> tuple[dict, RussianDetector | FridaEmbeddings, str]:
    import joblib
    import sklearn

    receipt = json.loads((artifact_dir / "ensemble.manifest.json").read_text(encoding="utf-8"))
    weights = artifact_dir / "ensemble.joblib"
    version = receipt["version"]
    if (version not in ENSEMBLE_VERSIONS
            or receipt["sklearn"] != sklearn.__version__
            or receipt["sha256"] != sha256(weights)):
        raise ValueError("Incompatible or damaged RU ensemble bundle")
    if version in EMBEDDING_VERSIONS:
        detector: RussianDetector | FridaEmbeddings = FridaEmbeddings(onnx_dir)
    else:
        detector = RussianDetector(onnx_dir)
    if receipt["mini_frida"] != detector.manifest:
        raise ValueError("RU ensemble requires the Mini-FRIDA files used at training")
    # Load only artifacts created by the local evaluator or a trusted owner.
    bundle = joblib.load(weights)
    classifiers: tuple[str, ...] = ("word_char", "style") if version == VERSION else (
        "lexical", "nbsvm", "stylometry",
    )
    if version in EMBEDDING_VERSIONS:
        classifiers += ("embedding_linear", "embedding_tree")
    if version == PROFILE_VERSION:
        classifiers += ("profile_model",)
    if version == LEXICAL_VERSION:
        classifiers += ("lexical_stack",)
    for key in (*classifiers, "stack"):
        if list(bundle[key].classes_) != [0, 1]:
            raise ValueError("Invalid RU ensemble classes")
    return bundle, detector, version


def ru_cpu_signal(text: str) -> dict | None:
    artifact_dir = os.environ.get("DW1_RU_ENSEMBLE_DIR")
    onnx_dir = os.environ.get("DW1_RU_MODEL_DIR")
    if not artifact_dir or not onnx_dir or not is_russian(text):
        return None
    artifact, onnx = Path(artifact_dir), Path(onnx_dir)
    try:
        bundle, detector, version = _load(
            artifact, onnx, (artifact / "ensemble.manifest.json").stat().st_mtime_ns,
            (onnx / "manifest.json").stat().st_mtime_ns,
        )
        if version != VERSION:
            from dw1.models.ru_coat_features import (
                FEATURES,
                expanded_components,
                expanded_style,
                profile_matrix,
            )

            columns = bundle["columns"]
            names = FEATURES
            components = expanded_components(bundle, [text])
            if isinstance(detector, FridaEmbeddings):
                hidden, p_frida = detector.features([text])
                components = np.column_stack((
                    components, p_frida,
                    bundle["embedding_linear"].predict_proba(hidden)[:, 1],
                    bundle["embedding_tree"].booster_.predict(hidden),
                ))
                names = [*FEATURES, "embedding_linear", "embedding_tree"]
            else:
                components = np.column_stack((components, detector.predict([text])))
            if version == LEXICAL_VERSION:
                from dw1.models.ru_coat_lexical import lexical_features

                terms = lexical_features(bundle["extra_lexical"], [text])
                features = np.column_stack((components, terms))
                if bundle["lexical_style"]:
                    features = np.column_stack((features, [expanded_style(text)]))
            elif version == PROFILE_VERSION:
                profiles = profile_matrix(bundle["profiles"], [text])
                features = np.column_stack((components, [np.log1p(len(text))], profiles))
            else:
                features = components[:, [names.index(name) for name in columns]]
        else:
            if not isinstance(detector, RussianDetector):
                raise ValueError("Invalid RU v1 feature encoder")
            lexical = component_scores(bundle["word_char"], bundle["style"], [text])
            features = np.column_stack((lexical, detector.predict([text])))
        classifier_key = {
            PROFILE_VERSION: "profile_model",
            LEXICAL_VERSION: "lexical_stack",
        }.get(version, "stack")
        classifier = bundle[classifier_key]
        p_ai = float(classifier.predict_proba(features)[0, 1])
        if not 0 <= p_ai <= 1:
            raise ValueError("Invalid RU ensemble probability")
    except Exception as exc:
        log.warning("RU ensemble unavailable: %s", exc)
        return None
    return {
        "label": "ai_generated" if p_ai >= 0.5 else "human",
        "confidence": max(p_ai, 1 - p_ai),
        "model_version": version,
        "evidence": [{
            "signal": "ru_cpu_ensemble",
            "value": {
                "p_ai": p_ai, "language": "ru", "calibration_scope": "CoAT only",
                "model_version": version,
                "evaluation_scope": "general_ru_text_not_validated_on_emails",
            },
            "weight": 1.0,
        }],
    }
