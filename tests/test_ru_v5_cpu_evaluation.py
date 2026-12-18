import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dw1.extractors import body_text
from dw1.models import fusion
from dw1.models.ru_coat_surprisal import OUTPUT_SIZE, describe_logits
from dw1.models.ru_cpu_ensemble import (
    EMBEDDING_VERSION,
    EXPANDED_VERSION,
    LEXICAL_VERSION,
    PROFILE_VERSION,
)


def test_ru_candidate_selection_uses_validation_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    benchmark = importlib.import_module("evaluate_ru_v5_cpu")
    frame = pd.DataFrame({
        "split": ["validation"] * 4 + ["test"] * 4,
        "label": [0, 0, 1, 1] * 2,
        "word": [0.1, 0.9, 0.4, 0.6, 0.1, 0.2, 0.8, 0.9],
        "word_char": [0.1, 0.2, 0.8, 0.9, 0.9, 0.8, 0.2, 0.1],
        "style": [0.5] * 8,
        "mini_frida": [0.5] * 8,
    })

    result = benchmark.evaluate(frame)

    assert result["selected_on_validation"] == "word_char"
    assert result["methods"]["word"]["test_auc"] == 1
    assert result["methods"]["word_char"]["test_auc"] == 0
    assert result["target_met"] is False


def test_ru_cpu_ensemble_is_opt_in_and_preserves_intent(monkeypatch):
    extractor = body_text.BodyTextExtractor()
    text = "Это русское служебное письмо с подробным разъяснением для получателя."
    parts = {"body_text": {"text": text}}
    monkeypatch.delenv("DW1_RU_ENSEMBLE_DIR", raising=False)
    monkeypatch.setattr(body_text, "cached_llm_signal", lambda _: None)
    baseline = extractor.extract(parts)
    calls = []

    def ru_signal(value):
        calls.append(value)
        return {
            "label": "ai_generated",
            "confidence": 0.81,
            "model_version": "ru-cpu-coat-stack-v1",
            "evidence": [{
                "signal": "ru_cpu_ensemble",
                "value": {"p_ai": 0.81, "language": "ru", "calibration_scope": "CoAT only"},
                "weight": 1.0,
            }],
        }

    monkeypatch.setattr(body_text, "ru_cpu_signal", ru_signal)
    evaluated = extractor.extract(parts)
    assert calls == [text]
    assert evaluated["intent"] == baseline["intent"]
    result = fusion.fuse({"body_text": evaluated})
    assert result["intent"] == fusion.fuse({"body_text": baseline})["intent"]
    assert result["ai_provenance"]["components"]["ai"] == 0.81
    assert result["ai_provenance"]["components"]["model"] == "ru-cpu-coat-stack-v1"


@pytest.mark.parametrize("version", [
    EXPANDED_VERSION, EMBEDDING_VERSION, PROFILE_VERSION, LEXICAL_VERSION,
])
def test_expanded_model_keeps_its_own_fusion_version(version):
    signal = {
        "label": "human",
        "confidence": 0.8,
        "model_version": version,
        "evidence": [{
            "signal": "ru_cpu_ensemble",
            "value": {"p_ai": 0.2, "model_version": version, "language": "ru"},
            "weight": 1.0,
        }],
    }

    provenance = fusion.fuse({"body_text": {"ai_provenance": signal}})["ai_provenance"]

    assert provenance["components"]["model"] == version
    assert provenance["components"]["ai"] == 0.2


def test_causal_surprisal_uses_observed_token_rank():
    logits = np.array([[8.0, 0.0, -8.0], [-8.0, 8.0, 0.0]])
    plausible = describe_logits(logits, np.array([0, 1]))
    unlikely = describe_logits(logits, np.array([2, 0]))

    assert plausible.shape == (OUTPUT_SIZE,)
    assert plausible[0] < unlikely[0]
    assert plausible[-2] == 1
    assert unlikely[-2] == 0
    np.testing.assert_allclose(plausible, describe_logits(logits + 50, np.array([0, 1])))
