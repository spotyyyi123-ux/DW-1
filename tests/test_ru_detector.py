"""Настоящий ONNX-движок на искусственной модели; сеть и большие веса не нужны."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402
from tokenizers.pre_tokenizers import Whitespace  # noqa: E402

from dw1.extractors.body_text import BodyTextExtractor  # noqa: E402
from dw1.models.fusion import fuse  # noqa: E402
from dw1.models.ru_detector import (  # noqa: E402
    FILES,
    REPO,
    REVISION,
    RussianDetector,
    is_russian,
    ru_signal,
    sha256,
)

# Константные logits [0, 1]; это фикстура, а не результаты научного эксперимента.
ONNX = (
    "CAk6rgEKOBIGbG9naXRzIghDb25zdGFudCokCgV2YWx1ZSoYCAEIAhABIggAAAAAAACAP0IGdmFsdWVz"
    "oAEEEgl0ZXN0LW9ubHlaIwoJaW5wdXRfaWRzEhYKFAgHEhAKAggBCgoSCHNlcXVlbmNlWigKDmF0dGVu"
    "dGlvbl9tYXNrEhYKFAgHEhAKAggBCgoSCHNlcXVlbmNlYhgKBmxvZ2l0cxIOCgwIARIICgIIAQoCCAJCBAoAEBE="
)
TEXT = "Совершенно новый русский текст проверяется локально без подключения к интернету."


@pytest.fixture
def model_dir(tmp_path):
    path = tmp_path / "Русская модель с пробелами"
    path.mkdir()
    (path / "model.onnx").write_bytes(base64.b64decode(ONNX))
    tokenizer = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    cfg = dict(labels=["human", "ai"], max_length=512, max_chars=98304,
               output="logits", pad_id=0,
               normalize=[dict(pattern=r"\s+", replacement=" ")])
    (path / "inference.json").write_text(json.dumps(cfg), encoding="utf-8")
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "README.md").write_text("Искусственная тестовая модель", encoding="utf-8")
    manifest = dict(repo=REPO, revision=REVISION,
                    sha256={name: sha256(path / name) for name in FILES})
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_cpu_inference_on_unseen_text_and_unicode_path(model_dir):
    model = RussianDetector(model_dir)
    assert model.session.get_providers() == ["CPUExecutionProvider"]
    assert model.normalize("  раз\n\t два ") == "раз два"
    assert np.isclose(model.predict([TEXT])[0], 1 / (1 + np.exp(-1)))
    assert model.signal(TEXT)["evidence"][0]["signal"] == "ru_detector"
    assert model.signal("An English message should use the existing English detector") is None


def test_bad_hash_rejected(model_dir):
    (model_dir / "model.onnx").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Повреждён"):
        RussianDetector(model_dir)


def test_calibration_bound_to_weights(model_dir):
    cfg = dict(model_sha256="wrong", coefficient=0.5, intercept=0, source="fixture")
    (model_dir / "calibration.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="калибровка"):
        RussianDetector(model_dir)
    cfg["model_sha256"] = sha256(model_dir / "model.onnx")
    (model_dir / "calibration.json").write_text(json.dumps(cfg), encoding="utf-8")
    result = RussianDetector(model_dir).signal(TEXT)
    value = result["evidence"][0]["value"]
    assert value["calibrated"] is True
    assert np.isclose(value["p_ai"], 1 / (1 + np.exp(-0.5)))


def test_optional_ru_does_not_change_intent(model_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("DW1_RU_MODEL_DIR", str(tmp_path / "missing"))
    baseline = BodyTextExtractor().extract({"body_text": {"text": TEXT}})
    monkeypatch.setenv("DW1_RU_MODEL_DIR", str(model_dir))
    actual = BodyTextExtractor().extract({"body_text": {"text": TEXT}})
    assert actual["intent"] == baseline["intent"]
    fused = fuse({"body_text": actual})
    assert fused["ai_provenance"]["components"]["model"] == "ru-onnx"
    assert np.isclose(fused["ai_provenance"]["components"]["ai"], 0.7311)


def test_broken_optional_model_falls_back(model_dir, monkeypatch):
    (model_dir / "model.onnx").write_bytes(b"corrupted")
    monkeypatch.setenv("DW1_RU_MODEL_DIR", str(model_dir))
    assert ru_signal(TEXT) is None


def test_russian_filter():
    assert is_russian(TEXT)
    assert not is_russian("Привет!")
    assert not is_russian("English text without Cyrillic characters")


def test_adapted_weights_keep_separate_provenance(model_dir):
    training = model_dir / "training.json"
    training.write_text('{"synthetic_fixture": true}', encoding="utf-8")
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(variant="coat-adapted", training_sha256=sha256(training))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    actual = RussianDetector(model_dir).signal(TEXT)
    assert actual["model_version"].startswith("ru-frida-coat-adapted@")
    training.write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="манифест дообучения"):
        RussianDetector(model_dir)


def test_cli_handles_non_utf8_windows_console(model_dir, tmp_path):
    text = tmp_path / "input.txt"
    text.write_text("An English text for the unsupported language response.", encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    result = subprocess.run([sys.executable, "-m", "dw1.models.ru_detector",
                             "--model-dir", str(model_dir), "--text-file", str(text)],
                            capture_output=True, check=True, env=env)
    actual = json.loads(result.stdout.decode("utf-8"))
    assert actual["label"] == "unknown"
    assert actual["reason"] == "нужен русский текст"
