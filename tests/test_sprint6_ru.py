"""Не допускаем подмены данных и использования меток test при обучении RU v4."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_sprint6_ru import align, run


def fixture(root):
    rows = []
    for split in ["train", "validation", "test"]:
        for label in [0, 1]:
            for i in range(16):
                text = f"{'робот алгоритм' if label else 'человек рассказ'} {split} образец {i}"
                key = f"{split}-{label}-{i}"
                rows.append(dict(text=text, message_id=key, group_id=key,
                                 text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                 language="ru", dataset="coat", split=split, label=label,
                                 criterion=float(label + i / 100), n_tokens=64,
                                 truncated=False, model_version="synthetic-test-only"))
    frame = pd.DataFrame(rows)
    frame.to_json(root / "benchmark.jsonl", orient="records", lines=True, force_ascii=False)
    frame.drop(columns="text").to_parquet(root / "qwen_scores.parquet", index=False)
    return frame


def test_no_test_label_leakage(tmp_path):
    fixture(tmp_path)
    run(tmp_path, repeats=5)
    before = pd.read_parquet(tmp_path / "predictions.parquet").p_ai.to_numpy()
    config = json.loads((tmp_path / "calibration.json").read_text())
    frame = pd.read_json(tmp_path / "benchmark.jsonl", lines=True)
    frame.loc[frame.split == "test", "label"] = 1 - frame.loc[frame.split == "test", "label"]
    frame.to_json(tmp_path / "benchmark.jsonl", orient="records", lines=True, force_ascii=False)
    frame.drop(columns="text").to_parquet(tmp_path / "qwen_scores.parquet", index=False)
    run(tmp_path, repeats=5)
    after = pd.read_parquet(tmp_path / "predictions.parquet").p_ai.to_numpy()
    assert np.array_equal(before, after)
    # Хэш экспорта меняется из-за тестовых меток, но сам калибратор — нет.
    updated = json.loads((tmp_path / "calibration.json").read_text())
    assert config["languages"] == updated["languages"]


def test_mismatched_labels_rejected(tmp_path):
    frame = fixture(tmp_path)
    scores = frame.drop(columns="text").copy()
    scores.loc[0, "label"] = 1
    with pytest.raises(AssertionError):
        align(frame, scores)


def test_external_embeddings_align_by_hash_not_position(tmp_path):
    frame = fixture(tmp_path)
    # Только искусственная фикстура; не результат запуска RuBERT.
    features = np.random.default_rng(42).normal(size=(len(frame), 8)).astype("float32")
    path = tmp_path / "rubert_embeddings.npz"
    np.savez_compressed(path, embeddings=features[::-1],
                        text_sha256=np.array(frame.text_sha256, dtype="U64")[::-1])
    manifest = {"status": "completed", "model": "cointegrated/rubert-tiny2",
                "revision": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
                "input_sha256": hashlib.sha256(
                    (tmp_path / "benchmark.jsonl").read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    result = run(tmp_path, with_rubert=True, repeats=5)
    assert result["primary"] == "ensemble_rubert_tfidf_qwen"
    first = pd.read_parquet(tmp_path / "predictions.parquet").p_ai.to_numpy()
    np.savez_compressed(path, embeddings=features,
                        text_sha256=np.array(frame.text_sha256, dtype="U64"))
    manifest["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    run(tmp_path, with_rubert=True, repeats=5)
    second = pd.read_parquet(tmp_path / "predictions.parquet").p_ai.to_numpy()
    assert np.array_equal(first, second)
