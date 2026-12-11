"""Фиксированный словесно-символьный baseline на расширенном CoAT, без выбора по test."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evaluate_ru_v5 import summarize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from threadpoolctl import threadpool_limits

from dw1.models.ru_detector import RussianDetector, sha256


def main():
    root = Path("data/runs/ru-v5")
    frame = pd.read_parquet(root / "coat_fresh.parquet")
    normalizer = RussianDetector(Path("data/models/ru-v5"))
    texts = frame.text.map(normalizer.normalize)
    model = make_pipeline(FeatureUnion([
        ("words", TfidfVectorizer(max_features=40000, ngram_range=(1, 2), min_df=3,
                                  sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                  max_features=100000, min_df=3, sublinear_tf=True)),
    ]), LogisticRegression(C=2.0, solver="liblinear", max_iter=1000, random_state=20261211))
    train = frame.split == "train"
    model.fit(texts[train], frame.label[train])
    p = model.predict_proba(texts)[:, 1]
    predictions = frame.drop(columns="text").assign(p_ai=p)
    predictions.to_parquet(root / "linear_predictions.parquet", index=False)
    joblib.dump(model, root / "linear_model.joblib")
    result = dict(model="word-char-tfidf-lr-C2", seed=20261211,
                   input_sha256=sha256(root / "coat_fresh.parquet"),
                   normalization_sha256=sha256(Path("data/models/ru-v5/inference.json")),
                   metrics={split: summarize(frame.label[frame.split == split],
                            np.asarray(p)[frame.split == split])
                            for split in ["train", "validation", "test"]})
    (root / "linear_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
