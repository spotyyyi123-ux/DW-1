"""Собирает models.json для атак v2: веса моделей + полные хэши обучающих текстов.

Восстанавливает обучающие подмножества ровно так, как их строят
scripts/train_multi_gen.py (prov, multi-gen) и scripts/train_intent_model.py (intent):
данные → shuffle(SEED=42) → первые 80% = train.

Выход: data/runs/sprint6/attack_models/{models.json, prov_model.joblib, intent_model.joblib}
Формат models.json — docs/examples/attacks-v2-models.example.json,
политика хэшей — exact-utf8+body-lower-whitespace-v1.

Запуск: python scripts/build_models_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_intent_model  # noqa: E402
import train_multi_gen  # noqa: E402

OUT = ROOT / "data" / "runs" / "sprint6" / "attack_models"
POLICY = "exact-utf8+body-lower-whitespace-v1"


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_hash(text: str) -> str:
    return digest_bytes(text.encode("utf-8"))


def normalized_hash(text: str) -> str:
    return text_hash(" ".join(text.lower().split()))


def train_split(texts: list[str], seed: int = 42) -> list[str]:
    rng = np.random.RandomState(seed)
    idx = np.arange(len(texts))
    rng.shuffle(idx)
    return [texts[i] for i in idx[: int(len(idx) * 0.8)]]


def provenance_training() -> list[str]:
    banned = train_multi_gen._bench_hashes()
    e_texts, _ = train_multi_gen._emails(banned)
    h_texts, _ = train_multi_gen._hc3()
    c_texts, _ = train_multi_gen._coat()
    texts = e_texts + h_texts + c_texts
    return train_split(texts, train_multi_gen.SEED)


def intent_training() -> list[str]:
    texts, _ = train_intent_model._load()
    return train_split(texts, train_intent_model.SEED)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    import joblib

    prov_texts = provenance_training()
    intent_texts = intent_training()
    print(f"prov train: {len(prov_texts)}; intent train: {len(intent_texts)}", flush=True)

    prov_src = ROOT / "data" / "runs" / "sprint2" / "prov_model.joblib"
    intent_src = ROOT / "data" / "runs" / "sprint2" / "intent_model.joblib"
    prov_dst = OUT / "prov_model.joblib"
    intent_dst = OUT / "intent_model.joblib"
    for src, dst in ((prov_src, prov_dst), (intent_src, intent_dst)):
        dst.write_bytes(src.read_bytes())

    config = {
        "schema_version": 1,
        "training_hashes_complete": True,
        "training_hash_policy": POLICY,
        "attested_by": "Сергей (тимлид, владелец моделей)",
        "attested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": {
            "provenance": {
                "path": "prov_model.joblib",
                "sha256": digest_bytes(prov_dst.read_bytes()),
                "version": "tfidf-svd64-histgb-w1-v1-multi",
                "training_text_sha256": [text_hash(t) for t in prov_texts],
                "training_body_normalized_sha256": [normalized_hash(t) for t in prov_texts],
                "training_provenance": "emails (seven-phishing + enron + LLMGen) + HC3-EN + CoAT-RU; 80% train split, seed=42",
            },
            "intent": {
                "path": "intent_model.joblib",
                "sha256": digest_bytes(intent_dst.read_bytes()),
                "version": "tfidf-svd64-histgb-w1-v1-intent",
                "training_text_sha256": [text_hash(t) for t in intent_texts],
                "training_body_normalized_sha256": [normalized_hash(t) for t in intent_texts],
                "training_provenance": "seven-phishing spam + enron ham/spam, 80% train split, seed=42",
            },
        },
    }
    (OUT / "models.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"models.json: {OUT / 'models.json'} ({len(prov_texts)} + {len(intent_texts)} hashes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
