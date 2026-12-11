"""Готовит увеличенный CoAT: train/validation и новый test из исходной validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from prepare_w1 import clean_exact, fingerprint, remove_near_leaks

from dw1.models.ru_detector import sha256, utf8_console

COAT_REVISION = "a2698e9e441144d39bedbc1d5812bb6351102d06"


def prepare(raw: Path, legacy: Path, out: Path, cap=10000):
    if version("datasketch") != "1.6.5":
        raise ValueError("Для воспроизведения LSH установите datasketch==1.6.5")
    excluded = set(json.loads(legacy.read_text(encoding="utf-8")))
    train = clean_exact(pd.read_parquet(raw / "train-00000-of-00001.parquet"))
    train = train[~train.id.isin(excluded)].copy()
    train["split"] = train.fingerprint.map(
        lambda h: "validation" if int(h[:8], 16) % 10 == 0 else "train")
    fresh = clean_exact(pd.read_parquet(raw / "validation-00000-of-00001.parquet"))
    fresh = fresh[~fresh.id.isin(excluded)].assign(split="test")
    parts = []
    for frame, split, limit in [(train, "train", cap), (train, "validation", 1000),
                              (fresh, "test", 1000)]:
        selected = frame[frame.split == split]
        parts.append(selected.groupby("label", group_keys=False).sample(
            n=limit, random_state=20261211))
    frame = clean_exact(pd.concat(parts, ignore_index=True))
    frame, removed = remove_near_leaks(frame.reset_index(drop=True))
    frame["group_id"] = frame.text.map(fingerprint)
    frame["text_sha256"] = frame.text.map(
        lambda t: hashlib.sha256(t.replace("\r\n", "\n").strip().encode()).hexdigest())
    frame["source"], frame["language"] = "coat", "ru"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "coat_fresh.parquet"
    frame.drop(columns="fingerprint").to_parquet(target, index=False)
    manifest = dict(seed=20261211, dataset="RussianNLP/coat", revision=COAT_REVISION,
                    datasketch_version=version("datasketch"),
                    license="Apache-2.0", excluded_legacy_ids=len(excluded),
                    cross_split_near_duplicates_removed=removed,
                    counts=frame.groupby(["split", "label"]).size().rename("n")
                    .reset_index().to_dict("records"), sha256=sha256(target),
                    limitations=["Исходные группы вариантов CoAT неизвестны; LSH приближённый."])
    (out / "coat_fresh.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--legacy-ids", type=Path, default=Path("reports/ru-v5/legacy_ids.json"))
    parser.add_argument("--out", type=Path, default=Path("data/runs/ru-v5"))
    parser.add_argument("--cap", type=int, default=10000)
    args = parser.parse_args()
    prepare(args.raw, args.legacy_ids, args.out, args.cap)


if __name__ == "__main__":
    main()
