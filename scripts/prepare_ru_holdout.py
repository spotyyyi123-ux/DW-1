"""Отбирает RU LLMTrace из исходных valid/test с контролем тем и точных повторов."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dw1.models.llm_detectors import text_hash
from dw1.models.ru_detector import sha256, utf8_console


def prepare(raw: Path, out: Path):
    topics = set()
    texts = set()
    source_hashes = {}
    with (raw / "train.jsonl").open(encoding="utf-8") as src:
        for line in src:
            r = json.loads(line)
            if r["lang"] == "ru":
                topics.add(r["topic_id"])
                texts.add(text_hash(r["text"]))
    parts, overlaps = [], {}
    for original, split, cap in [("valid", "validation", 500), ("test", "test", 1000)]:
        rows, rejected = [], 0
        source_hashes[original] = sha256(raw / f"{original}.jsonl")
        with (raw / f"{original}.jsonl").open(encoding="utf-8") as src:
            for number, line in enumerate(src):
                r = json.loads(line)
                if r["lang"] != "ru" or len(r["text"].strip()) < 30:
                    continue
                digest = text_hash(r["text"])
                if r["topic_id"] in topics or digest in texts:
                    rejected += 1
                    continue
                rows.append(dict(message_id=f"llmtrace-{original}-{number}",
                                 text_sha256=digest, group_id=r["topic_id"], text=r["text"],
                                 label={"human": 0, "ai": 1}[r["label"]], split=split,
                                 source="llmtrace", language="ru", domain=r["data_type"],
                                 generator=r.get("model")))
        frame = pd.DataFrame(rows).drop_duplicates("text_sha256")
        # Один вариант каждой темы исключает псевдоувеличение размера теста.
        frame = frame.sample(frac=1, random_state=20261211).drop_duplicates("group_id")
        frame = frame.groupby("label", group_keys=False).sample(n=cap, random_state=20261211)
        parts.append(frame)
        overlaps[split] = rejected
        topics.update(frame.group_id)
        texts.update(frame.text_sha256)
    result = pd.concat(parts, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "llmtrace_holdout.parquet"
    result.to_parquet(target, index=False)
    manifest = dict(dataset="iitolstykh/LLMTrace_classification", license="Apache-2.0",
                    seed=20261211, source_sha256=source_hashes, sha256=sha256(target),
                    excluded_overlaps_with_train_or_calibration=overlaps,
                    counts=result.groupby(["split", "label"]).size().rename("n")
                    .reset_index().to_dict("records"),
                    note="Исходный test; корпус знаком автору готовой модели, это репликация.")
    (out / "llmtrace_holdout.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/runs/ru-v5"))
    args = parser.parse_args()
    prepare(args.raw, args.out)


if __name__ == "__main__":
    main()
