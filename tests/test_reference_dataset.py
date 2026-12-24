"""Проверка целостности перенесённого датасета DW1 v1 (публичная часть)."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reference" / "doctorweb1_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_dataset_hashes_match_manifest():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        assert _sha(DATA / name) == expected, name


def test_dataset_splits_and_labels():
    counts = {}
    for split in ("train", "val", "test"):
        rows = [
            json.loads(line)
            for line in (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        counts[split] = len(rows)
        assert rows and {r["split"] for r in rows} == {split}
        assert {r["label_name"] for r in rows} <= {"human", "ai", "mixed"}
    assert counts == {"train": 9189, "val": 1886, "test": 1903}


def test_mixed_test_has_valid_char_intervals():
    rows = [
        json.loads(line)
        for line in (DATA / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mixed = [r for r in rows if r["label_name"] == "mixed"]
    assert mixed, "mixed-примеры должны быть"
    for row in mixed:
        intervals = row["ai_char_intervals"]
        assert intervals, row["id"]
        for start, end in intervals:
            assert 0 <= start < end <= len(row["text"])
