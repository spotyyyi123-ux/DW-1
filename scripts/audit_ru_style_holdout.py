"""Freeze confirmation eligibility using an exact word-shingle overlap audit."""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from scripts.train_ru_detector import write
from scripts.train_ru_style import read_source, restore_prior

WORDS = re.compile(r"\w+")
DIGITS = re.compile(r"\d+")


def shingles(text):
    words = WORDS.findall(DIGITS.sub("0", text.casefold()))
    return {
        hashlib.blake2b(" ".join(phrase).encode(), digest_size=12).digest()
        for phrase in zip(words, words[1:], words[2:], words[3:], words[4:], strict=False)
    }


def prefix(grams):
    return sorted(grams)[: len(grams) - math.ceil(0.8 * len(grams)) + 1]


def overlapping(holdouts, training):
    # With one shared ordering, any two sets of Jaccard >= .8 share a prefix element.
    records = {row.id: shingles(row.text) for row in holdouts.itertuples(index=False)}
    index = defaultdict(set)
    for key, grams in records.items():
        for gram in prefix(grams):
            index[gram].add(key)
    duplicates = set()
    for source in training:
        grams = shingles(source)
        candidates: set[int] = set()
        for gram in prefix(grams):
            candidates.update(index.get(gram, ()))
        for key in candidates - duplicates:
            other = records[key]
            if 5 * len(grams & other) >= 4 * len(grams | other):
                duplicates.add(key)
    return duplicates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/runs/ru-style-stack"))
    parser.add_argument("--baseline", type=Path, default=Path("data/runs/ru-word-char-expanded"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/coat"))
    args = parser.parse_args()
    run = pd.read_parquet(args.run / "private_population.parquet")
    _, frames = read_source(args.raw, args.baseline)
    prior, confirmation = restore_prior(args.baseline, frames)
    val = run[run.split == "validation"]
    test = run[run.split == "confirmation"]
    dev = run[run.split.isin(["profile", "stack"])]
    duplicates = overlapping(pd.concat([val, test]), dev.text)
    seen_test = overlapping(
        test, pd.concat([val.text, prior[prior.split == "test"].text, confirmation.text])
    )
    write(
        args.run / "holdout_audit.json",
        dict(
            rule="Jaccard >= .8 on 5 normalized word shingles with deterministic exact prefix search",
            validation_excluded=sorted(int(i) for i in duplicates & set(val.id)),
            confirmation_excluded=sorted(int(i) for i in (duplicates | seen_test) & set(test.id)),
        ),
    )


if __name__ == "__main__":
    main()
