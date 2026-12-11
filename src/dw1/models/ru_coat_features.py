"""Additional lexical and structural features for the CoAT CPU experiment."""
from __future__ import annotations

import re
from itertools import groupby
from typing import Any

import numpy as np

from dw1.models.ru_cpu_ensemble import MAX_CHARS, SENTENCES, WORDS, style

FEATURES = ["lexical", "nbsvm", "stylometry", "mini_frida"]

FUNCTION_WORDS = (
    "и в не на я быть что с а как это по к из у мы он они за но то или для от до "
    "так уже еще же бы ли если при только даже чтобы который можно очень более "
    "также свой между чем потому когда однако например поэтому затем итоге"
).split()
STRUCTURE = tuple(re.compile(pattern) for pattern in (
    r"\b\d{4}\b", r"\d+(?:[,.]\d+)?\s?%", r"https?://|www\.",
    r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", r"(?m)^\s*#{1,6}\s",
    r"\n\s*\n", r"\s{2,}", r"[а-яё]{10,}", r"[A-Za-z]{2,}",
    r"[.:!?…]\s*[«\"(А-ЯЁ]", r"[,:;!?][^\s\W]", r"\b[А-ЯЁ]\.",
    r"[,;:]\s*(?:а|но|и|что|как)\b", r"[!?]{2,}|\.{3,}",
))


def expanded_style(text: str) -> list[float]:
    words = WORDS.findall(text)
    folded = text.casefold()
    lowered = [word.casefold() for word in words]
    sizes = [len(word) for word in words]
    sentences = [len(WORDS.findall(part)) for part in SENTENCES.split(text) if part.strip()]
    lines = [len(line.strip()) for line in text.splitlines() if line.strip()]
    counts: dict[str, int] = {}
    for token in lowered:
        counts[token] = counts.get(token, 0) + 1
    vocabulary = list(counts.values())
    char_count = max(1, len(text))
    word_count = max(1, len(words))
    repeats = [sum(1 for _ in run) for _, run in groupby(folded)]
    return [
        *style(text),
        *(text.count(mark) / char_count for mark in '—–-«»"[]{}()/\\*#№=\t'),
        *(len(pattern.findall(text)) / char_count for pattern in STRUCTURE),
        *(counts.get(word, 0) / word_count for word in FUNCTION_WORDS),
        *(sum(n == size for n in sizes) / word_count for size in range(1, 13)),
        *np.quantile(sizes or [0], [0.1, 0.5, 0.9]).tolist(),
        *np.quantile(sentences or [0], [0.1, 0.5, 0.9, 1]).tolist(),
        *np.quantile(lines or [0], [0.25, 0.5, 0.75, 1]).tolist(),
        np.log1p(len(lines)), np.log1p(len(sentences)),
        sum(word.istitle() for word in words) / word_count,
        sum(n == 1 for n in vocabulary) / word_count,
        max(vocabulary, default=0) / word_count,
        max(repeats, default=0) / char_count,
    ]


def expanded_components(bundle: dict[str, Any], texts: list[str]) -> np.ndarray:
    limited = [text[:MAX_CHARS] for text in texts]
    vectors = bundle["vectorizer"].transform(limited)
    return np.column_stack((
        bundle["lexical"].predict_proba(vectors)[:, 1],
        bundle["nbsvm"].decision_function(vectors.multiply(bundle["ratio"]).tocsr()),
        bundle["stylometry"].predict_proba([expanded_style(text) for text in limited])[:, 1],
    ))


def profile_matrix(profiles: list, texts: list[str]) -> np.ndarray:
    features: list[np.ndarray] = []
    limited = [text[:MAX_CHARS] for text in texts]
    for vectorizer, statistics in profiles:
        counts = vectorizer.transform(limited)
        total = np.asarray(counts.sum(axis=1)).ravel().clip(1)
        occurrence = counts @ statistics / total[:, None]
        unique = np.diff(counts.indptr).clip(1)
        counts.data.fill(1)
        features.extend((occurrence, (counts @ statistics) / unique[:, None]))
    return np.column_stack(features)
