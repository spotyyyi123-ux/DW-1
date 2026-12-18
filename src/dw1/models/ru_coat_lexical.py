"""Lexical likelihood and classifier features for Russian provenance."""
from __future__ import annotations

import re
from itertools import chain
from typing import Any

import numpy as np

TOKEN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]", re.UNICODE)
ENDINGS = re.compile(
    r"(?<=[а-яё]{3})(?:иями|ями|ами|ыми|ими|ого|ему|ому|ее|ие|ые|ое|ая|яя|"
    r"ов|ев|ам|ям|ах|ях|ей|ой|ую|юю|ом|ем|ий|ый|а|я|ы|и|у|е|о)$"
)
FUNCTION = frozenset((
    "и в не на я что он с как а то все она так его но да ты к у же вы за бы по только ее мне "
    "было вот от меня еще нет о из ему теперь когда даже ну ли если уже или ни быть был него "
    "чтобы их там где есть надо будут для мы вас во они об себя чем до тут при это того лишь "
    "хотя этот"
).split())
QUANTILES = [0.1, 0.3, 0.5, 0.7, 0.9]


def lexical_tokens(text: str) -> list[str]:
    return ["<num>" if token.isdecimal() else token for token in TOKEN.findall(text[:6000].lower())]


def word_terms(text: str) -> list[str]:
    tokens = ["<start>", *lexical_tokens(text), "<end>"]
    stems = [ENDINGS.sub("", token) for token in tokens]
    return list(chain(
        tokens,
        ("w:" + " ".join(pair) for pair in zip(tokens, tokens[1:], strict=False)),
        ("s:" + " ".join(pair) for pair in zip(stems, stems[2:], strict=False)),
        ("t:" + " ".join(triple) for triple in zip(stems, stems[1:], stems[2:], strict=False)),
    ))


def shape_terms(text: str) -> list[str]:
    shapes = []
    for token in lexical_tokens(text):
        if token in FUNCTION or len(token) < 3 or token == "<num>":
            shapes.append(token)
        else:
            shapes.append("-" + token[-2:])
    padded = ["<start>", *shapes, "<end>"]
    return list(chain.from_iterable(
        (str(order) + ":" + " ".join(padded[i:i + order])
         for i in range(len(padded) - order + 1))
        for order in (2, 3, 4)
    ))


def lexical_features(models: list[dict[str, Any]], texts: list[str]) -> np.ndarray:
    parts = []
    for model in models:
        counts = model["vectorizer"].transform([text[:6000] for text in texts]).tocsr()
        sparse = model["tfidf"].transform(counts)
        weighted = sparse.multiply(model["ratio"]).tocsr()
        profile = np.zeros((len(texts), 2 + len(QUANTILES)))
        for i in range(len(texts)):
            start, end = counts.indptr[i:i + 2]
            indices = counts.indices[start:end]
            if indices.size:
                weights = model["occurrence_ratio"][indices]
                profile[i, :2] = weights.mean(), weights.std()
                profile[i, 2:] = np.quantile(weights, QUANTILES)
        parts.append(np.column_stack((
            model["linear"].decision_function(sparse),
            model["nb"].decision_function(weighted),
            profile,
        )))
    return np.column_stack(parts)
