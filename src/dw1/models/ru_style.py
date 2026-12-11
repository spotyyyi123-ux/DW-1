"""Text features for a CPU provenance stack."""

from __future__ import annotations

import collections
import math
import re
import zlib

import numpy as np
from sklearn.utils import murmurhash3_32

ORDERS = (2, 3, 4, 5, 6, 8)
BUCKETS = 2**21
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE = re.compile(r"[.!?…]+(?:\s+|$)|\n+")
PUNCT = ".,;:!?…-—–«»\"'()[]/\\*#@_\n\r\t\xa0"
SHAPES = (
    r"\d+",
    r"[A-ZА-ЯЁ]{2,}",
    r"[A-Za-z]+",
    r"[А-ЯЁ][а-яё]+",
    r"\s{2,}",
    r"[!?]{2,}",
    r"\.{2,}",
    r"\s+[.,!?;:]",
    r"[.,!?;:](?=[а-яёА-ЯЁ])",
    r"https?://\S+",
    r"[^\x00-\u04ff]",
    r"(.)\1{2,}",
)
MARKERS = (
    "и в не на я что он с а как это по его из к у все за но она они мы то "
    "вы ты для же или если бы от так о который когда только еще уже нет да "
    "их было можно после там здесь более очень быть будет при тоже чтобы "
    "однако также например поэтому таким образом ё"
).split()


def _stats(values):
    if not len(values):
        return [0.0] * 7
    return [
        float(v)
        for v in (
            np.mean(values),
            np.std(values),
            np.min(values),
            np.max(values),
            *np.quantile(values, [0.1, 0.5, 0.9]),
        )
    ]


def _ngrams(ids):
    # Polynomial rolling hash, reduced to a power of two for indexing.
    poly = ids
    for order in range(2, max(ORDERS) + 1):
        poly = poly[:-1] * np.uint64(1000003) + ids[order - 1 :]
        if order in ORDERS:
            yield order, (poly & (BUCKETS - 1)).astype(np.int32)


def _chars(text):
    return np.frombuffer(("^" + text.lower() + "$").encode("utf-32-le"), dtype="<u4").astype(
        np.uint64
    )


def _words(text):
    return np.fromiter(
        (murmurhash3_32(word, positive=True) for word in WORD.findall(text.lower())),
        dtype=np.uint64,
    )


def _word_ngrams(text):
    ids = _words(text)
    yield (ids & (BUCKETS - 1)).astype(np.int32)
    pairs = ids[:-1] * np.uint64(1000003) + ids[1:]
    yield (pairs & (BUCKETS - 1)).astype(np.int32)
    triples = pairs[:-1] * np.uint64(1000003) + ids[2:]
    yield (triples & (BUCKETS - 1)).astype(np.int32)


def fit_profiles(texts, labels, *, word_profiles=False):
    counts = np.zeros((2, len(ORDERS), BUCKETS), dtype=np.uint32)
    words = np.zeros((2, 3, BUCKETS), dtype=np.uint32) if word_profiles else None
    for i, (text, label) in enumerate(zip(texts, labels, strict=True)):
        for j, (_, ids) in enumerate(_ngrams(_chars(text))):
            np.add.at(counts[label, j], ids, 1)
        if words is not None:
            for j, ids in enumerate(_word_ngrams(text)):
                np.add.at(words[label, j], ids, 1)
        if i and i % 20000 == 0:
            print("Profiles", i, flush=True)
    total = counts.sum(axis=2)
    return (counts, total) if words is None else (counts, total, words, words.sum(axis=2))


def style(text):
    words = WORD.findall(text)
    lower = [w.lower() for w in words]
    counts = collections.Counter(lower)
    n = max(1, len(words))
    size = max(1, len(text))
    sentence_lengths = [len(WORD.findall(s)) for s in SENTENCE.split(text) if s.strip()]
    word_lengths = [len(w) for w in words]
    values = [
        math.log1p(size),
        math.log1p(n),
        math.log1p(len(sentence_lengths)),
        len(counts) / n,
        sum(v == 1 for v in counts.values()) / n,
        max(counts.values(), default=0) / n,
        n / size,
        sum(c.isupper() for c in text) / size,
        sum(c.isspace() for c in text) / size,
        sum(c.isalpha() for c in text) / size,
        sum(c.isdigit() for c in text) / size,
        len(set(text)) / size,
        len(zlib.compress(text.encode())) / max(1, len(text.encode())),
        *_stats(word_lengths),
        *_stats(sentence_lengths),
    ]
    values.extend(counts.get(w, 0) / n for w in MARKERS)
    for punct in PUNCT:
        count = text.count(punct)
        values.extend((count / size, float(count > 0)))
    for pattern in SHAPES:
        values.append(len(re.findall(pattern, text)) / n)
    for width in (2, 3, 4):
        grams = list(zip(*(lower[i:] for i in range(width)), strict=False))
        values.append(len(set(grams)) / max(1, len(grams)))
    for edge in (text[:1], text[-1:]):
        values.extend(float(edge == p) for p in PUNCT)
        values.extend((float(edge.isupper()), float(edge.islower()), float(edge.isdigit())))
    return values


def profile_features(text, profiles):
    counts, totals = profiles[:2]
    values = []
    for j, (_, ids) in enumerate(_ngrams(_chars(text))):
        frequency = counts[:, j, ids].astype(np.float32)
        logs = np.log(frequency + 0.3) - np.log(totals[:, j, None] + 0.3 * BUCKETS)
        for log_prob in (*logs, logs[1] - logs[0]):
            values.extend(_stats(log_prob))
        values.extend((frequency == 0).mean(axis=1).tolist() if ids.size else [0.0] * 2)
    if len(profiles) == 4:
        word_counts, word_totals = profiles[2:]
        previous = None
        for j, ids in enumerate(_word_ngrams(text)):
            frequency = word_counts[:, j, ids].astype(np.float32)
            logs = np.log(frequency + 0.3)
            log_prob = logs - np.log(word_totals[:, j, None] + 0.3 * BUCKETS)
            for estimate in (*log_prob, log_prob[1] - log_prob[0]):
                values.extend(_stats(estimate))
            values.extend((frequency == 0).mean(axis=1).tolist() if ids.size else [0.0] * 2)
            if previous is not None:
                conditional = logs - previous[:, : len(ids)]
                for estimate in (*conditional, conditional[1] - conditional[0]):
                    values.extend(_stats(estimate))
            previous = logs
    return values


def feature_rows(texts, word_model, profiles):
    block = [*texts]
    lexical = word_model["classifier"].decision_function(word_model["vectorizer"].transform(block))
    features = [
        [margin, *style(text), *profile_features(text, profiles)]
        for margin, text in zip(lexical, block, strict=True)
    ]
    return np.asarray(features, dtype=np.float32)


def stack_margin(bundle, features):
    if "meta" in bundle:
        return bundle["meta"].decision_function(mix_inputs(bundle, features, bundle["mix_lengths"]))
    main = bundle["stack"].decision_function(features)
    if "char_stack" in bundle:
        char = bundle["char_stack"]
        second = char.decision_function(features[:, : char.n_features_in_])
        return (main + second) / 2
    return main


def mix_inputs(bundle, features, lengths):
    models = [bundle["stack"], bundle["char_stack"], bundle["earlier_char_stack"]]
    margins = np.column_stack(
        [
            features[:, 0],
            *[model.decision_function(features[:, : model.n_features_in_]) for model in models],
        ]
    )
    if not lengths:
        return margins
    log_length = features[:, 1, None]
    return np.column_stack([margins, log_length, margins * log_length])


def stack_prediction(bundle, texts):
    return stack_margin(bundle, feature_rows(texts, bundle["word_model"], bundle["profiles"]))
