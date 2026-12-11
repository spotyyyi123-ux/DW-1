import itertools

import numpy as np
import pandas as pd

from dw1.models.ru_style import BUCKETS, ORDERS, profile_features, style
from scripts.audit_ru_style_holdout import overlapping, shingles


def test_overlap_audit_agrees_with_exhaustive_comparison():
    text = "один два три четыре пять шесть семь восемь девять десять одиннадцать"
    pool = [text, text + " добавка", "замена " + text, "совсем другой короткий текст", ""]
    held = pd.DataFrame(dict(id=range(len(pool)), text=pool))
    for source in itertools.chain(pool, [text.swapcase()]):
        grams = shingles(source)
        expected = set()
        for row in held.itertuples(index=False):
            other = shingles(row.text)
            if grams and other and 5 * len(grams & other) >= 4 * len(grams | other):
                expected.add(row.id)
        assert overlapping(held, [source]) == expected


def test_style_dimensions_are_fixed_for_short_input():
    counts = np.broadcast_to(np.array(0, dtype=np.uint32), (2, len(ORDERS), BUCKETS))
    profiles = counts, np.zeros((2, len(ORDERS)), dtype=np.uint64)
    short, long = "", "Два предложения. Здесь ещё несколько русских слов!"
    assert len(style(short)) == len(style(long))
    assert len(profile_features(short, profiles)) == len(profile_features(long, profiles))
    assert np.isfinite(profile_features(short, profiles)).all()
