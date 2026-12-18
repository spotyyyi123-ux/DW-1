from dw1.extractors import CACHE_STATS, clear_cache, extract_with_cache, get_extractors


def test_cache_hits_on_same_part():
    clear_cache()
    extractor = next(e for e in get_extractors() if e.name == "subject")
    calls = {"n": 0}
    original = extractor.extract

    def counting(parts):
        calls["n"] += 1
        return original(parts)

    extractor.extract = counting  # type: ignore[method-assign]
    parts = {"subject": {"text": "hello"}, "headers": {"from": "a@b.c"}}
    first = extract_with_cache(extractor, parts)
    second = extract_with_cache(extractor, parts)
    assert calls["n"] == 1
    assert first == second
    assert CACHE_STATS["hits"] == 1
    assert CACHE_STATS["misses"] == 1


def test_cache_recomputes_on_changed_part():
    clear_cache()
    extractor = next(e for e in get_extractors() if e.name == "subject")
    extract_with_cache(extractor, {"subject": {"text": "one"}, "headers": {}})
    extract_with_cache(extractor, {"subject": {"text": "two"}, "headers": {}})
    assert CACHE_STATS["misses"] == 2
    assert CACHE_STATS["hits"] == 0


def test_pipeline_uses_extractor_cache():
    from pathlib import Path

    from dw1.pipeline import analyze

    fix = Path(__file__).resolve().parent / "fixtures" / "sample.eml"
    clear_cache()
    analyze(fix)
    first_misses = CACHE_STATS["misses"]
    analyze(fix)
    assert first_misses >= 9
    assert CACHE_STATS["hits"] >= 9
