"""Тесты адаптированного features-детектора и метрик DW1 v1."""

from pathlib import Path

from dw1.eval.dw1_v1_metrics import char_prf, predicted_intervals, thresholds_for
from dw1.models.features_span import DOC_FEATURES, FeatureDetector
from dw1.models.span_text import normalize_text, sentence_spans, span_ai_fraction

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "reference" / "doctorweb1_v1" / "models" / "feature_model.json"


def test_model_scores_text_and_gives_contributions():
    detector = FeatureDetector.load(MODEL)
    text = (
        "Dear customer, we are pleased to inform you about an exclusive offer. "
        "Please confirm your account within 24 hours. Best regards, Support Team."
    )
    out = detector.score(text)
    assert 0.0 <= out.prob <= 1.0
    assert out.method == "features"
    assert set(out.contributions) == set(DOC_FEATURES)
    assert len(out.sentences) == len(sentence_spans(text))
    for sentence in out.sentences:
        assert 0.0 <= sentence.prob <= 1.0
        assert text[sentence.start:sentence.end].strip()


def test_sentence_spans_and_gold_fraction():
    text = "First sentence here. Second sentence is AI text! Short."
    spans = sentence_spans(text)
    assert spans and all(text[s:e].strip() for s, e in spans)
    first = spans[0]
    assert span_ai_fraction(first, [(first[0], first[1])]) == 1.0
    assert span_ai_fraction(first, []) == 0.0


def test_normalize_masks_urls_numbers():
    assert "URL" in normalize_text("Go to https://example.com/login now")
    assert "0" in normalize_text("Pay 12345 dollars")


def test_char_prf_perfect_and_thresholds():
    text = "abcdef ghijkl"
    gold = [[0, 6]]
    assert char_prf([text], [gold], [gold])["f1"] == 1.0
    hits = char_prf([text], [gold], [[]])
    assert hits["f1"] == 0.0
    spans = sentence_spans(text)
    assert spans
    intervals = predicted_intervals(
        [type("S", (), {"start": s, "end": e, "prob": 0.9})() for s, e in spans], 0.5
    )
    assert intervals
    cal = {"doc_threshold": 0.5, "doc_threshold_by_lang": {"en": 0.4, "ru": 0.6}}
    assert list(thresholds_for(["en", "ru", "de"], cal)) == [0.4, 0.6, 0.5]
