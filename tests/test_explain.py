from dw1.explain.explain import explain


def _signal(label: str, conf: float) -> dict:
    return {
        "ai_provenance": {"label": label, "confidence": conf, "evidence": [], "model_version": "t"},
        "intent": {"label": "unknown", "confidence": 0.0, "evidence": [], "model_version": "t"},
    }


def test_highlights_have_valid_spans():
    body = "Срочно перейдите на https://evil.example/login и подтвердите аккаунт."
    parts = {
        "body_text": {"text": body},
        "links": [{"url": "https://evil.example/login", "anchor_text": "перейдите"}],
        "cta": [{"text": "подтвердите"}],
    }
    signals = {"body_text": _signal("ai_generated", 0.8), "links": _signal("human", 0.1)}
    out = explain(signals, {"threat_signals": ["urgency"]}, {}, parts)
    assert out["highlights"], "ожидались подсвеченные спаны"
    for h in out["highlights"]:
        start, end = h["span"]
        assert 0 <= start < end <= len(body)
        assert h["reason"] in {"link", "link_anchor", "cta", "urgency"}


def test_faithfulness_is_filled():
    signals = {
        "body_text": _signal("ai_generated", 0.8),
        "subject": _signal("human", 0.1),
    }
    fusion = {"threat_signals": [], "counter_evidence": [], "ai_provenance": {"confidence": 0.5}}
    out = explain(signals, fusion, {}, {"body_text": {"text": "hello"}})
    assert out["faithfulness"]["comprehensiveness"] is not None
    assert out["faithfulness"]["sufficiency"] is not None


def test_without_parts_no_highlights():
    signals = {"body_text": _signal("ai_generated", 0.8)}
    out = explain(signals, {}, {})
    assert out["highlights"] == []
    assert out["faithfulness"]["comprehensiveness"] is None
