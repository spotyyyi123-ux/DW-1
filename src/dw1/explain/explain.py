"""Объяснения (SPEC §6 W5): атрибуция, подсветка спанов, контр-свидетельства, faithfulness."""
from __future__ import annotations

import re

_URGENCY = re.compile(
    r"(срочно|немедленно|в течение \d+\s*(час|минут|дн)\w*|"
    r"urgent|immediately|within \d+\s*(hours?|minutes?|days?))",
    re.IGNORECASE,
)


def _span(text: str, needle: str) -> list[int] | None:
    if not text or not needle:
        return None
    start = text.lower().find(needle.lower())
    if start < 0:
        return None
    end = start + len(needle)
    if end > len(text):
        return None
    return [start, end]


def _highlights(parts: dict | None) -> list[dict]:
    if not isinstance(parts, dict):
        return []
    body = str((parts.get("body_text") or {}).get("text", "")) if isinstance(
        parts.get("body_text"), dict
    ) else str(parts.get("body_text") or "")
    if not body:
        return []
    out: list[dict] = []
    seen: set[tuple[int, int]] = set()

    def add(span: list[int] | None, reason: str) -> None:
        if not span or (span[0], span[1]) in seen or len(out) >= 8:
            return
        seen.add((span[0], span[1]))
        out.append({"element": "body_text", "span": span, "reason": reason})

    for link in parts.get("links") or []:
        if isinstance(link, dict):
            add(_span(body, str(link.get("url") or "")), "link")
            add(_span(body, str(link.get("anchor_text") or "")), "link_anchor")
    for cta in parts.get("cta") or []:
        if isinstance(cta, dict):
            add(_span(body, str(cta.get("text") or "")), "cta")
    for match in _URGENCY.finditer(body):
        add([match.start(), match.end()], "urgency")
    return out


def _faithfulness(signals: dict, fusion: dict) -> dict:
    """Грубая ERASER-подобная оценка: comprehensiveness/sufficiency по оси provenance."""
    try:
        from dw1.models.fusion import fuse
    except Exception:
        return {"comprehensiveness": None, "sufficiency": None}
    names = [name for name, blob in signals.items() if isinstance(blob, dict)]
    if len(names) < 2:
        return {"comprehensiveness": None, "sufficiency": None}
    base = float(((fusion.get("ai_provenance") or {}).get("confidence")) or 0.0)

    def contribution(name: str) -> float:
        block = signals.get(name) or {}
        sig = block.get("ai_provenance") or {}
        label = sig.get("label")
        weight = float(sig.get("confidence", 0.0) or 0.0)
        return weight if label in ("ai_generated", "ai_polished") else 0.0

    top = max(names, key=contribution)
    try:
        without = fuse({n: signals[n] for n in names if n != top})
        only = fuse({top: signals[top]})
        without_conf = float(((without.get("ai_provenance") or {}).get("confidence")) or 0.0)
        only_conf = float(((only.get("ai_provenance") or {}).get("confidence")) or 0.0)
    except Exception:
        return {"comprehensiveness": None, "sufficiency": None}
    return {
        "comprehensiveness": round(base - without_conf, 3),
        "sufficiency": round(only_conf, 3),
    }


def explain(signals: dict, fusion: dict, campaign: dict, parts: dict | None = None) -> dict:
    fusion = fusion if isinstance(fusion, dict) else {}
    counter = list(fusion.get("counter_evidence", []) or [])
    threats = list(fusion.get("threat_signals", []) or [])
    return {
        "top_factors": [{"signal": name, "direction": "+"} for name in threats],
        "highlights": _highlights(parts),
        "counter_evidence": counter,
        "faithfulness": _faithfulness(signals, fusion),
    }
