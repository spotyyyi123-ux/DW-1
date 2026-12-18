"""Экстракторы сигналов. Единый интерфейс (SPEC §4.2):

    extract(parts) -> секция signals для своего элемента

Правила: не ронять пайплайн — при ошибке метка "unknown" + запись в лог;
у каждого экстрактора есть model_version; кэш по content-hash части (M1+).
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections import OrderedDict

from dw1.evidence import IntentSignal, ProvenanceSignal

log = logging.getLogger("dw1.extractors")

STUB_VERSION = "stub-0.1"

_REGISTRY: list[type[BaseExtractor]] = []


def register(cls: type[BaseExtractor]) -> type[BaseExtractor]:
    """Регистрирует класс экстрактора (декоратор)."""
    _REGISTRY.append(cls)
    return cls


class BaseExtractor:
    """Базовый экстрактор. Наследник задаёт name (= ключ элемента в Evidence)
    и version. M0-поведение: оба вида сигналов = unknown."""

    name: str = ""
    version: str = STUB_VERSION

    def __init__(self) -> None:
        if not self.name:
            raise ValueError("экстрактор без имени: задайте class-атрибут name")

    def _unknown(self, kind: str) -> dict:
        sig = ProvenanceSignal() if kind == "ai_provenance" else IntentSignal()
        sig.model_version = self.version
        sig.evidence.append(
            {"signal": "stub", "value": f"{self.name}: не реализован (M0)", "weight": 0.0}
        )
        return {
            "label": sig.label,
            "confidence": sig.confidence,
            "evidence": sig.evidence,
            "model_version": self.version,
        }

    def extract(self, parts: dict) -> dict:
        """M0-заглушка. Реализация — по SPEC §6 (см. docstring модуля)."""
        return {
            "ai_provenance": self._unknown("ai_provenance"),
            "intent": self._unknown("intent"),
        }


def get_extractors() -> list[BaseExtractor]:
    """Возвращает по одному инстансу каждого зарегистрированного экстрактора."""
    from dw1.extractors import (  # noqa: F401  (регистрация происходит при импорте)
        body_text,
        cta,
        headers,
        html,
        images,
        links,
        qr,
        subject,
        template,
    )

    out: list[BaseExtractor] = [cls() for cls in _REGISTRY]
    out.sort(key=lambda e: e.name)
    return out


# --- кэш по content-hash части (SPEC §3, инженерное обязательство 2) ---
_PART_KEYS: dict[str, tuple[str, ...] | None] = {
    "body_text": ("body_text",),
    "cta": ("body_text", "cta", "links"),
    "headers": ("headers",),
    "html": ("body_html", "headers"),
    "images": ("images",),
    "links": ("links",),
    "qr": ("images", "qr"),
    "subject": ("headers", "subject"),
    # template использует только subject + body_text (кластеризация)
    "template": ("subject", "body_text"),
}
_CACHE: OrderedDict[str, dict] = OrderedDict()
CACHE_MAX = 2048
CACHE_STATS = {"hits": 0, "misses": 0}


def _cache_key(extractor: BaseExtractor, parts: dict) -> str:
    keys = _PART_KEYS.get(extractor.name)
    payload: dict = parts if keys is None else {k: parts.get(k) for k in keys}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{extractor.name}:{extractor.version}:{digest}"


def extract_with_cache(extractor: BaseExtractor, parts: dict) -> dict:
    """Результат экстрактора кэшируется по хэшу его части (одинаковый HTML — один раз)."""
    key = _cache_key(extractor, parts)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        CACHE_STATS["hits"] += 1
        return copy.deepcopy(_CACHE[key])
    CACHE_STATS["misses"] += 1
    result = extractor.extract(parts)
    _CACHE[key] = copy.deepcopy(result)
    if len(_CACHE) > CACHE_MAX:
        _CACHE.popitem(last=False)
    return result


def clear_cache() -> None:
    _CACHE.clear()
    CACHE_STATS["hits"] = 0
    CACHE_STATS["misses"] = 0
