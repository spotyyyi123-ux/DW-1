"""Маскировка персональных данных до логирования (SPEC §11)."""
from __future__ import annotations

import re

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d[\d\-() ]{7,}\d)")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


def mask(text: str) -> str:
    """Заменяет e-mail, телефон и номера карт на плейсхолдеры."""
    if not text:
        return text
    masked = EMAIL_RE.sub("[EMAIL]", text)
    masked = CARD_RE.sub("[CARD]", masked)
    masked = PHONE_RE.sub("[PHONE]", masked)
    return masked
