"""Настройки DW-1: порог вердикта и пути к моделям (env или .env).

Порог берётся из настроек (переменные окружения; `.env` в корне — если переменная
не задана в окружении):

    DW1_VERDICT_THRESHOLD       — общий порог 0..1
    DW1_VERDICT_THRESHOLD_EN    — порог для английских текстов
    DW1_VERDICT_THRESHOLD_RU    — порог для русских текстов
    DW1_FEATURES_MODEL / DW1_FEATURES_CALIBRATION — пути к модели/калибровке features
    DW1_ENV_FILE                — альтернативный путь к .env

Если порог не задан, используется калибровка features-детектора (по языку),
иначе 0.5.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_DOTENV_LOADED = False

VERDICT_AI = "Сгенерировано ИИ (AI-Generated)"
VERDICT_HUMAN = "Написано человеком (Human-Written)"
VERDICT_INSUFFICIENT = "Недостаточно данных (Insufficient Data)"


def load_dotenv() -> None:
    """Минимальный загрузчик .env: KEY=VALUE, без перезаписи уже заданных env."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    path = Path(os.environ.get("DW1_ENV_FILE", str(ROOT / ".env")))
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def _float_env(name: str) -> float | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if 0.0 <= number <= 1.0 else None


def explicit_verdict_threshold(language: str) -> float | None:
    """Порог из настроек для языка (или общий); None — не задан."""
    load_dotenv()
    specific = _float_env(f"DW1_VERDICT_THRESHOLD_{language.upper()}")
    if specific is not None:
        return specific
    return _float_env("DW1_VERDICT_THRESHOLD")


def _path_env(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    candidate = Path(value)
    return candidate if candidate.is_absolute() else ROOT / candidate


def features_model_path() -> Path:
    return _path_env(
        "DW1_FEATURES_MODEL",
        ROOT / "reference" / "doctorweb1_v1" / "models" / "feature_model.json",
    )


def features_calibration_path() -> Path:
    return _path_env(
        "DW1_FEATURES_CALIBRATION",
        ROOT / "reference" / "doctorweb1_v1" / "models" / "calibration.json",
    )
