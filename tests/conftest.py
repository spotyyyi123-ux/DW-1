"""Обычные тесты не зависят от скачанных пользователем больших весов."""
import pytest


@pytest.fixture(autouse=True)
def isolate_optional_ru_model(tmp_path, monkeypatch):
    monkeypatch.setenv("DW1_RU_MODEL_DIR", str(tmp_path / "ru-model-not-installed"))
