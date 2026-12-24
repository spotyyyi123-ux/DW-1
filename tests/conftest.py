import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _isolate_local_artifacts(monkeypatch, tmp_path):
    """Тесты не должны зависеть от локальных файлов калибровки/модели на машине."""
    monkeypatch.setenv("DW1_FUSION_CALIBRATION", str(tmp_path / "no-calibration.json"))
    monkeypatch.setenv("DW1_PROV_MODEL", str(tmp_path / "no-model.joblib"))
    monkeypatch.setenv("DW1_API_DB", str(tmp_path / "feedback.db"))
    monkeypatch.setenv("DW1_CAMPAIGN_INDEX", str(tmp_path / "no-campaign-index.json"))
    monkeypatch.setenv("DW1_ENV_FILE", str(tmp_path / "no.env"))
    for name in ("DW1_VERDICT_THRESHOLD", "DW1_VERDICT_THRESHOLD_EN", "DW1_VERDICT_THRESHOLD_RU"):
        monkeypatch.delenv(name, raising=False)

    import dw1.extractors as extractors
    import dw1.extractors.body_text as body_text
    import dw1.models.fusion as fusion
    import dw1.report as report

    fusion._CALIBRATION = None
    fusion._CALIBRATION_MTIME = 0.0
    body_text._MODEL = None
    body_text._MODEL_TRIED = False
    extractors.clear_cache()
    report.reset_cache()
