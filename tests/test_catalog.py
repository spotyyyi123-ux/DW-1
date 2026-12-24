"""Тест сводного JSON по каталогу (batch summary)."""

import shutil
from pathlib import Path

from dw1.catalog import summarize_directory

FIX = Path(__file__).resolve().parent / "fixtures" / "sample.eml"


def test_summary_counts_and_folders(tmp_path):
    (tmp_path / "sub").mkdir()
    shutil.copy(FIX, tmp_path / "a.eml")
    shutil.copy(FIX, tmp_path / "sub" / "b.eml")
    summary = summarize_directory(tmp_path)
    assert summary["total_files"] == 2
    assert summary["processed"] == 2
    assert summary["errors_count"] == 0
    assert summary["errors"] == []
    assert summary["ai_count"] + summary["human_count"] == 2
    assert summary["by_language"]
    assert set(summary["by_folder"]) == {"(корень)", "sub"}
    assert summary["by_folder"]["sub"]["total"] == 1
    assert summary["mean_overall_ai_index"] is not None
    assert summary["threshold_by_lang"]
    assert summary["sec_per_email"] is not None
    assert summary["method"]


def test_summary_limit(tmp_path):
    for name in ("a.eml", "b.eml"):
        shutil.copy(FIX, tmp_path / name)
    summary = summarize_directory(tmp_path, limit=1)
    assert summary["total_files"] == 1
    assert summary["processed"] == 1
