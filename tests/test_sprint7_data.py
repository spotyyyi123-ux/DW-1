"""Проверки целостности загрузок и аудита; сеть в тестах не используется."""

import csv
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return (
        importlib.import_module("fetch_sprint7_data"),
        importlib.import_module("evaluate_sprint7_data"),
    )


def manifest(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_failed_hash_preserves_previous_file_and_manifest(modules, monkeypatch, tmp_path):
    fetch, _ = modules
    target = tmp_path / "data/raw/raid/test.csv"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"previous")
    sheet = tmp_path / "data/datasheet.csv"
    manifest(sheet, fetch.FIELDS, [])
    before = sheet.read_bytes()
    monkeypatch.setattr(fetch, "sources", lambda _: [
        ("test.csv", "https://example.org/test.csv", "MIT", "0" * 64, 10),
    ])
    monkeypatch.setattr(fetch.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**12))

    def download(command, **kwargs):
        Path(command[-1]).write_bytes(b"corrupt")

    monkeypatch.setattr(fetch.subprocess, "run", download)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch.fetch("raid", tmp_path)
    assert target.read_bytes() == b"previous"
    assert sheet.read_bytes() == before
    assert not target.with_name("test.csv.part").exists()


def test_disk_reserve_prevents_network_download(modules, monkeypatch, tmp_path):
    fetch, _ = modules
    manifest(tmp_path / "data/datasheet.csv", fetch.FIELDS, [])
    monkeypatch.setattr(fetch.shutil, "disk_usage", lambda _: SimpleNamespace(free=100))
    monkeypatch.setattr(fetch.subprocess, "run", lambda *a, **k: pytest.fail("Вызвана сеть"))
    with pytest.raises(RuntimeError, match="Недостаточно места"):
        fetch.fetch("raid", tmp_path)


def test_audit_distinguishes_history_missing_and_corrupt_files(modules, tmp_path):
    fetch, audit = modules
    raw = tmp_path / "сырьё"
    (raw / "nazario").mkdir(parents=True)
    file = raw / "nazario/a.mbox"
    file.write_bytes(b"real")
    rows = [
        {"dataset": "nazario", "sha256": fetch.sha256(file), "notes": "file=a.mbox"},
        {"dataset": "nazario", "sha256": "0" * 64, "notes": "file=a.mbox"},
        {"dataset": "nazario", "sha256": "1" * 64, "notes": "file=missing"},
        {"dataset": "enron-full", "sha256": "", "notes": "status=not_downloaded"},
        {"dataset": "seven-phishing", "sha256": "2" * 64, "notes": "team record"},
    ]
    sheet = tmp_path / "datasheet.csv"
    manifest(sheet, fetch.FIELDS, rows)
    result = audit.inspect_manifest(sheet, [raw])
    assert [row["verification"] for row in result] == [
        "verified_local", "hash_mismatch", "not_found_local", "status_only",
        "team_record_not_locally_verifiable",
    ]
    assert all("text" not in row for row in result)


def test_raid_counts_csv_records_not_physical_lines(modules, tmp_path):
    _, audit = modules
    path = tmp_path / "test.csv"
    manifest(path, ["id", "model", "attack", "generation"], [
        {"id": "1", "model": "human", "attack": "none", "generation": "первая\nвторая"},
        {"id": "2", "model": "gpt", "attack": "paraphrase", "generation": "текст"},
    ])
    result = audit.count_raid(path)
    assert result["rows"] == 2
    assert result["models"] == {"human": 1, "gpt": 1}
    assert result["labels_available"] is True
    manifest(path, ["id", "generation"], [{"id": "1", "generation": "без метки"}])
    unlabeled = audit.count_raid(path)
    assert unlabeled["rows"] == 1
    assert unlabeled["labels_available"] is False
    assert unlabeled["models"] == {}
    path.write_text("wrong,columns\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="обязательные поля"):
        audit.count_raid(path)


def test_audit_rejects_path_outside_raw_root(modules, tmp_path):
    fetch, audit = modules
    path = tmp_path / "datasheet.csv"
    manifest(path, fetch.FIELDS, [
        {"dataset": "nazario", "sha256": "0" * 64, "notes": "file=../../secret"},
    ])
    with pytest.raises(ValueError, match="Недопустимый путь"):
        audit.inspect_manifest(path, [tmp_path])
