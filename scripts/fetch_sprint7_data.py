"""Загрузка RAID test и публичных архивов Nazario с журналом и SHA-256.

Без аргументов показывает план. Наборы с неуточнёнными правами не скачивает.
Работает на Windows, Linux и macOS; требуется curl, Python >= 3.10.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["dataset", "source_url", "license", "sha256", "downloaded_at", "downloaded_by", "notes"]
RAID_REVISION = "865cac74188466cb0c3b7574a10204007b57a459"
RAID_SHA256 = "96867bb0cebf4c49f412f78c35bdeb638494547165ca397b056f2734bb702c90"
RAID_BYTES = 1_221_088_550
NAZARIO_FILES = (
    ["README.txt", "LICENSE.txt", "20051114.mbox"]
    + [f"phishing{i}.mbox" for i in range(4)]
    + [f"phishing-{year}" for year in range(2015, 2026)]
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sources(dataset: str) -> list[tuple[str, str, str, str, int]]:
    """Имя, URL, лицензия, ожидаемый хэш, верхняя оценка размера для резерва."""
    if dataset == "raid":
        base = f"https://huggingface.co/datasets/liamdugan/raid/resolve/{RAID_REVISION}"
        return [
            ("README.md", f"{base}/README.md", "MIT", "", 100_000),
            ("test.csv", f"{base}/test.csv", "MIT", RAID_SHA256, RAID_BYTES),
        ]
    return [
        (name, f"https://monkey.org/~jose/phishing/{name}", "CC-BY-4.0", "", 25_000_000)
        for name in NAZARIO_FILES
    ]


def fetch(dataset: str, root: Path) -> None:
    manifest = root / "data/datasheet.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for name, url, license_name, expected_sha, estimated_bytes in sources(dataset):
        target = root / "data/raw" / dataset / name
        target.parent.mkdir(parents=True, exist_ok=True)
        previous = next((row for row in rows if row["source_url"] == url), None)
        expected = expected_sha or (previous or {}).get("sha256", "")
        if target.is_file() and expected and sha256(target) == expected:
            print(f"Проверено: {dataset}/{name}", flush=True)
            continue
        # Оставляем минимум 1 ГиБ, учитываем одновременно существующий и временный файл.
        if shutil.disk_usage(target.parent).free < estimated_bytes + 1024**3:
            raise RuntimeError(f"Недостаточно места для {name}: нужен размер файла + 1 ГиБ")
        temporary = target.with_name(name + ".part")
        try:
            subprocess.run(
                ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
                 "--connect-timeout", "30", "--max-time", "1800", url, "--output", str(temporary)],
                check=True,
            )
            digest = sha256(temporary)
            if expected and digest != expected:
                raise ValueError(f"SHA-256 не совпадает: {dataset}/{name}")
            if dataset == "raid" and name == "test.csv" and temporary.stat().st_size != RAID_BYTES:
                raise ValueError("Размер RAID test.csv не совпадает с закреплённой ревизией")
            if dataset == "nazario" and not name.endswith(".txt"):
                with temporary.open("rb") as stream:
                    if not stream.read(5) == b"From ":
                        raise ValueError(f"Не mbox: {name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        revision = RAID_REVISION if dataset == "raid" else "unversioned upstream"
        rows = [row for row in rows if row["source_url"] != url]
        rows.append(dict(zip(FIELDS, [dataset, url, license_name, digest,
            datetime.now(timezone.utc).isoformat(), "w1-sprint7",
            f"file={name}; revision={revision}; status=downloaded; bytes={target.stat().st_size}; "
            "scope=public_source_not_evaluated"], strict=True)))
        temp_manifest = manifest.with_suffix(".csv.part")
        with temp_manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temp_manifest.replace(manifest)
        print(f"Скачано: {dataset}/{name} ({target.stat().st_size:,} байт)", flush=True)


def main() -> None:
    # В перенаправленном выводе Windows кодировка по умолчанию бывает cp1252.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["raid", "nazario"], nargs="?")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.dataset is None:
        print(f"raid: только test.csv, {RAID_BYTES:,} байт, MIT, revision={RAID_REVISION}")
        print("nazario: публичные mbox 2005–2007 и годовые 2015–2025; CC-BY-4.0")
        print("Нет отдельных годов 2008–2014; private-phishing4.mbox исключён до проверки приватности")
        print("Enron full, RAID train/extra, GenImage и SemEval C: не загружаются этой командой")
    else:
        fetch(args.dataset, args.root)


if __name__ == "__main__":
    main()
