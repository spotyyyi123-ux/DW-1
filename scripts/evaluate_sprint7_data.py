"""Аудит datasheet и статуса ai_polished без запуска или переобучения моделей.

Сохраняет хэши и агрегаты, без тел писем и персональных данных.
Дополнительные --raw-root позволяют проверить прежние локальные загрузки без копирования.
"""

from __future__ import annotations

import argparse
import csv
import json
import mailbox
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fetch_sprint7_data import NAZARIO_FILES, ROOT, sha256


def inspect_manifest(manifest: Path, raw_roots: list[Path]) -> list[dict]:
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    checked = []
    hashes: dict[Path, str] = {}
    for row in rows:
        match = re.search(r"(?:^|;\s*)file=([^;]+)", row["notes"])
        if not row["sha256"]:
            checked.append({**row, "verification": "status_only"})
            continue
        if not match:
            checked.append({**row, "verification": "team_record_not_locally_verifiable"})
            continue
        relative = Path(row["dataset"]) / match[1]
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Недопустимый путь в datasheet: {relative}")
        candidates = [root / relative for root in raw_roots if (root / relative).is_file()]
        matches = []
        for path in candidates:
            if path not in hashes:
                hashes[path] = sha256(path)
            if hashes[path] == row["sha256"]:
                matches.append(path)
        status = "verified_local" if matches else "hash_mismatch" if candidates else "not_found_local"
        entry = {**row, "verification": status}
        if matches:
            entry["bytes"] = matches[0].stat().st_size
        checked.append(entry)
    return checked


def count_raid(path: Path) -> dict:
    # Поле с генерацией может быть длиннее стандартного лимита CSV.
    csv.field_size_limit(16 * 1024 * 1024)
    models: Counter = Counter()
    attacks: Counter = Counter()
    count = 0
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not {"id", "generation"}.issubset(fields):
            raise ValueError("RAID: отсутствуют обязательные поля")
        for row in reader:
            if None in row or not row["id"] or row["generation"] is None:
                raise ValueError("RAID: некорректная CSV-строка")
            count += 1
            if "model" in row:
                models[row["model"]] += 1
            if "attack" in row:
                attacks[row["attack"]] += 1
    return {"rows": count, "columns": fields, "labels_available": "model" in fields,
            "models": dict(models), "attacks": dict(attacks)}


def count_nazario(raw_root: Path) -> dict:
    counts = {}
    for name in NAZARIO_FILES:
        if name.endswith(".txt"):
            continue
        path = raw_root / "nazario" / name
        if path.is_file():
            box = mailbox.mbox(path, create=False)
            try:
                counts[name] = len(box)
                if counts[name] == 0:
                    raise ValueError(f"Пустой или некорректный mbox: {name}")
            finally:
                box.close()
    return {"archives": counts, "message_records": sum(counts.values()), "deduplicated": False}


def render_report(audit: dict) -> str:
    rows = audit["manifest"]
    verified = [row for row in rows if row["verification"] == "verified_local"]
    raid, nazario = audit["raid"], audit["nazario"]
    lines = [
        "# Sprint 7 · задача Алины: данные, лицензии и ai_polished", "",
        f"Аудит: {audit['created_at']}. Сформировано `make eval DATA_AUDIT=1`.", "",
        "## Что выполнено", "",
        f"- SHA-256 подтверждён для {len(verified)} файлов из datasheet в проверенных локальных папках.",
        f"- RAID test.csv: {raid.get('rows', 'не найден')} строк. MIT, закреплённая ревизия и SHA-256 в datasheet.",
        "- RAID test содержит только id и generation, без gold-меток: локальные AUC/F1 на нём не вычислялись.",
        f"- Nazario: {len(nazario['archives'])} публичных mbox, {nazario['message_records']} записей писем до дедупликации.",
        "- Исходные корпуса не добавлены в Git. Изменения не переобучают детекторы и не меняют их пороги.", "",
        "## Новые загрузки Sprint 7", "",
        "| Набор / файл | Байт | Лицензия | Проверка |",
        "|---|---:|---|---|",
    ]
    for row in rows:
        if row["downloaded_by"] == "w1-sprint7":
            filename = re.search(r"file=([^;]+)", row["notes"])
            lines.append(f"| {row['dataset']}/{filename[1] if filename else '?'} | "
                         f"{row.get('bytes', '—')} | {row['license']} | {row['verification']} |")
    lines.extend(["", "Nazario — публичные старые mbox и годовые 2015–2025. "
                  "Это не непрерывная ежегодная серия 2005–2025: "
                  "отдельных 2008–2014 в каталоге нет; private-phishing4 исключён. "
                  "Архивы могут перекрываться. Новые письма не включены автоматически в bench/train/test.",
                  "", "## Отложенные источники", ""])
    for item in audit["status"]["datasets"]:
        lines.append(f"- **{item['dataset']}** — {item['status']}; {item['license']}. {item['reason']} "
                     f"[Источник]({item['source_url']}).")
    lines.extend([
        "", "## ai_polished: эвристика, не оценена", "",
        f"Фактическое правило в `body_text`: `{audit['status']['ai_polished']['rule']}`. "
        "Оценка ai_score складывается из длины предложений, разнообразия слов, "
        "пунктуации и опечаток. Это не обученный классификатор редактирования ИИ; "
        "confidence не является калиброванной вероятностью такого редактирования.", "",
        "При наличии TF-IDF-модели происхождения или внешнего/CPU-детектора итоговое "
        "предсказание происхождения заменяет эвристику. Эти детекторы бинарные и "
        "не подтверждают отдельное качество класса ai_polished. Ось intent не менялась.", "",
        "**Precision / recall / F1 для ai_polished не измерены (`null`).** "
        "Отсутствие результата не заменяется нулём или метриками binary human-vs-AI.", "",
        "### Почему не использован SemEval C", "",
        audit["status"]["ai_polished"]["reason"],
        "Оригинальный GitHub вернул HTTP 451 (DMCA); доступное HF-зеркало "
        "[d0rj](https://huggingface.co/datasets/d0rj/SemEval2024-task8) заявляет Apache-2.0, "
        "но права на исходные данные требуют уточнения. По правилу проекта набор не скачивался.", "",
        "### Протокол будущей проверки", "",
        "1. Получить разрешённый корпус: исходный человеческий текст + его ИИ-редакция; "
        "негативы — человек без редактирования и полностью ИИ-тексты. Нужны происхождение, "
        "модель/способ редактирования, язык и лицензия. Не выводить gold из стиля или текущего детектора.",
        "2. Разделить train/validation/test по исходным текстам и near-duplicate/кампаниям: "
        "оригинал и все редакции должны оставаться в одном split.",
        "3. Зафиксировать правило до test; оценить как отдельный класс: precision, recall, F1, "
        "support, долю unknown и матрицу ошибок; при калибровке использовать только validation. "
        "Указать, оценена ли эвристика отдельно или весь pipeline с модельными переопределениями.",
        "4. SemEval C после уточнения прав — только дополнительная прокси-проверка смешанного "
        "текста human→machine. Не выдавать её за оценку редактирования писем ИИ.", "",
        "## Реестр и воспроизведение", "",
        "`data/datasheet.csv` хранит историю загрузок и отдельные строки status=not_downloaded. "
        "not_found_local означает отсутствие файла в проверенных папках, а не опровержение "
        "загрузки на машине другого участника. seven-phishing и Enron остаются «на проверке»; "
        "узкое ранее выданное разрешение на BCubed не распространяется на остальные задачи.", "",
        "```text", "python scripts/fetch_sprint7_data.py raid",
        "python scripts/fetch_sprint7_data.py nazario",
        "make eval DATA_AUDIT=1 PY=python",
        "# Без make (Windows / Linux / macOS):",
        "python scripts/evaluate_sprint7_data.py",
        "# Для старых загрузок: добавить --raw-root <путь-к-data/raw> (можно несколько).", "```", "",
        "Артефакт аудита: `data/runs/sprint7/data/audit.json` (без текстов писем). "
        "Снимок — `docs/notes/sprint7-data-audit.json`. "
        "Здесь нет новых предсказаний классификатора: это аудит данных, не прогон качества модели.", "",
        "## Общая ручная разметка BCubed", "",
        "Отдельная задача Жеки + Алины + Евы требует независимых человеческих ответов. "
        "Агент не создаёт их вместо разметчиков; состояние и пакет — в ветке "
        "`w3/sprint7-human-gold` / PR #22. Результат BCubed здесь не заявляется.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw-root", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = args.root
    raw_roots = [root / "data/raw", *args.raw_root]
    rows = inspect_manifest(root / "data/datasheet.csv", raw_roots)
    if any(row["verification"] == "hash_mismatch" for row in rows):
        raise ValueError("В datasheet обнаружены несовпадающие хэши локальных файлов")
    status = json.loads((root / "data/sprint7_status.json").read_text(encoding="utf-8"))
    rule_source = root / status["ai_polished"]["source"]
    if status["ai_polished"]["rule"] not in rule_source.read_text(encoding="utf-8"):
        raise ValueError("Правило ai_polished изменилось; требуется повторный аудит статуса")
    raid_path = root / "data/raw/raid/test.csv"
    if raid_path.exists() and not any(row["dataset"] == "raid" and
            "file=test.csv;" in row["notes"] and row["verification"] == "verified_local" for row in rows):
        raise ValueError("RAID test существует, но не подтверждён в datasheet")
    audit = {"created_at": datetime.now(timezone.utc).isoformat(), "status": status,
             "manifest": rows, "body_text_sha256": sha256(rule_source),
             "raid": count_raid(raid_path) if raid_path.exists() else {"status": "not_found_local"},
             "nazario": count_nazario(root / "data/raw")}
    out = root / "data/runs/sprint7/data"
    out.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    (out / "audit.json").write_text(serialized, encoding="utf-8")
    notes = root / "docs/notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "sprint7-data-audit.json").write_text(serialized, encoding="utf-8")
    (notes / "sprint7-data.md").write_text(render_report(audit), encoding="utf-8")
    print("Отчёт: docs/notes/sprint7-data.md; аудит: data/runs/sprint7/data/audit.json")


if __name__ == "__main__":
    main()
