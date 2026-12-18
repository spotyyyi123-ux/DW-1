"""Сплит бенчмарка по группам near-dup (SPEC §5: «по шаблонам/кампаниям, не по строкам»).

Группы = связные компоненты MinHash/LSH (порог 0.7) по 3-граммам слов темы+тела.
Сплит назначается группе целиком (хэш группы, 80/10/10).
Выход: data/bench_groups.csv (file,group,split,...), запись в data/splits.yaml,
       data/runs/tz_metrics/group_splits.json, docs/notes/group-splits.md.
Запуск: python scripts/make_group_splits.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

from datasketch import MinHash, MinHashLSH

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.ingest.mime import parse_eml  # noqa: E402

BENCH = ROOT / "data/sprint2/bench"
OUT_CSV = ROOT / "data/bench_groups.csv"
OUT_JSON = ROOT / "data/runs/tz_metrics/group_splits.json"
MD = ROOT / "docs/notes/group-splits.md"
SPLITS = ROOT / "data/splits.yaml"


def shingles(text: str) -> set[str]:
    tokens = re.findall(r"\w+", text.lower())
    return {" ".join(tokens[i : i + 3]) for i in range(max(0, len(tokens) - 2))}


def group_split(group_key: str) -> str:
    bucket = int(hashlib.sha256(group_key.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else ("validation" if bucket < 9 else "test")


def main() -> int:
    rows = list(csv.DictReader((BENCH / "labels.csv").open(encoding="utf-8-sig")))
    parent = {r["file"]: r["file"] for r in rows}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    lsh = MinHashLSH(threshold=0.7, num_perm=128)
    minhashes: dict[str, MinHash] = {}
    for row in rows:
        try:
            parts = parse_eml(BENCH / row["file"])["parts"]
            text = str((parts.get("subject") or {}).get("text", "")) + " " + str(
                (parts.get("body_text") or {}).get("text", "")
            )
        except Exception:
            continue
        m = MinHash(num_perm=128)
        for sh in shingles(text):
            m.update(sh.encode("utf-8"))
        minhashes[row["file"]] = m
        lsh.insert(row["file"], m)

    for name, m in minhashes.items():
        for other in lsh.query(m):
            if other != name:
                union(name, other)

    groups: dict[str, list[str]] = {}
    for row in rows:
        if row["file"] in minhashes:
            groups.setdefault(find(row["file"]), []).append(row["file"])
    # канонический ключ группы — минимальное имя
    canonical = {min(members): members for members in groups.values()}
    file_to_group = {}
    file_to_split = {}
    for key, members in canonical.items():
        split = group_split(key)
        for name in members:
            file_to_group[name] = key
            file_to_split[name] = split

    out_rows = []
    for row in rows:
        name = row["file"]
        if name not in file_to_group:
            continue
        out_rows.append({**row, "group": file_to_group[name], "split": file_to_split[name]})
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "group", "split", "source", "provenance", "intent"])
        writer.writeheader()
        writer.writerows(out_rows)

    summary: dict = {"n_files": len(out_rows), "n_groups": len(canonical), "splits": {}}
    for split in ("train", "validation", "test"):
        part = [r for r in out_rows if r["split"] == split]
        summary["splits"][split] = {
            "n": len(part),
            "sources": {s: sum(1 for r in part if r["source"] == s) for s in sorted({r["source"] for r in part})},
            "intent": {k: sum(1 for r in part if r["intent"] == k) for k in sorted({r["intent"] for r in part})},
        }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    text = SPLITS.read_text(encoding="utf-8")
    block = (
        "email_group_splits:\n"
        "  name: email-bench-group-v1\n"
        "  seed: 42\n"
        "  method: minhash-lsh-0.7-components-3wordgram\n"
        "  file: data/bench_groups.csv\n"
        "  note: сплит по группам near-dup (не по строкам); бенчмарк локальный\n"
    )
    if "email_group_splits:" not in text:
        SPLITS.write_text(text.rstrip() + "\n" + block, encoding="utf-8")

    MD.write_text(
        "# Сплит по группам near-dup (SPEC §5)\n\n"
        f"Файлов: {len(out_rows)}; групп: {len(canonical)}.\n\n"
        + "\n".join(
            f"- **{split}**: {summary['splits'][split]['n']} писем; источники {summary['splits'][split]['sources']}"
            for split in ("train", "validation", "test")
        )
        + "\n\nМетод: MinHash/LSH (порог 0.7) по 3-граммам слов темы+тела; группа целиком в один сплит.\n"
        "Файл разметки: `data/bench_groups.csv`; метаданные — `data/splits.yaml` (email_group_splits).\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
