"""Сводный JSON по каталогу .eml (batch summary).

Запуск:
    python scripts/catalog_summary.py --dir data/case/emails --out summary.json
    python scripts/catalog_summary.py --dir samples --limit 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.catalog import summarize_directory  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="каталог с .eml (рекурсивно)")
    parser.add_argument("--out", type=Path, default=None, help="файл summary.json")
    parser.add_argument("--limit", type=int, default=None, help="максимум писем")
    args = parser.parse_args(argv)
    summary = summarize_directory(args.dir, limit=args.limit)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(
            f"summary: {args.out}; обработано {summary['processed']}/{summary['total_files']}, "
            f"ошибок {summary['errors_count']}, ai {summary['ai_count']}, human {summary['human_count']}"
        )
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
