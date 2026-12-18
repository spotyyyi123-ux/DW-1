"""Экспорт SOC-фидбека из SQLite в JSONL-датасет (для дообучения).

Запуск: python scripts/export_feedback.py --out data/runs/feedback/feedback.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.api.store import export_feedback  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/runs/feedback/feedback.jsonl"))
    args = ap.parse_args()
    count = export_feedback(args.out)
    print(f"экспортировано записей фидбека: {count} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
