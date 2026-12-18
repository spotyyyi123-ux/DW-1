"""HTML-версия отчёта за 18.12.2026 (docs/notes/report-2026-12-18.md).

Запуск: python scripts/make_daily_site.py
Выход: reports/report-2026-12-18.html
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_final_site import render  # noqa: E402

SOURCE = ROOT / "docs" / "notes" / "report-2026-12-18.md"
OUT = ROOT / "reports" / "report-2026-12-18.html"


def build() -> str:
    body = render(SOURCE.read_text(encoding="utf-8").splitlines())
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DW-1 — отчёт за 18.12.2026</title>
<style>
body {{ margin:0; padding:32px; background:#f3f5f8; color:#1f2937; font-family:Arial,sans-serif; }}
main {{ max-width:1150px; margin:auto; background:#fff; border:1px solid #dce2ea; border-radius:12px; padding:32px; }}
h1 {{ font-size:28px; margin:0 0 10px; }}
h2 {{ font-size:21px; border-bottom:2px solid #dce2ea; padding-bottom:8px; margin-top:30px; }}
h3 {{ font-size:17px; }}
table {{ width:100%; border-collapse:collapse; font-size:14px; margin:12px 0; }}
th,td {{ padding:8px; border-bottom:1px solid #e5e9ef; text-align:left; vertical-align:top; }}
th {{ background:#f5f7fa; }}
code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; }}
pre {{ background:#0f172a; color:#e2e8f0; padding:14px; border-radius:8px; overflow:auto; }}
ul {{ margin:8px 0; }}
</style></head><body><main>
<p style="color:#6b7280;font-size:13px">DW-1 · отчёт за 18.12.2026 · сформировано {datetime.now():%d.%m.%Y %H:%M}</p>
{body}
</main></body></html>"""


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"HTML-отчёт: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
