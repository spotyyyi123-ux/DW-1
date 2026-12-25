"""Финальный сайт-отчёт: рендерит final-report.md + tz-readiness.md в один HTML.

Запуск: python scripts/make_final_site.py
Выход: reports/final-site.html
"""
from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ROOT / "docs" / "notes" / "final-report.md",
    ROOT / "docs" / "notes" / "tz-readiness.md",
]
OUT = ROOT / "reports" / "final-site.html"


def inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    return text


def render(lines: list[str], prefix: str = "") -> str:
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            i += 1
            continue
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            rows = [r.strip("|").split("|") for r in block]
            body = [r for r in rows[1:] if not re.match(r"^[\s:|-]+$", "|".join(r))]
            table = ["<table><thead><tr>" + "".join(f"<th>{inline(c.strip())}</th>" for c in rows[0]) + "</tr></thead><tbody>"]
            for r in body:
                table.append("<tr>" + "".join(f"<td>{inline(c.strip())}</td>" for c in r) + "</tr>")
            table.append("</tbody></table>")
            out.append("".join(table))
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{inline(lines[i][2:].strip())}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level + (1 if prefix else 0)}>{inline(line.lstrip('#').strip())}</h{level + (1 if prefix else 0)}>")
            i += 1
            continue
        if not line.strip():
            i += 1
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "- ", "|", "```")):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(para)) + "</p>")
    return "\n".join(out)


def build() -> str:
    parts = []
    for index, path in enumerate(SOURCES):
        text = path.read_text(encoding="utf-8")
        parts.append(render(text.splitlines(), prefix="#" if index == 0 else "##"))
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DW-1 — итоговый отчёт</title>
<style>
body {{ margin:0; padding:32px; background:#f3f5f8; color:#1f2937; font-family:Arial,sans-serif; }}
main {{ max-width:1150px; margin:auto; background:#fff; border:1px solid #dce2ea;
  border-radius:12px; padding:32px; }}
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
<p style="color:#6b7280;font-size:13px">Отчёт для проверяющего · {datetime.now():%d.%m.%Y} · репозиторий проекта</p>
{''.join(parts)}
</main></body></html>"""


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"финальный сайт: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
