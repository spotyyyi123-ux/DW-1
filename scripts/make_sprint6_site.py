"""Собирает наглядный HTML-отчёт по Sprint 6 (одним файлом).

Вход: data/runs/sprint6 (лидерборд, images, attacks), reports/sprint6-ru,
      reports/sprint5-qr, data/runs/sprint3/campaigns/eval.
Выход: reports/sprint6-site.html.

Запуск: python scripts/make_sprint6_site.py
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "sprint6-site.html"


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default if default is not None else {}


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def ru_rows() -> str:
    m = read_json(ROOT / "reports/sprint6-ru/metrics.json", {})
    labels = {
        "sprint5_qwen_isotonic": "Sprint 5 Qwen isotonic",
        "tfidf_ru": "TF-IDF RU",
        "qwen_platt": "Qwen Platt",
        "ensemble_tfidf_qwen": "ensemble TF-IDF+Qwen",
        "rubert_ru": "RuBERT RU",
        "ensemble_rubert_tfidf_qwen": "ensemble RuBERT+TF-IDF+Qwen",
    }
    out = ""
    for key, label in labels.items():
        c = (m.get("metrics") or {}).get(key) or {}
        if not c:
            continue
        bold = " style='font-weight:bold'" if key in ("tfidf_ru", "ensemble_rubert_tfidf_qwen") else ""
        out += (
            f"<tr{bold}><td>{label}</td><td>{fmt(c.get('roc_auc'))}</td>"
            f"<td>{fmt(c.get('ece'))}</td><td>{fmt(c.get('f1'))}</td></tr>"
        )
    v5 = read_json(ROOT / "reports/ru-v5/coat-lexical-large.metrics.json", {})
    cell = (v5.get("test") or {}).get("lexical") or {}
    if cell:
        out += (
            f"<tr style='font-weight:bold'><td>RU v5 лексический ансамбль (CoAT, 110k)</td>"
            f"<td>{fmt(cell.get('roc_auc'))}</td><td>—</td>"
            f"<td>{fmt(cell.get('f1_at_0_5'))}</td></tr>"
        )
    return out


def images_rows() -> str:
    m = read_json(ROOT / "data/runs/sprint6/images/metrics.json", {})
    out = ""
    for r in m.get("metrics", []):
        v2, v3 = r.get("v2") or {}, r.get("v3") or {}
        out += (
            f"<tr><td>{r.get('attack')}</td>"
            f"<td>{fmt(v2.get('auc'))} → <b>{fmt(v3.get('auc'))}</b></td>"
            f"<td>{fmt(v2.get('f1'))} → {fmt(v3.get('f1'))}</td>"
            f"<td>{fmt(v2.get('ece'))} → {fmt(v3.get('ece'))}</td></tr>"
        )
    return out


def attacks_rows() -> str:
    p = read_json(ROOT / "data/runs/sprint6/attacks/partial_eval.json", {})
    out = ""
    for r in p.get("rows") or []:
        out += (
            f"<tr><td>{r['attack']}</td><td>{r['n']}</td>"
            f"<td>{fmt(r.get('prov_tpr'))}</td><td>{fmt(r.get('intent_tpr'))}</td>"
            f"<td>{fmt(r.get('intent_fpr'))}</td></tr>"
        )
    return out


def board_rows() -> str:
    board = read_json(ROOT / "data/runs/sprint6/metrics_board.json", [])
    out = ""
    for r in board:
        if "auc" in r:
            val = f"AUC {fmt(r.get('auc'))} · F1 {fmt(r.get('f1'))} · ECE {fmt(r.get('ece'))}"
        elif "bcubed_f1" in r:
            val = f"BCubed F1 {fmt(r.get('bcubed_f1'))}"
        elif "accuracy" in r:
            val = f"{r.get('correct')}/{r.get('total')}"
        elif "intent_drop_pp" in r:
            val = f"intent {fmt(r.get('intent_tpr'))} · −{r.get('intent_drop_pp')} п.п."
        else:
            val = f"деградация {r.get('degradation_pct')}%"
        out += f"<tr><td>{r.get('task')}</td><td>{r.get('method')}</td><td>{val}</td></tr>"
    return out


def build() -> str:
    return f"""<!DOCTYPE html>
<html lang="ru">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DW-1 — Sprint 6: максимизация метрик</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin:0; padding:32px; background:#f3f5f8; color:#1f2937; font-family:Arial,sans-serif; }}
main {{ max-width:1150px; margin:auto; }}
h1 {{ margin:0 0 6px; font-size:30px; }}
h2 {{ margin:34px 0 14px; font-size:21px; border-bottom:2px solid #dce2ea; padding-bottom:8px; }}
.badge {{ display:inline-block; background:#fef3c7; color:#92400e; border-radius:8px;
  padding:4px 12px; font-size:13px; font-weight:bold; margin-left:10px; }}
.muted {{ color:#6b7280; font-size:13px; }}
.card,.table-wrap {{ background:#fff; border:1px solid #dce2ea; border-radius:12px; padding:20px; margin-bottom:16px; }}
.grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:14px; }}
.stat {{ background:#fff; border:1px solid #dce2ea; border-radius:12px; padding:16px; }}
.stat .num {{ font-size:18px; font-weight:bold; color:#1d4ed8; }}
table {{ width:100%; border-collapse:collapse; font-size:14px; }}
th,td {{ padding:9px; border-bottom:1px solid #e5e9ef; text-align:left; vertical-align:top; }}
th {{ background:#f5f7fa; }}
.ok {{ color:#166534; font-weight:bold; }}
.warn {{ color:#b45309; font-weight:bold; }}
.bad {{ color:#b91c1c; font-weight:bold; }}
</style></head><body><main>
<h1>DW-1 — Sprint 6 «Максимизация метрик»<span class="badge">В РАБОТЕ · тег m6 позже</span></h1>
<p class="muted">Отчёт для проверяющего · {datetime.now():%d.%m.%Y} · репозиторий проекта</p>

<h2>Итоги по задачам</h2>
<div class="grid">
  <div class="stat"><div class="num">Алина — RU v4 + ансамбль</div>
    <ul><li><span class="ok">Сделано:</span> TF-IDF RU, Qwen, RuBERT, 3 ансамбля</li>
    <li><span class="warn">Предел:</span> основной ансамбль AUC 0.603/ECE 0.075;
    TF-IDF формально проходит (0.661/0.047), но CI включает 0</li></ul></div>
  <div class="stat"><div class="num">Ева — атаки v2</div>
    <ul><li><span class="ok">Локально:</span> 390 писем, 7 скриптовых атак</li>
    <li><span class="bad">Не сделано:</span> LLM-перефраз (нет генератора);
    критерий 600 не проверен</li></ul></div>
  <div class="stat"><div class="num">Жека — Images v3</div>
    <ul><li><span class="ok">Критерий выполнен:</span> resize25 AUC 0.857 (цель 0.85)</li>
    <li><span class="ok">AUC/F1 выросли во всех 8 условиях</span></li>
    <li><span class="warn">Отложено:</span> human-gold BCubed</li></ul></div>
  <div class="stat"><div class="num">Сергей — metric booster</div>
    <ul><li><span class="ok">Стекинг:</span> AUC 1.000, F1 1.000, ECE 0.051</li>
    <li><span class="ok">Лидерборд, лицензионный пакет атак, models.json</span></li>
    <li><span class="warn">Осталось:</span> сайт/тег m6</li></ul></div>
</div>

<h2>RU v4: результаты</h2>
<div class="table-wrap"><table>
<thead><tr><th>Метод</th><th>AUC</th><th>ECE</th><th>F1</th></tr></thead>
<tbody>{ru_rows()}</tbody></table></div>
<p class="muted">n test = 158. CI разности AUC включает 0 — убедительного роста нет.
RU-почта не проверена: нет лицензированных русских писем.</p>

<h2>Images v3: до/после (CIFAKE, 400 test-оригиналов)</h2>
<div class="table-wrap"><table>
<thead><tr><th>Условие</th><th>AUC</th><th>F1</th><th>ECE</th></tr></thead>
<tbody>{images_rows()}</tbody></table></div>
<p class="muted">resize25 — цель 0.85 достигнута (0.857); ECE улучшился на resize25/crop80,
ухудшился на JPEG. Human-gold BCubed отложен.</p>

<h2>Атаки v2: локальная часть (390 писем)</h2>
<div class="table-wrap"><table>
<thead><tr><th>Атака</th><th>n</th><th>Prov TPR</th><th>Intent TPR</th><th>Intent FPR</th></tr></thead>
<tbody>{attacks_rows()}</tbody></table></div>
<p class="muted">7 скриптовых атак × 4 силы; порог из clean validation (FPR≤1%).
LLM-перефраз не выполнен — полная таблица и критерий 600 не проверены.</p>

<h2>Сводный лидерборд</h2>
<div class="table-wrap"><table>
<thead><tr><th>Задача</th><th>Метод</th><th>Показатель</th></tr></thead>
<tbody>{board_rows()}</tbody></table></div>

<h2>Где мы относительно конца проекта</h2>
<div class="card">
<table>
<thead><tr><th>Этап</th><th>Статус</th></tr></thead>
<tbody>
<tr><td>Sprint 1 — пайплайн, кампании, бейзлайн</td><td class="ok">закрыт (m1)</td></tr>
<tr><td>Sprint 2 — калибровка, Fast-DetectGPT, атаки, FP 0%</td><td class="ok">закрыт (m2)</td></tr>
<tr><td>Sprint 3 — RU-калибровка, QR v2, images, BCubed (прокси), сравнение детекторов</td><td class="ok">закрыт (m3)</td></tr>
<tr><td>Sprint 4 — внешняя валидация, отчёт, шпаргалка</td><td class="ok">смержено (тег m4 не ставился)</td></tr>
<tr><td>Sprint 5 — RU v3, QR v2, images v2, human-gold инфраструктура</td><td class="ok">смержено (тег m5 не ставился)</td></tr>
<tr><td>Sprint 6 — RU v4, images v3, атаки v2 (локально), стек</td><td class="warn">в работе</td></tr>
<tr><td>Финальный отчёт/защита, тег m6, репозиторий private</td><td class="bad">не сделано</td></tr>
</tbody></table>
<p class="muted">Осталось до конца проекта: (1) LLM-перефраз для полной таблицы атак;
(2) human-gold BCubed; (3) фиксация предела RU; (4) проверка на реальной почте
(вне публичного бенчмарка); (5) финальный отчёт + презентация + теги m4/m5/m6;
(6) перевести репозиторий в private.</p>
</div>

<h2>Ограничения</h2>
<div class="card"><ul>
<li>RU: метод не достиг цели; CI включает 0; RU-письма не проверены.</li>
<li>Images: CIFAKE-поднабор (32×32, один генератор), не «дикие» вложения; human BCubed нет.</li>
<li>Атаки: только скриптовые преобразования; LLM-перефраз не выполнен; 600 писем не проверено.</li>
<li>Стекинг на письмах: test 23 письма, доменный конфаунд — оценка оптимистична.</li>
<li>BCubed — прокси-gold (TF-IDF cosine), не ручная разметка.</li>
</ul></div>

<h2>Как воспроизвести</h2>
<div class="card">
<code>make eval LLM=6</code> — RU v4 (нужны скоры вне Git)<br>
<code>make eval IMAGES_V3=1</code> — Images v3<br>
<code>python scripts/attacks_v2_partial.py</code> — локальная часть атак v2<br>
<code>python scripts/metrics_board.py</code> — лидерборд<br>
<code>python scripts/make_sprint6_site.py</code> — этот отчёт
</div>
</main></body></html>
"""


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(), encoding="utf-8")
    print(f"сайт-отчёт готов: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
