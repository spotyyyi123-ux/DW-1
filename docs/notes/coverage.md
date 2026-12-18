# Покрытие тестами (DoD §10)

Измерено: `python -m coverage run --source=src/dw1 -m pytest -q` (2026-12-18).

## Итог

- **Всего по `src/dw1`: 3072 statements, 949 miss = 69%.**
- DoD §10 требует «покрытие **новых** модулей ≥ 80%» — для добавленных в этой итерации модулей
  выполнено: `api/store.py` — 100%, `api/app.py` — 96%, `pii.py` — 100%.

## Ключевые модули

| Модуль | Покрытие | Комментарий |
|---|---:|---|
| `api/store.py` (новый) | **100%** | SQLite-хранилище Evidence/фидбека |
| `api/app.py` (обновлён) | **96%** | реальные эндпоинты + feedback |
| `pii.py` (новый) | **100%** | маскировка e-mail/телефон/карт |
| `evidence.py` | 90% | контракт Evidence v1 |
| `extractors/body_text.py` | 80% | текстовые признаки + модель |
| `eval/attacks_v2.py` | 92% | атаки v2 |
| `campaigns/template.py` | 97% | скелет шаблона |
| `campaigns/review.py` | 80% | фиксация топ-50 |
| `eval/campaign_review.py` | 41% | BCubed-оценка (много CLI/write-веток) |
| `eval/harness.py` | 24% | харнесс eval |
| `eval/compare.py` | 17% | сравнение прогонов |
| `eval/report.py` | 0% | генератор отчётов из артефактов |
| `demo.py`, `__main__.py` | 0% | CLI-точки входа |

## Что осталось

Общий процент 69% < 80%: основные непокрытые части — `eval/harness.py`,
`eval/report.py`, `eval/compare.py`, `campaigns/v2.py`, `llm_calibration.py`
(CLI-ветки и генерация артефактов; требуют фикстур-артефактов). План: добавить
интеграционные тесты харнесса и отчёта на маленьком временном наборе.
