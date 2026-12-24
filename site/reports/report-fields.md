# Отчёт DW-1 (JSON) — поля, порог и сводка по каталогу

`/v1/analyze`, `/v1/ui/demo` и CLI `python -m dw1 <file.eml>` возвращают Evidence JSON v1
**плюс** поля отчёта приёмки (п. 4.1.6). Две оси (`ai_provenance`, `intent`) и
позлементные сигналы сохраняются.

## Поля отчёта

| Поле | Значение |
|---|---|
| `report_version` | `dw1-report-v1` |
| `file_id` | `message_id` (sha256 сырого письма[:16]) |
| `file_name` | имя исходного файла/источника |
| `metadata` | `from`, `to`, `subject`, `date`, `source` |
| `overall_ai_index` | вероятность ИИ-генерации текста (features-модель; иначе — fallback по фузии) |
| `verdict` | **бинарный вердикт по порогу**: «Сгенерировано ИИ (AI-Generated)» / «Написано человеком (Human-Written)» / «Недостаточно данных» |
| `verdict_code` | `ai` / `human` / `insufficient_data` |
| `threshold` | порог вердикта (из настроек или калибровки) |
| `threshold_source` | `env` / `calibration` / `default` |
| `ai_zones_detected` | элементы письма с признаками ИИ (`body_text`, …) |
| `zones` | зоны: `element`, `length`, `text_ai_probability`, `sentence_scores`, **`ai_char_intervals`** — символьные границы `[start, end)` |
| `method` | `dw1-evidence-v1 + features_span_v1 (DoctorWeb1-adapted)` |
| `explanation` | объяснение по-русски (индекс, порог, вердикт, число фрагментов) |
| `reasons` | причины по-русски: оси, топ-вклады признаков, контр-свидетельства |
| `feature_contributions` | вклад признаков документной модели (логит) |
| `sentence_scores` | вероятности ИИ по предложениям с границами |
| `key_signals` | значения признаков документной модели |
| `language` | `ru` / `en` (по доле кириллицы) |
| `assessment_status` | `ok` / `insufficient_data` |
| `axes` | `ai_provenance` и `intent` (label, confidence, calibrated_confidence) |

`features_span_v1` — адаптированный из `lexndra/DoctorWeb1` детектор
(sentence TF-IDF + document LR); модель и калибровка:
`reference/doctorweb1_v1/models/`. Метрики — [`notes/dw1-v1-metrics.md`](notes/dw1-v1-metrics.md).

## Порог вердикта из настроек

Переменные окружения (или `.env`, см. `.env.example`):

- `DW1_VERDICT_THRESHOLD` — общий порог 0..1;
- `DW1_VERDICT_THRESHOLD_EN`, `DW1_VERDICT_THRESHOLD_RU` — по языку (приоритетнее);
- если не заданы — порог из калибровки features (`doc_threshold_by_lang`), иначе 0.5.

## Сводный JSON по каталогу

```powershell
python scripts\catalog_summary.py --dir data\case\emails --out summary.json
# или
python scripts\catalog_summary.py --dir samples --limit 10
```

`summary.json`: `directory`, `method`, `threshold_by_lang`, `threshold_source`,
`total_files`, `processed`, `errors_count`, `ai_count`, `human_count`, `by_verdict`,
`by_language`, `by_folder`, `mean_overall_ai_index`, `elapsed_seconds`,
`sec_per_email`, `errors`.

## Пример (сокращено)

```json
{
  "schema_version": "1.0",
  "message_id": "af2e2b6c82a8b32f",
  "fusion": {"ai_provenance": {"label": "human", "confidence": 0.3}, "intent": {"label": "phishing", "confidence": 0.8}},
  "report_version": "dw1-report-v1",
  "file_id": "af2e2b6c82a8b32f",
  "overall_ai_index": 0.12,
  "verdict": "Написано человеком (Human-Written)",
  "threshold": 0.3319,
  "zones": [{"element": "body_text", "ai_char_intervals": [[54, 107]], "sentence_scores": [{"start": 54, "end": 107, "prob": 0.18}]}],
  "method": "dw1-evidence-v1 + features_span_v1 (DoctorWeb1-adapted)",
  "language": "en",
  "assessment_status": "ok"
}
```

## Тесты

`tests/test_report.py`, `tests/test_catalog.py`; метрики DW1 v1 —
`tests/test_features_span.py`, `tests/test_reference_dataset.py`.
