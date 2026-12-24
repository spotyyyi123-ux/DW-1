# Датасет DW1 v1 (публичная часть) — описание

Внешний референс-бенчмарк команды `lexndra/DoctorWeb1`, перенесённый в проект с
разрешения авторов (см. [`NOTICE.md`](../../reference/doctorweb1_v1/NOTICE.md)).
Файлы: `reference/doctorweb1_v1/{train,val,test}.jsonl` + `manifest.json` + `schema.json`.

| Сплит | Записей | human | ai | mixed | где mixed с интервалами |
|---|---:|---:|---:|---:|---:|
| train | 9189 | 3873 | 2693 | 2623 | 2623 |
| val | 1886 | 814 | 542 | 530 | 530 |
| test | 1903 | 816 | 554 | 533 | 533 |

Тест (публичная часть): en/human 566, ru/human 250, en/ai 304, ru/ai 250,
en/mixed 284, ru/mixed 249.

## Поля (schema v1.0)

`id`, `group_id` (сплит по группам — без утечки near-dup), `subject`, `text`,
`label` (1 = ИИ полностью/частично, 0 = человек), `label_name` (human/ai/mixed),
`generation_method` (human / full / partial_rewrite / partial_insert /
partial_append / variation / external_ai / external_mixed), `generator_model`,
`language` (ru/en), `email_type` (corporate/marketing/text), `source`,
`ai_zones`, **`ai_char_intervals`** ([start, end) в поле `text`), `split`.

Источники: `enron_aeslc`, `enron_newsletters`, `llmtrace_detection`
(Apache-2.0), `dw1_generated`.

## Метрики, которые считаются на этом наборе

(определения — как в `src/evaluation/tz_metrics.py` проекта DoctorWeb1, с атрибуцией):

- `roc_auc_partial` — ROC-AUC на подмножестве **human vs mixed** (частично
  сгенерированные), порог приёмки ≥ 0.70;
- `char_f1_partial` / `char_prf` — микро-P/R/F1 по **непробельным символам**
  против `ai_char_intervals` на mixed-записях, порог ≥ 0.60;
- `fpr_human` (≤ 0.20) и `fpr_marketing` (легит-рассылки, ≤ 0.20);
- ROC-AUC (≥ 0.70), F1 на калиброванном пороге (≥ 0.70), FPR по языкам,
  bootstrap-CI.

## Воспроизведение

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts\evaluate_dw1_v1.py
```

Скрипт загружает адаптированный features-детектор (веса
`reference/doctorweb1_v1/models/feature_model.json`, sentence TF-IDF + document LR)
и считает метрики на `reference/doctorweb1_v1/test.jsonl`; результаты —
[`dw1-v1-metrics.md`](dw1-v1-metrics.md) и `data/runs/dw1_v1/metrics.json`.

## Результат (на публичном test, 1903 записи)

| Метрика | Значение | Порог | Статус |
|---|---:|---:|:---:|
| ROC-AUC | 0.896 | ≥ 0.70 | PASS |
| F1 (калиброванный порог) | 0.837 | ≥ 0.70 | PASS |
| FPR human | 0.167 | ≤ 0.20 | PASS |
| FPR marketing | 0.021 | ≤ 0.20 | PASS |
| ROC-AUC partial (mixed vs human) | **0.832** | ≥ 0.70 | PASS |
| char F1 (mixed) | **0.718** | ≥ 0.60 | PASS |
| zone recall | 0.971 | — | — |
