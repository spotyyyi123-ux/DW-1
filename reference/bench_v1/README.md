# Внешний бенчмарк B1 (публичная часть)

Файлы `train.jsonl`, `val.jsonl`, `test.jsonl`, `manifest.json`, `schema.json` — публичная часть
внешнего бенчмарка B1 для оценки частичной генерации и локализации фрагментов.
Используется в проекте как референс; файлы скопированы без изменений (SHA-256 — в `manifest.json`).

- В файлах только публичная часть; приватная часть (144 тестовых письма) отсутствует.
- Источники данных: Enron AESLC, Enron newsletters, LLMTrace (Apache-2.0), синтетическая генерация.
- Модели `models/feature_model.json`, `models/calibration.json`, `models/training_params.json` —
  внешние веса features-детектора (sentence TF-IDF + document LR).
