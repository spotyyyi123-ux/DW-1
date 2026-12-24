# DW1 v1 (публичная часть) — внешний референс-датасет

- **Источник:** https://github.com/lexndra/DoctorWeb1, каталог `data/dataset/v1/`
  (снимок `main` = `c6b39c0`, 2026-12-25).
- **Авторство:** команда проекта DoctorWeb1 (`lexndra` и участники).
- **Разрешение:** использование материалов проекта получено от авторов
  (подтверждено тимлидом DW-1 2026-12-25).
- **Лицензия:** отдельного файла LICENSE в исходном репозитории на снимке нет; данные
  собраны из Enron AESLC, Enron newsletters (corbt/enron-emails), LLMTrace detection
  (Apache-2.0) и собственной генерации. В этих файлах — только **публичная часть**
  (частная часть `private_customer_case`, 144 тестовых письма кейса Заказчика, в
  репозиторий не входит — см. `manifest.json`, `private_part`).
- **Изменения:** файлы `train.jsonl`, `val.jsonl`, `test.jsonl`, `manifest.json`,
  `schema.json` скопированы без изменений; SHA-256 совпадают с исходными
  (`manifest.json → sha256`).
- **Использование:** бенчмарк для метрик partial-generation ROC-AUC и char-level F1
  и обучение/валидация features-детектора. При публикациях ссылаться на
  `https://github.com/lexndra/DoctorWeb1`.
- **Модели:** `models/feature_model.json`, `models/calibration.json`,
  `models/training_params.json` скопированы из `models/` того же репозитория
  (обучены авторами на train DW1 v1, пороги — на val); код адаптирован в
  `src/dw1/models/features_span.py`, `span_text.py`, `span_types.py`,
  `src/dw1/eval/dw1_v1_metrics.py`.
