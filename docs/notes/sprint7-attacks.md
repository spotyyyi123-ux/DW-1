# Sprint 7, задача 2 — вклад Fast-DetectGPT

Совпали все 185 оценённых писем. Исходные части Sprint 3: 131 train, 31 validation, 23 test.

| Ось | Вариант | n | ROC-AUC | F1 при 0,5 | ECE |
|---|---|---:|---:|---:|---:|
| provenance | full | 23 | 1.0000 | 1.0000 | 0.0511 |
| provenance | no_curvature | 23 | 1.0000 | 1.0000 | 0.1065 |
| intent | full | 23 | не определён | 0.8780 | 0.2402 |
| intent | no_curvature | 23 | не определён | 0.8780 | 0.2402 |

На test Fast-DetectGPT изменил ECE provenance с 0.1065 до 0.0511. На validation направление обратное: 0.0585 без curvature и 0.0910 с curvature. Устойчивого улучшения калибровки эти две выборки не подтверждают.

На test для provenance 15 примеров с меткой ИИ и 8 с меткой human. Малый тест и различие источников по классам ограничивают переносимость оценки. Метка human у исторических писем Nazario — допущение корпуса.

На оси intent все 185 писем размечены как фишинг. ROC-AUC требует обоих классов. F1 описывает этот положительный набор, а ECE отражает средний дефицит уверенности на положительном классе. Для оценки ложных срабатываний и калибровки нужен набор с обоими классами.

Обе версии используют одну замороженную intent-модель. Для provenance две логистические головы обучены на одном train: full получает TF-IDF и сырую оценку Fast-DetectGPT, no_curvature получает только TF-IDF. Порог 0,5 фиксирован. Validation и test использованы только для оценки. У входов сверены идентификаторы, метки, нормализованные и точные хэши относительно истории обучения замороженных моделей.

Когорту составляют LLMGen-Phishing (Apache‑2.0) и Nazario (CC BY 4.0). Локальный вывод: `predictions.parquet`, `metrics.json` и этот отчёт. В Git опубликованы только агрегаты. См. [протокол Sprint 3](../../reports/sprint3-llm/report.md).

## Внешний LLM-перефраз

Подтверждённого внешнего результата для пакета из 390 писем пока нет. Доступен [локальный прогон Sprint 6](sprint6-attacks-partial.md). Проверка внешнего перефраза и критерий на 600 письмах остаются открытыми. Локальное CUDA-окружение и smoke-прогон на машине тимлида описаны в [local-llm-paraphrase.md](local-llm-paraphrase.md); это не внешний результат и не метрика проекта.

## Воспроизведение

Взять оригинальный `email_scores.parquet` Sprint 3, `bench_licensed.zip` и манифест с двумя замороженными моделями из доверенного командного архива Sprint 6.

```bash
make eval ABLA_CURVATURE=1 CURVATURE_SCORES=/path/email_scores.parquet CURVATURE_BENCH=/path/bench_licensed.zip CURVATURE_MODELS=/path/models/models.json
```

На Windows можно использовать вызов `python scripts/evaluate_sprint7_curvature.py` с аргументами из Makefile.
