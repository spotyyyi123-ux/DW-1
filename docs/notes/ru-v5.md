# RU v5 · Что изменено и как запускать

Задание Sprint 6 уже принято в main (PR 17). Нового спринта на 11.12.2026 нет.
Эта ветка — дополнительное улучшение по просьбе Алины с целью ROC-AUC ≥0.9.

## Решение

Вместо замороженных признаков прежнего RuBERT подключён детектор
[mini-frida](https://huggingface.co/toiletsandpaper/russian-ai-text-detector-mini-frida),
который автор дообучил непосредственно различать human/AI на русском LLMTrace.
MIT, revision `2dad4ea50f8b2c5eb3b08d64c2472ba52bab179c`.
Это использование готовой модели, а не наше обучение с нуля.
Авторская карточка и SHA-256 всех загруженных файлов сохраняются рядом с весами.

ONNX Runtime и tokenizers обеспечивают вывод на CPU в Windows, Linux и macOS.
Torch, transformers, GPU и Colab для обычного запуска не нужны.
После однократного скачивания файлы и тексты обрабатываются локально без сети.
Отдельный workflow `RU detector portability` проверяет движок и загружает настоящую
модель на всех трёх ОС. Тестовая мини-модель в unit-тестах — искусственная фикстура,
она не используется при расчёте научных метрик.

## Установка и пример

В активированном виртуальном окружении проекта команды одинаковы для всех ОС:

```console
python -m pip install -e ".[ru]"
python scripts/fetch_ru_detector.py
python -m dw1.models.ru_detector --text-file examples/ru_demo.txt
```

Если окружения ещё нет: `python -m venv .venv`.
Активация в Windows PowerShell: `.venv\Scripts\Activate.ps1`;
в macOS/Linux: `source .venv/bin/activate`.
Для команд разработки вместо extra `ru` установить `.[dev,ru]`.

Веса скачиваются в `data/models/ru-v5/` (около 130 МБ). Каталог исключён из Git.
Загрузчик использует закреплённую ревизию, не запускает код Hugging Face и не
загружает pickle/PyTorch-файлы. Проверка целостности выполняется перед загрузкой модели.
Измеренный Platt-калибратор из отчёта привязан к SHA-256 ONNX-файла.

Встроенный `BodyTextExtractor` автоматически находит этот каталог. Другой каталог
можно задать переменной `DW1_RU_MODEL_DIR`. Без весов сохраняется прежний маршрут.
Теперь детектор вычисляет оценку для **нового русского текста**, а не ищет его
хэш в таблице прошлых экспериментальных писем. Сигнал `ru_detector` попадает
в fusion как `ru-onnx`; калибратор TF-IDF к нему повторно не применяется.
Ось `intent` не меняется. На другом языке или при ошибке необязательного движка
используется прежний маршрут.

## Проверка качества

Сгенерированный [отчёт](../../reports/ru-v5/report.md) и
[метрики](../../reports/ru-v5/metrics.json) содержат отдельные таблицы:

- прежний CoAT test Sprint 6 — те же 158 текстов;
- 2000 текстов исходного LLMTrace test, по одному на тему.

Из LLMTrace исключены точные повторы исходных текстов и темы train/validation.
У модели был внешний автор: этот test знаком ему, поэтому проверка называется
репликацией heldout-результата, а не новым слепым тестом.
Калибровка — Platt на 1000 validation-текстах LLMTrace, для таблицы CoAT отдельно
на прежней CoAT validation. Никакой подгонки по test и замены CoAT на LLMTrace.
В рабочем детекторе используется только явно указанный калибратор LLMTrace.

Для воспроизведения нужны исходные CoAT и LLMTrace (оба Apache-2.0) и прежний
`benchmark.jsonl`/`qwen_scores.parquet` Sprint 6. Все данные остаются вне Git.

```console
python scripts/prepare_ru_holdout.py --raw data/raw/llmtrace
make eval RU=1 PY=python
```

В Windows без make: `python scripts/evaluate_ru_v5.py`.
В `data/runs/ru-v5/` должны лежать `coat.jsonl` (прежний benchmark),
`qwen_scores.parquet` и `llmtrace_holdout.parquet` из подготовки.
Результат: `predictions.parquet`, `metrics.json`, `calibration.json`, `report.md`.

## Дополнительное дообучение под CoAT

[Ноутбук](../../scripts/external/ru_v5_finetune.ipynb) запускает обучение на внешнем
CUDA GPU. Готовится 20 000 train-текстов, отдельная validation около 2000 и свежий
test 2000 из исходной validation CoAT. Старые 600 ID исключены из обучения.
Точные и приближённые межчастные повторы удаляются; исходные группы вариантов
CoAT неизвестны, поэтому полной гарантии отсутствия тематической утечки нет.
Первый этап: 3 эпохи, AdamW 2e-5 на 20 000 train. Затем 2 эпохи с lr=1e-5 на 60 000 train, начиная с первого checkpoint. Batch 16, 512 токенов; лучший шаг выбирается только по validation.
Экспорт ONNX предназначен для того же кроссплатформенного CPU-контура.
Сгенерированный результат: [adaptation_report.md](../../reports/ru-v5/adaptation_report.md).
Готовый LLMTrace-вариант остаётся умолчанием: CoAT-адаптация ухудшила перенос на современные LLMTrace-тексты.
Для CoAT-варианта нужен импортированный каталог `data/models/ru-v5-coat-large/`.

```console
python scripts/import_ru_adapted.py --archive ПУТЬ_К_60K_ZIP --sha256 ХЭШ_ИЗ_COLAB --out data/models/ru-v5-coat-large --benchmark data/runs/ru-v5-large/coat_fresh.parquet
python -m dw1.models.ru_detector --model-dir data/models/ru-v5-coat-large --text-file examples/ru_demo.txt
```

Для воспроизведения CoAT-подготовки сначала `python -m pip install datasketch==1.6.5`.
Это фиксирует приближённое удаление похожих строк между split: версия 2.0 может дать другой состав.

```console
python scripts/prepare_ru_v5.py --raw data/raw/coat/binary --out data/runs/ru-v5-large --cap 30000
make eval RU_ADAPT=1 PY=python
```

Без make: `python scripts/evaluate_ru_adaptation.py`, затем `python scripts/report_ru_v5.py`.
Оценка сверяет локальные ID/метки/split с архивом Colab, проверенным по SHA-256 до импорта.
Оба CPU-экспорта сравниваются на общей validation; только затем открываются test-метрики.
Старый CoAT даёт AUC выше 0.9, свежий тест остаётся ниже 0.9 — эти результаты не смешиваются.

## Границы результата

ROC-AUC 0.9 не означает 90% правильных ответов: accuracy, F1, ECE и FPR приведены
отдельно. Успех на LLMTrace не подтверждает успех на CoAT или настоящей почте.
Для коротких текстов и другого языка готовый маршрут может воздержаться от ответа.
Модель читает начало до 512 токенов и не локализует ИИ-вставки внутри длинного письма.
Вероятность ИИ не является вероятностью фишинга и не доказывает авторство человека.
Лицензированных RU-писем с подтверждённым происхождением нет — этот критерий открыт.
Весь командный проект не закрыт: в отчёте Sprint 6 остаются LLM-атаки и human gold.
