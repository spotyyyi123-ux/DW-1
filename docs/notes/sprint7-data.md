# Sprint 7 · задача Алины: данные, лицензии и ai_polished

Аудит: 2026-12-18T06:31:20.903789+00:00. Сформировано `make eval DATA_AUDIT=1`.

## Что выполнено

- SHA-256 подтверждён для 35 файлов из datasheet в проверенных локальных папках.
- RAID test.csv: 672000 строк. MIT, закреплённая ревизия и SHA-256 в datasheet.
- RAID test содержит только id и generation, без gold-меток: локальные AUC/F1 на нём не вычислялись.
- Nazario: 16 публичных mbox, 8476 записей писем до дедупликации.
- Исходные корпуса не добавлены в Git. Изменения не переобучают детекторы и не меняют их пороги.

## Новые загрузки Sprint 7

| Набор / файл | Байт | Лицензия | Проверка |
|---|---:|---|---|
| raid/README.md | 3664 | MIT | verified_local |
| raid/test.csv | 1221088550 | MIT | verified_local |
| nazario/README.txt | 961 | CC-BY-4.0 | verified_local |
| nazario/LICENSE.txt | 18657 | CC-BY-4.0 | verified_local |
| nazario/20051114.mbox | 4071556 | CC-BY-4.0 | verified_local |
| nazario/phishing0.mbox | 3119972 | CC-BY-4.0 | verified_local |
| nazario/phishing1.mbox | 4191770 | CC-BY-4.0 | verified_local |
| nazario/phishing2.mbox | 10420294 | CC-BY-4.0 | verified_local |
| nazario/phishing3.mbox | 20067215 | CC-BY-4.0 | verified_local |
| nazario/phishing-2015 | 8815568 | CC-BY-4.0 | verified_local |
| nazario/phishing-2016 | 12578274 | CC-BY-4.0 | verified_local |
| nazario/phishing-2017 | 11352450 | CC-BY-4.0 | verified_local |
| nazario/phishing-2018 | 8775701 | CC-BY-4.0 | verified_local |
| nazario/phishing-2019 | 5211476 | CC-BY-4.0 | verified_local |
| nazario/phishing-2020 | 5826445 | CC-BY-4.0 | verified_local |
| nazario/phishing-2021 | 2719946 | CC-BY-4.0 | verified_local |
| nazario/phishing-2022 | 4775954 | CC-BY-4.0 | verified_local |
| nazario/phishing-2023 | 7763704 | CC-BY-4.0 | verified_local |
| nazario/phishing-2024 | 15457816 | CC-BY-4.0 | verified_local |
| nazario/phishing-2025 | 18769863 | CC-BY-4.0 | verified_local |

Nazario — публичные старые mbox и годовые 2015–2025. Это не непрерывная ежегодная серия 2005–2025: отдельных 2008–2014 в каталоге нет; private-phishing4 исключён. Архивы могут перекрываться. Новые письма не включены автоматически в bench/train/test.

## Отложенные источники

- **raid-train-extra** — not_downloaded; MIT. Только test.csv входит в Sprint 7. Train 11 779 491 051 байт и extra 3 707 337 095 байт не помещаются с резервом на текущем диске. Streaming не выполнялся. [Источник](https://huggingface.co/datasets/liamdugan/raid/tree/865cac74188466cb0c3b7574a10204007b57a459).
- **enron-full** — not_downloaded; на проверке. Нет подтверждённого разрешения проекта на полный корпус; приватность реальных людей. Наличие Enron в bench тимлида не означает загрузку полного архива. В облако не передавался. [Источник](https://www.cs.cmu.edu/~enron/).
- **genimage-sd14** — not_downloaded; CC-BY-NC-SA-4.0 + дополнительные условия; только некоммерческое использование. Опциональная image-ветка, объём порядка 10–20 ГБ превышает свободное место. Проверен оригинальный файл License: некоммерческое использование с дополнительными условиями. Применимость в продукте Doctor Web отдельно не согласована. [Источник](https://github.com/GenImage-Dataset/GenImage).
- **semeval8-subtask-c** — not_downloaded; на проверке (зеркало заявляет Apache-2.0). GitHub API вернул HTTP 451 Repository access blocked / dmca 2026-12-18. HF-зеркало d0rj доступно, но его метаданные не снимают вопрос прав на исходное содержимое. Сырые данные зеркала не загружались. [Источник](https://github.com/mbzuai-nlp/SemEval2024-task8).
- **nazario-private-phishing4** — not_downloaded; CC-BY-4.0 (публичный каталог). Архив с префиксом private исключён до отдельной проверки приватности. Загружены остальные публичные mbox, а не непрерывная ежегодная серия 2005–2025. [Источник](https://monkey.org/~jose/phishing/).

## ai_polished: эвристика, не оценена

Фактическое правило в `body_text`: `0.50 <= ai_score <= 0.65 and typo_count == 0`. Оценка ai_score складывается из длины предложений, разнообразия слов, пунктуации и опечаток. Это не обученный классификатор редактирования ИИ; confidence не является калиброванной вероятностью такого редактирования.

При наличии TF-IDF-модели происхождения или внешнего/CPU-детектора итоговое предсказание происхождения заменяет эвристику. Эти детекторы бинарные и не подтверждают отдельное качество класса ai_polished. Ось intent не менялась.

**Precision / recall / F1 для ai_polished не измерены (`null`).** Отсутствие результата не заменяется нулём или метриками binary human-vs-AI.

### Почему не использован SemEval C

Нет проверенного лицензированного gold для редактирования человеческого текста ИИ. SemEval C размечает границу human→machine, а не факт стилистического редактирования; метрика на нём была бы только прокси.
Оригинальный GitHub вернул HTTP 451 (DMCA); доступное HF-зеркало [d0rj](https://huggingface.co/datasets/d0rj/SemEval2024-task8) заявляет Apache-2.0, но права на исходные данные требуют уточнения. По правилу проекта набор не скачивался.

### Протокол будущей проверки

1. Получить разрешённый корпус: исходный человеческий текст + его ИИ-редакция; негативы — человек без редактирования и полностью ИИ-тексты. Нужны происхождение, модель/способ редактирования, язык и лицензия. Не выводить gold из стиля или текущего детектора.
2. Разделить train/validation/test по исходным текстам и near-duplicate/кампаниям: оригинал и все редакции должны оставаться в одном split.
3. Зафиксировать правило до test; оценить как отдельный класс: precision, recall, F1, support, долю unknown и матрицу ошибок; при калибровке использовать только validation. Указать, оценена ли эвристика отдельно или весь pipeline с модельными переопределениями.
4. SemEval C после уточнения прав — только дополнительная прокси-проверка смешанного текста human→machine. Не выдавать её за оценку редактирования писем ИИ.

## Реестр и воспроизведение

`data/datasheet.csv` хранит историю загрузок и отдельные строки status=not_downloaded. not_found_local означает отсутствие файла в проверенных папках, а не опровержение загрузки на машине другого участника. seven-phishing и Enron остаются «на проверке»; узкое ранее выданное разрешение на BCubed не распространяется на остальные задачи.

```text
python scripts/fetch_sprint7_data.py raid
python scripts/fetch_sprint7_data.py nazario
make eval DATA_AUDIT=1 PY=python
# Без make (Windows / Linux / macOS):
python scripts/evaluate_sprint7_data.py
# Для старых загрузок: добавить --raw-root <путь-к-data/raw> (можно несколько).
```

Артефакт аудита: `data/runs/sprint7/data/audit.json` (без текстов писем). Снимок — `docs/notes/sprint7-data-audit.json`. Здесь нет новых предсказаний классификатора: это аудит данных, не прогон качества модели.

## Общая ручная разметка BCubed

Отдельная задача Жеки + Алины + Евы требует независимых человеческих ответов. Агент не создаёт их вместо разметчиков; состояние и пакет — в ветке `w3/sprint7-human-gold` / PR #22. Результат BCubed здесь не заявляется.
