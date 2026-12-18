# Реестр источников и загрузок

Всё скачиваем в `D:\dw1\data\raw\<набор>\` и записываем строку в `data\datasheet.csv`
(что, откуда, лицензия). В git данные не кладём.

## Фактический статус — Sprint 7, 18 декабря 2026

Название в списке ниже не означает, что весь корпус скачан или участвовал в обучении.
Файлы, даты и SHA-256 — в `data/datasheet.csv`; строки без хэша и даты с
`status=not_downloaded` обозначают отложенные источники. Аудит проверяет локальные копии
по хэшу; история на машине тимлида отдельно отмечается как не проверенная локально.

| Источник | Что действительно есть / что осталось | Условия |
|---|---|---|
| LLMTrace, CoAT binary, HC3 EN, roft, LLMGen | Загрузки с файлами и хэшами зарегистрированы; проверяемые старые копии остаются в прежних локальных папках | Apache-2.0; HC3 — CC-BY-SA-4.0; roft — MIT |
| seven-phishing | Есть запись команды о test split; полного локального архива у Алины нет | **На проверке**, исходная метка `other`; узкое разрешение на BCubed см. ниже |
| Enron | Подвыборка в bench тимлида; **полный Enron не загружен** | **На проверке**; приватность, без общего разрешения на облачный экспорт |
| RAID | В Sprint 7 скачан **только test.csv**: 1 221 088 550 байт; поля id/generation **без gold-меток**. Train 11,78 ГБ и extra 3,71 ГБ не загружаются, streaming не выполнялся | MIT; revision `865cac74188466cb0c3b7574a10204007b57a459` |
| Nazario | Расширение с 2023–2025 на публичные старые mbox и годовые 2015–2025; точный список и проверенные счётчики — в отчёте | CC-BY-4.0; Jose Nazario, ссылка и атрибуция обязательны |
| GenImage SD1.4 | **Не загружен**: 10–20 ГБ, опциональный image-источник | [License](https://github.com/GenImage-Dataset/GenImage/blob/main/License): **CC-BY-NC-SA-4.0 + дополнительные условия**, только некоммерческое использование; применимость в продукте не согласована |
| SemEval-8 C | **Не загружен / права на проверке**: оригинальный GitHub возвращает HTTP 451 (DMCA); HF-зеркало доступно, но его Apache-метаданные не подтверждают права на всё содержимое | Не использовать зеркало как обход проверки прав |
| CIFAKE | В datasheet зарегистрированы манифесты image-подвыборок Sprint 5/6; это не подтверждение загрузки полного CIFAKE на этот ноутбук | MIT |
| SeqXGPT, Defactify_Image, NTIRE-RobustAI | Подтверждённой загрузки в проверенном реестре нет | Уточнить лицензии до загрузки |

RAID test — отложенный материал для проверки устойчивости, а не новые обучающие данные.
Nazario — фишинг; принадлежность письма человеку не доказана одной лишь лицензией или
названием корпуса. Архивы могут перекрываться: количество записей не равно числу уникальных тел.
Новые загрузки не включаются в существующие splits автоматически.

В каталоге Nazario нет непрерывного ряда файлов за каждый год 2005–2025: доступны
`20051114.mbox`, `phishing0.mbox`…`phishing3.mbox`, `phishing-2015`…`phishing-2025`.
`private-phishing4.mbox` не загружается до отдельной проверки приватности.
Поздние публичные архивы, по README автора, могут содержать неанонимизированные данные:
сырые письма не публикуются, экспорт производных наборов требует отдельной проверки.

`ai_polished` — **эвристика, не оценена**. SemEval C размечает переход human→machine,
а не непосредственно редактирование человеческого письма ИИ. Существующие binary AUC
не являются качеством класса `ai_polished`. Ограничение и протокол проверки:
[отчёт Sprint 7](notes/sprint7-data.md).

Загрузка и аудит (Windows / Linux / macOS, без GPU):

```text
python scripts/fetch_sprint7_data.py          # план, ничего не скачивает
python scripts/fetch_sprint7_data.py raid
python scripts/fetch_sprint7_data.py nazario
python scripts/evaluate_sprint7_data.py       # или make eval DATA_AUDIT=1
```

Загрузчик проверяет SHA-256, закрепляет RAID, оставляет минимум 1 ГиБ дискового резерва.
Nazario не версионируется upstream: повторная загрузка изменившегося файла со старым хэшем
останавливается для проверки. Для старых raw-папок аудит принимает повторяемый
`--raw-root <путь>`; сами многогигабайтные данные копировать не требуется.

## Тексты: человек vs ИИ

| Набор | Что даёт | Ссылка | Объём | Лицензия |
|---|---|---|---|---|
| **LLMTrace_classification** | human vs AI, **EN + RU**, свежий корпус 2025 | [HF](https://huggingface.co/datasets/iitolstykh/LLMTrace_classification) | ~3 ГБ | Apache-2.0 |
| **CoAT** | human vs AI, RU, 13 генераторов | [HF](https://huggingface.co/datasets/RussianNLP/coat) | 75 МБ | Apache-2.0 |
| **HC3 (EN)** | ChatGPT vs human, EN | [HF](https://huggingface.co/datasets/Hello-SimpleAI/HC3) | 74 МБ | CC-BY-SA-4.0 |
| **SemEval-2024 Task 8** (зеркало d0rj) | human vs AI; C — граница human→machine | [HF](https://huggingface.co/datasets/d0rj/SemEval2024-task8) | зависит от subtask | **На проверке**; зеркало заявляет Apache-2.0, оригинал HTTP 451 |
| **roft** (Real or Fake Text) | граница человеческого текста и машинного продолжения; не gold для ИИ-редактирования | [HF](https://huggingface.co/datasets/liamdugan/roft) | 62 МБ | MIT |
| **SeqXGPT** | разметка по предложениям: какое предложение сгенерировано ИИ | [HF](https://huggingface.co/datasets/TheItCrOw/SeqXGPT) | 33 МБ | не указана — уточнить |

## Реальные письма: фишинг, спам и легитимная почта

| Набор | Что даёт | Ссылка | Объём | Лицензия |
|---|---|---|---|---|
| **seven-phishing** | человеческий фишинг/спам + легитимные письма (7 корпусов) | [HF](https://huggingface.co/datasets/puyang2025/seven-phishing-email-datasets) | 230 МБ | «other» (на проверке) |
| **Nazario** | публичные старые mbox и годовые 2015–2025; неполный ряд 2005–2025 | [monkey.org](https://monkey.org/~jose/phishing/) | по файлам в datasheet | CC-BY-4.0; private-архив исключён |
| **Enron** | легитимная корпоративная почта — сложные false positives | [CMU](https://www.cs.cmu.edu/~enron/) (или [SetFit/enron_spam](https://huggingface.co/datasets/SetFit/enron_spam), 160 МБ) | 1.7 ГБ | без явной лицензии (на проверке) |

## AI-фишинг

| Набор | Что даёт | Ссылка | Объём | Лицензия |
|---|---|---|---|---|
| **LLMGen-Phishing** | письма, сгенерированные LLM (EN/ZH) — наш позитивный класс | [HF](https://huggingface.co/datasets/Dizzzy0x00/LLMGen-Phishing-Email-Dataset) | 5 МБ | Apache-2.0 |

## Изображения: реальные vs ИИ

| Набор | Что даёт | Ссылка | Объём | Лицензия |
|---|---|---|---|---|
| **CIFAKE** | быстрый старт: 32×32 real/AI | [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | 106 МБ | MIT |
| **Defactify_Image** | 96k реальных/AI изображений 256+ — основной бенчмарк image-ветки | [HF](https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset) | 7.5 ГБ | не указана — уточнить |

## Состязательные (проверка устойчивости к маскировке)

| Набор | Что даёт | Ссылка | Объём | Лицензия |
|---|---|---|---|---|
| **RAID** (test.csv) | human-vs-AI с атаками (перефраз и др.) — тест на устойчивость | [HF](https://huggingface.co/datasets/liamdugan/raid) | 1.2 ГБ | MIT |
| **NTIRE-RobustAI** (1 шард) | устойчивость детектора изображений к сжатию/перезаписи — только в Sprint 2+ | [HF](https://huggingface.co/datasets/deepfakesMSU/NTIRE-RobustAIGenDetection-train) | ~19 ГБ (1 шард) | не указана |

## Исторический приоритет загрузки (Sprint 1; текущий статус выше)

1. LLMTrace → seven-phishing → CoAT → HC3 → LLMGen → Nazario
2. roft → SeqXGPT → SemEval-8 → CIFAKE
3. Defactify → Enron/RAID (когда дойдём до image- и легит-веток)

Правило: если лицензия «не указана» — сначала уточнить (у оригинального источника),
потом качать; в datasheet писать реальную лицензию.

## Лицензионный subset для внешнего прогона (Sprint 3, задача 1)

Для Colab/внешнего контура собирается отдельный набор только из данных с подтверждёнными
лицензиями:

| Набор | Роль | Лицензия |
|---|---|---|
| LLMGen-Phishing (GPT, EN) | AI-письма | Apache-2.0 |
| Nazario phishing (2023–2025) | человеческие фишинговые письма | CC-BY-4.0 |

- Сборка: `python scripts/build_licensed_bench.py` → `data/sprint2/bench_licensed/`
  (200 писем) и `data/sprint2/bench_licensed.zip` (~187 КБ, только для передачи участнику).
- **seven-phishing и enron в subset не входят** (лицензии «на проверке» / приватность):
  они используются только локально.

## Разрешение на внешний экспорт для BCubed F1 (2026-11-06)

Владелец данных (тимлид Сергей) разрешил внешний экспорт seven-phishing **только** для
расчёта BCubed F1 и ручной разметки топ-50 кампаний; сырые письма не публикуются,
эмбеддинги считаются на внешнем контуре.

- Входы: `data/runs/sprint3/campaigns/inputs/` — `campaigns.json` (непересекающееся
  разбиение, 386 кластеров), `documents.jsonl` (20 304 письма), `provenance.json`
  (`external_allowed: true`, `approved_by`).
- Пакет для разметки/Colab: `data/runs/sprint3/campaigns/review/` — 50 кластеров,
  600 писем, `review.html` для 2–3 разметчиков, `external_bundle.zip` для Colab.
  Архив `review.zip` **не коммитится** (`.gitignore`: `reports/`, `data/runs/`) и передаётся
  участнику напрямую; в публичный GitHub сырые письма не выкладываются.
- Сборка: `python scripts/build_campaign_review_inputs.py` +
  `python -m dw1.campaigns.review --campaigns ... --documents ... --provenance ...`.
## Лицензионный subset для внешнего прогона атак v2 (2026-12-04)

Для `sprint4-attacks-v2` собран набор только из источников с подтверждёнными лицензиями
(seven-phishing и Enron **не входят** — «на проверке» / приватность, только локально):

| Источник | Что | Писем | Лицензия |
|---|---|---:|---|
| LLMGen-Phishing (label=1) | AI-фишинг | 200 | Apache-2.0 |
| LLMGen-Phishing (label=0) | AI-легитимные | 100 | Apache-2.0 |
| Nazario (2023–25) | человеческий фишинг | 90 | CC-BY-4.0 |

- Сборка: `data/sprint2/bench_attacks_licensed/` (390 писем + `labels.csv`).
- Provenance под протокол атак v2: `docs/examples/attacks-v2-provenance-licensed.json`
  (`external_allowed: true`, `approved_by`, по-источниковые лицензии).
- Пакет: `python scripts/attacks_v2.py prepare --benchmark data/sprint2/bench_attacks_licensed
  --provenance docs/examples/attacks-v2-provenance-licensed.json
  --out data/runs/sprint6/attacks/package --expected-messages 390`
  → 390 писем, 1 200 запросов на LLM-перефраз (только AI-письма), `package.zip`.
- Дубли тел удалены по точному хэшу; `verify_package` и `verify_models` проходят
  (утечки обучающих текстов нет).

- Email-бенчмарк для детектора: `python scripts/prepare_email_llm_benchmark.py`
  → `data/sprint2/llm_benchmark_emails.jsonl` (текст = body, сид-сплиты 70/15/15).
