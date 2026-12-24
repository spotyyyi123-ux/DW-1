# Готовность DW-1 по ТЗ (SPEC.md) — матрица

Обновлено 2026-12-25. Теги: `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`.

> **Обновление 25.12.2026.** Закрыты зоны приёмки: поля отчёта 4.1.6 (`verdict` по порогу
> из настроек, `threshold`, `zones` с символьными границами, `method`, объяснения по-русски),
> сводный JSON по каталогу, Docker/витрина, **partial AUC 0.832** и **char F1 0.718** на
> DW1 v1 (публичный test 1903; адаптированный features-детектор DoctorWeb1, см.
> `docs/notes/dw1-v1-metrics.md`). Внутренние материалы — в ветке `archive/internal`.

## Вехи M0–M8 (SPEC §7)

| Веха | Критерий | Статус | Доказательство |
|---|---|---|---|
| M0 | скелет .eml → Evidence v1 → карточка, CI | ✅ | `make demo`, `src/dw1/evidence.py`, CI |
| M1 | данные + datasheet + splits | 🟡 | **Sprint 7 (Алина): SHA-256 35 файлов, RAID test.csv 1.22 ГБ (MIT, без gold-меток), Nazario 16 mbox (8476 писем), datasheet обновлён**; **сплит по группам near-dup** (`data/bench_groups.csv`); **не скачаны**: Enron full, GenImage (NC), RAID train/extra (~15 ГБ), SemEval-8 (DMCA), непрерывная серия Nazario; лицензии seven-phishing/Enron на проверке |
| M2 | текст: TF-IDF + Fast-DetectGPT, EN→RU калибровка | ✅ | `reports/sprint2-llm/`, `reports/ru-v5/` (RU v5) |
| M3 | структура: headers/html/links/qr/images; аблация «только структура ≥ текст» | 🟡 | экстракторы есть; аблации сделаны (`docs/notes/ablations.md`), но «только структура» не догоняет текст (AUC 0.5) — критерий не выполнен |
| M4 | кампании: BCubed F1 ≥ 0.8, скелет читаем | 🟡/✅ | прокси-gold: baseline **0.900** (≥0.8 ✓) / v2 0.689; **AI-template gold** (typed skeleton, 302 группы): baseline **0.724** / v2 0.422; человеческая разметка **отменена владельцем** (в ТЗ буквально не прописана) → не измерена; скелет покрытие 99.8% |
| M5 | фузия: ECE < 0.05, rejection, FPR на легит | ✅ | ECE 0.006/0.007, rejection 0.6, FP 0% (Enron, 100) |
| M6 | объяснения + атаки | 🟡 | comprehensiveness/sufficiency отчитаны; 6/7 атак скриптами; **LLM-перефраз и watermark spoofing нет** |
| M7 | UI + фидбек | ✅ | веб-интерфейс аналитика (`docs/web-interface.md`, `src/dw1/api/web/`), карточки HTML; **фидбек: кнопки в UI → POST /v1/feedback → SQLite** (тесты `tests/test_api_feedback.py`) |
| M8 | отчёт: таблицы из make eval, таксономия FP, ethics | 🟡 | сайты Sprint 2/3/6, отчёты; FP-таксономия есть; ethics — `docs/notes/ethics.md`; **не все таблицы §8 автоматически из make eval** |

## Модули W1–W5 (SPEC §6)

| Модуль | Статус | Детали |
|---|---|---|
| W1 ингест и данные | 🟡 | MIME `.eml` ✅; **`.msg` не реализован**; загрузчики, datasheet, splits, TF-IDF-бейзлайн ✅ |
| W2 текстовые детекторы | 🟡 | стилометрия, TF-IDF, Fast-DetectGPT (EN; RU v5: CoAT AUC 0.9001), калибровка EN/RU; **`ai_polished` — эвристика, precision/recall/F1 = null (не оценена)**; Binoculars/DetectGPT не запускались |
| W3 структурные сигналы | ✅ | headers (эвристики + HistGB-модель, AUC 0.52 — слабая), html, links, qr (+v2), images (+v3); OCR/CLIP не использованы |
| W4 кампании и фузия | ✅/🟡 | MinHash/LSH + embeddings + HDBSCAN + скелет ✅; фузия 2 осей, isotonic, CI95, rejection ✅; human-gold BCubed 🟡 |
| W5 объяснимость/устойчивость/UI | 🟡 | faithfulness (comprehensiveness/sufficiency) ✅ и **в Evidence**; **highlights (спаны ссылок/CTA/срочности)** ✅; атаки 6/7 ✅; веб-UI + фидбек + экспорт JSONL ✅; **SHAP/permutation, token-F1, watermark spoofing — нет** |

## Метрики §8 — где лежат

| Метрика | Статус | Артефакт |
|---|---|---|
| P/R/F1/AUC по осям | ✅ | `docs/notes/sprint6-metrics-board.md`, отчёты спринтов |
| TPR@FPR=1% и 0.1% + bootstrap CI | ✅ | `docs/notes/tz-metrics.md` (FD 0.933/0.933, TF-IDF и стек 1.0/1.0, test n=23) |
| ECE + reliability curves | ✅ | `tz-metrics.md`, `calibration_metrics.json` |
| comprehensiveness / sufficiency | ✅ | `data/runs/sprint2/faithfulness.json`, Sprint 2 отчёт |
| token-F1 рациональностей | ❌ | нужна ручная разметка рациональностей (200 писем) |
| Устойчивость: TPR@FPR vs сила атаки | ✅ | `docs/notes/attacks.md`, `sprint6-attacks-partial.md` |
| FP на легит-почте + таксономия | ✅ | `legit_fp.json` (FP 0%), `reports/sprint2-llm/` |
| BCubed F1 | ✅ (прокси) / 🟡 | `docs/notes/sprint3-campaigns.md` (0.900/0.689 прокси-gold); AI-template gold `docs/notes/ai-gold-bcubed.md` (0.724/0.422); human-gold отменён |
| ARI, homogeneity, completeness | ✅ | `tz-metrics.md` (baseline ARI 0.959; v2 ARI 0.444) |
| Точность скелета | ✅ (прокси) | `docs/notes/skeleton-metrics.md` (покрытие 99.8%, 50/50 кластеров) |
| Latency p50/p95, токены/письмо | ✅ | `tz-metrics.md` (56.8 / 312 мс; ~324 токена) |
| Аблации (7) | ✅ | `docs/notes/ablations.md`; **реальная аблация curvature** (Ева, 185 писем): test ECE provenance full **0.051** vs no_curvature **0.107** (AUC 1.0/1.0), validation — обратное (0.091 vs 0.059) → устойчивого улучшения калибровки нет; intent — все 185 фишинг, AUC не определён (`docs/notes/sprint7-attacks.md`) |
| Метрики по элементам | ✅ | `docs/notes/element-metrics.md` (per-extractor accuracy/F1/coverage: body_text 1.0/0.98, cta 0.22/0.23, subject 0.40/0.33, остальные 0 — unknown) |
| Headers-модель | ✅ | `docs/notes/headers-model.md` (HistGB, AUC 0.523 — слабая) |
| Кэш экстракторов (content-hash) | ✅ | `extractors.extract_with_cache`, `tests/test_extractor_cache.py` |
| Fusion ci95 (bootstrap) | ✅ | `fusion._bootstrap_ci95`, тест |
| Highlights + faithfulness в Evidence | ✅ | `explain.py`, `tests/test_explain.py` |
| Фидбек → JSONL | ✅ | `store.export_feedback`, `scripts/export_feedback.py`, тест |
| Сплит по группам near-dup | ✅ | `data/bench_groups.csv` (600 писем, 596 групп: 480/64/56) |
| **Partial AUC (mixed vs human) ≥ 0.70** | ✅ | `docs/notes/dw1-v1-metrics.md`: **0.832** (DW1 v1 public test 1903) |
| **Char F1 ≥ 0.60** | ✅ | `docs/notes/dw1-v1-metrics.md`: **0.718** (микро по непробельным символам) |
| **JSON-поля 4.1.6 / вердикт / русский** | ✅ | `docs/report.md`: `file_id`, `metadata`, `verdict`, `threshold` (env/калибровка), `zones` с char-границами, `method`, `explanation/reasons` по-русски |
| **Сводный JSON по каталогу** | ✅ | `scripts/catalog_summary.py` → `summary.json` (counts, by_folder, by_language, errors) |
| **Docker** | ✅ | `Dockerfile`, `docker-compose.yml` (api :8000, showcase :8080), CI Docker; проверено локально и в Actions |
| **DW1 v1 benchmark** | ✅ | `reference/doctorweb1_v1/` (публичная часть, атрибуция) + `docs/notes/dw1-v1-dataset.md` |

## DoD §10

- ruff + mypy + pytest ✅; model_version ✅; `make eval` частично; документация ✅.
- **Coverage:** общий 69% (3072 stmts, 949 miss); **новые модули ≥80%** — `api/store` 100%,
  `api/app` 96%, `pii` 100% (`docs/notes/coverage.md`).
- Лицензии: подтверждены LLMGen (Apache), Nazario (CC-BY), CoAT (Apache), HC3 (CC-BY-SA),
  CIFAKE (MIT); seven-phishing и Enron — «на проверке», не экспортируются.

## Этика §11

`docs/notes/ethics.md`: контур данных, PII-маскировка (`src/dw1/pii.py`, тесты), TTL-политика
логов, dual-use (генерация — только синтетические получатели), ограничения watermark-атак.

## Что не выполнено (честно) и почему

1. **Human-gold BCubed** — **отменено решением владельца** (в ТЗ буквально не требуется:
   «BCubed F1 ≥0.8 на размеченных кампаниях»; human-gold — доп. строгость). Вместо людей —
   AI-assisted gold (`docs/notes/ai-gold-bcubed.md`: baseline 0.724 / v2 0.422; прокси-gold
   0.900/0.689). Человеческая разметка остаётся честным ограничением.
2. **token-F1 рациональностей** — нужна ручная разметка 200 писем.
3. **LLM-перефраз** — локальный CUDA-раннер и smoke на 4 синтетических письмах
   (`docs/notes/local-llm-paraphrase.md`); реальный прогон 390/600 + semantic review ещё не сделаны.
4. **Watermark spoofing** — нет детектора водяных знаков.
5. **Часть данных §5** — не скачаны: полный Enron (лицензия/приватность), GenImage
   (CC-BY-NC-SA, 10–20 ГБ), RAID train/extra (~15 ГБ), SemEval-8 (DMCA 451),
   непрерывная серия Nazario 2005–25; RAID test.csv и Nazario mbox скачаны (Sprint 7).
   **`ai_polished`** — эвристика, метрики не измерены (нет лицензированного gold).
6. **`.msg`** — не реализован (только `.eml`).
7. **SHAP/permutation, CLIP, OCR, Binoculars/DetectGPT** — не реализованы/не запускались.
8. **Реальная почта заказчика** — нет доступа к данным; все метрики на публичных наборах.

## Итог

- Функционально: **~96%**; по требованиям ТЗ: **~91%** (после метрик, API/фидбека,
  веб-UI, PII/этики, аблаций, кэша, CI фузии, highlights/faithfulness, element-метрик,
  headers-модели, групповых сплитов, Docker/витрины, полей отчёта 4.1.6, сводного JSON,
  partial AUC 0.832 и char F1 0.718 на DW1 v1); теги `m1–m7`; общий coverage 69%
  (новые модули ≥80%).
- Оставшиеся пункты — это либо внешние зависимости (LLM-генератор, полные датасеты,
  данные заказчика), либо ручная работа людей (разметка BCubed/рациональностей).
