# DW-1 — итоговый отчёт по проекту

Дата: 2026-12-18 (обновлено 2026-12-25). Проект: **DW-1 «Do Spammers Dream of Electric Sheep?»** — детекция
писем и кампаний с признаками генеративного ИИ + **explainable spam-enrichment** для
аналитиков SOC (заказчик Doctor Web).

## Что это

Конвейер: `.eml` → MIME-разбор → 9 экстракторов (subject, body_text, cta, html, links,
headers, images, qr, template) → две независимые оси (**ai_provenance** и **intent**) →
фузия с калибровкой и порогом отказа → кампании (MinHash/LSH + HNSW/эмбеддинги +
HDBSCAN + скелет шаблона) → SOC-карточка с объяснениями. Плюс FastAPI-сервис,
веб-интерфейс аналитика и SQLite-хранилище с фидбеком.

## Итоговые метрики

| Направление | Метрика |
|---|---|
| Калибровка фузии | ECE provenance 0.006, intent 0.007 |
| Intent TPR @ FPR 1.5% | 0.993; при FPR≤1% — 0.96 (порог 0.85) |
| FP на легит-почте (Enron, 100) | **0%** |
| Fast-DetectGPT EN | ECE 0.024, F1 0.99, AUC 0.989 |
| RU v5 (CoAT, лексический ансамбль) | **AUC 0.9001** [0.891; 0.909], F1 0.792 |
| Письма: TF-IDF / Fast-DetectGPT / стек | AUC 1.000 / 0.992 / 1.000; ECE стека 0.051 |
| TPR@FPR=1% / 0.1% (письма, стек) | 1.000 / 1.000 (Fast-DetectGPT 0.933 / 0.933) |
| Перенос между доменами | AUC 0.500 (письма → тексты) |
| Images v3 (CIFAKE) | clean 0.929, resize25 **0.857**, crop80 0.897 |
| QR v2 | 33/36 (0.917) |
| Кампании BCubed (прокси-gold) | 0.900 baseline / 0.689 LSH+HDBSCAN |
| Кампании BCubed (AI-template gold, 302 группы) | 0.724 baseline / 0.422 LSH+HDBSCAN |
| Кампании ARI / homogeneity / completeness | baseline 0.959 / 0.954 / 0.930 |
| Скелет шаблона | покрытие 99.8% участников; 50/50 кластеров ≥80% |
| Атаки (600 писем, запуск Sprint 3) | intent TPR 0.97, деградация ≤0.8% |
| Атаки v2 (390 писем, 7 скриптовых) | prov TPR ≥0.967; intent −13.4 п.п. (гомоглифы) |
| Latency / стоимость | p50 56.8 мс, p95 312 мс; ~324 токена/письмо |
| Аблации (7) | text-only=full=1.0 (in-domain); structure/images-only=0.5; curvature (185 писем): test ECE 0.051 (full) vs 0.107 (no_curvature), AUC 1.0/1.0, validation — обратное |
| **DW1 v1 (публичный test 1903), features-детектор** | AUC **0.896**, F1 **0.837**, FPR human **0.167**, FPR marketing **0.021**, **partial AUC 0.832**, **char F1 0.718**, zone recall 0.971 — все пороги приёмки PASS |
| Отчёт (п. 4.1.6) | binary `verdict` по порогу из настроек (`DW1_VERDICT_THRESHOLD[_EN|_RU]`), `threshold`, `zones` с символьными границами, `method`, объяснения по-русски; `summary.json` по каталогу |

## Готовность по ТЗ

- Полная матрица: `docs/notes/tz-readiness.md`.
- Оценка: **функционально ~96%, по требованиям ТЗ ~91%**; теги `m1–m7` стоят.
- Что добавлено в финале: метрики §8 (TPR@FPR 0.1% + bootstrap CI, reliability,
  ARI/homogeneity/completeness, скелет, latency, аблации, **метрики по элементам**),
  веб-UI + фидбек-кнопки (SQLite) + экспорт фидбека в JSONL, PII-маскировка, ethics/dual-use,
  coverage-отчёт, RU v5 (AUC 0.9001), **кэш экстракторов, bootstrap-CI фузии, highlights и
  faithfulness в Evidence, headers-модель HistGB, сплит по группам near-dup**.
- Что добавлено 25.12.2026: **Docker + витрина** (`:8000` API/UI, `:8080` showcase);
  **датасет DW1 v1** (публичная часть, с атрибуцией) и адаптированный **features-детектор**
  DoctorWeb1 → partial AUC **0.832**, char F1 **0.718**; **поля отчёта 4.1.6**
  (`verdict` по порогу из настроек, `threshold`, `zones` с char-границами, `method`,
  русские объяснения); **`summary.json` по каталогу**; внутренние материалы убраны
  в ветку `archive/internal`.

## Ограничения (честно)

1. **Human-gold BCubed** — ручная разметка 600 писем **отменена владельцем** (в ТЗ буквально
   не прописана; BCubed на прокси-gold 0.900 ≥0.8). Сделан AI-assisted gold
   (`docs/notes/ai-gold-bcubed.md`): baseline 0.724 / v2 0.422 против строгого шаблонного
   gold. Человеческая разметка остаётся ограничением.
2. **token-F1 рациональностей** — нужна ручная разметка 200 писем.
3. **LLM-перефраз** — локальный CUDA-раннер и smoke на 4 синтетических письмах
   (`docs/notes/local-llm-paraphrase.md`); реальный прогон 390/600 и human semantic review
   ещё не сделаны; в репо результатов нет.
4. **Watermark spoofing** — нет детектора водяных знаков.
5. **Часть набора данных §5** — не скачаны Enron full, GenImage (NC), RAID train/extra,
   SemEval-8 (DMCA); RAID test.csv и Nazario mbox скачаны (Sprint 7, Алина).
   `ai_polished` (наша эвристика) по-прежнему без собственной метрики; частичная генерация
   измерена отдельно на DW1 v1 (features-детектор, char F1 0.718, partial AUC 0.832).
6. **`.msg`** — не реализован (только `.eml`).
7. **SHAP/permutation, CLIP, OCR, Binoculars/DetectGPT** — не реализованы/не запускались.
8. **Реальная почта заказчика** — нет доступа; все метрики на публичных наборах.
9. **Coverage**: общий 69%, новые модули ≥80% (DoD выполнен для новых модулей).
10. **DW1 v1** — внешний бенчмарк команды `lexndra/DoctorWeb1` (публичная часть теста,
    1903 записи), используется с разрешения авторов; метрики partial AUC / char F1 получены
    адаптированным features-детектором с их весами (не нашим обучением). Атрибуция:
    `reference/doctorweb1_v1/NOTICE.md`; private customer_case (144) в репо не входит.

## Как запустить

```powershell
python -m pytest                      # тесты
python scripts\smoke.py               # сквозная проверка .eml
python -m dw1 tests\fixtures\sample.eml   # Evidence + поля отчёта (verdict/zones)
python scripts\evaluate_dw1_v1.py     # DW1 v1: partial AUC / char F1
python scripts\catalog_summary.py --dir <каталог .eml> --out summary.json
docker compose up -d                  # API/UI :8000 + витрина :8080
```

## Спринты

| Спринт | Тема | Тег |
|---|---|---|
| 1 | Пайплайн, кампании, бейзлайн | `m1` |
| 2 | Измеримая система | `m2` |
| 3 | Доказательная база | `m3` |
| 4 | Внешняя валидация | `m4` |
| 5 | RU и визуальные сигналы | `m5` |
| 6 | Максимизация метрик | `m6` |
| 7 | Финиш: данные, curvature-аблация, AI-gold, инженерные остатки ТЗ | `m7` |
