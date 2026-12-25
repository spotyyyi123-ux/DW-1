# DW-1 — передача проекта заказчику

**Do Spammers Dream of Electric Sheep?** — детекция писем и кампаний с признаками
генеративного ИИ + explainable spam-enrichment для SOC (Doctor Web).

- Репозиторий: https://github.com/spotyyyi123-ux/DW-1
- Ветки: `main` (продукт), `archive/internal` (история спринтов и внутренние заметки)
- Теги: `m1–m7` (спринты), финальный — см. «Теги и релиз» ниже
- Лицензия: не задана (отдельного LICENSE в репозитории нет; данные — полицензионные,
  см. `data/datasheet.csv` и `reference/doctorweb1_v1/NOTICE.md`)

## Что входит

| Компонент | Где |
|---|---|
| Пайплайн: ингрест → 9 экстракторов → Evidence v1 → фузия 2 осей → кампании → объяснения | `src/dw1/` |
| features-детектор (sentence TF-IDF + doc LR) и поля отчёта (verdict/zones/char-границы) | `src/dw1/models/features_span.py`, `src/dw1/report.py`, `src/dw1/settings.py` |
| API + веб-интерфейс аналитика (`/v1/analyze`, `/v1/message/{id}`, `/v1/campaign/{id}`, `/v1/explain/{id}`, `/v1/feedback`) | `src/dw1/api/` |
| Docker: API/UI :8000 + витрина :8080 | `Dockerfile`, `docker-compose.yml` |
| Сводный JSON по каталогу | `src/dw1/catalog.py`, `scripts/catalog_summary.py` |
| Метрики / отчёты | `docs/report.md`, `docs/notes/final-report.md`, `docs/notes/tz-readiness.md`, `docs/notes/dw1-v1-metrics.md`, `reports/`, витрина `site/` |
| Внешний бенчмарк DW1 v1 (публичная часть) + атрибуция | `reference/doctorweb1_v1/` |
| RU v5 (`AUC 0.9001` CoAT), изображения v3, QR v2, атаки v1/v2 | `reports/`, `docs/notes/`, `scripts/` |
| Тесты и CI | `tests/`, `.github/workflows/` |

## Быстрая проверка (10 минут)

```powershell
docker compose up --build -d             # API :8000 + витрина :8080
# http://localhost:8080/  — витрина; http://localhost:8000/ — интерфейс, /docs — API
# в интерфейсе: «Попробовать демо» → две шкалы, вкладки, JSON, фидбек

python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev,api,images,ru]"
python -m pytest -q                       # тесты
python scripts\evaluate_dw1_v1.py         # partial AUC / char F1 (DW1 v1)
python scripts\catalog_summary.py --dir <папка .eml> --out summary.json
```

`python -m dw1 <file.eml>` возвращает Evidence v1 + поля отчёта (`verdict`, `threshold`,
`zones` с `ai_char_intervals`, `method`, русские `explanation`/`reasons`).
Порог вердикта — `DW1_VERDICT_THRESHOLD` / `_EN` / `_RU` (или `.env`; см. `.env.example`);
по умолчанию — калибровка features (`en 0.3319`, `ru 0.6248`).

## Матрица приёмки (табл. 3 ТЗ / п. 4.1.6 / 4.5.1)

| Требование | Значение | Порог | Статус |
|---|---:|---:|:---:|
| Docker (MVP, 4.5.1) | образ + compose (api + showcase) | есть | ✅ |
| ROC-AUC | 0.896 [0.882; 0.910] | ≥ 0.70 | ✅ |
| F1 (калиброванный порог) | 0.837 | ≥ 0.70 | ✅ |
| FPR на письмах человека | 0.167 | ≤ 0.20 | ✅ |
| FPR на легитимных рассылках | 0.021 | ≤ 0.20 | ✅ |
| ROC-AUC частично сгенерированных (mixed vs human) | **0.832** | ≥ 0.70 | ✅ |
| F1 локализации по символам (mixed) | **0.718** | ≥ 0.60 | ✅ |
| JSON п. 4.1.6 (file_id, metadata, verdict, threshold, zones с char-границами, method, explanation) | есть | — | ✅ |
| Бинарный вердикт по порогу из настроек | `verdict`/`threshold`/`threshold_source` | — | ✅ |
| Язык объяснений — русский | verdict/explanation/reasons | — | ✅ |
| Сводный JSON по каталогу | `summary.json` | — | ✅ |
| ECE фузии (M5) | 0.006 / 0.007 | < 0.05 | ✅ |
| TPR@FPR 1% / 0.1% | 0.933/0.933 (FD), 1.0/1.0 (стек) | §8 | ✅ |
| BCubed F1 (прокси-gold) / скелет | 0.900 / 99.8% | ≥ 0.8 / «читаем» | ✅ (прокси) |

Источник: `docs/notes/dw1-v1-metrics.md` (публичный test 1903 записи; 144 частных
письма кейса Заказчика в репозиторий не входят).

## Что не входит / ограничения

- **Ручная разметка** (human-gold BCubed, token-F1) — **исключена заказчиком** (25.12.2026);
  используются прокси/AI-gold BCubed и comprehensiveness/sufficiency.
- **LLM-перефраз**: локальный CUDA-раннер + новый лицензированный бенчмарк + pilot
  (`docs/notes/new-licensed-attack-benchmark.md`, `docs/notes/local-llm-paraphrase.md`);
  полный прогон 390 писем и метрики атак — не завершены. Скриптовые 6/7 атак — сделаны.
- **watermark spoofing** — нет детектора; `.msg` не поддерживается; SHAP/permutation/IG
  не реализованы; Binoculars/DetectGPT, OCR/CLIP не запускались/не используются.
- **Часть данных §5** не скачана (Enron full, GenImage, RAID train, SemEval-8, непрерывный
  Nazario) — см. `docs/notes/sprint7-data.md` и `data/datasheet.csv`.
- **`ai_polished`** (наша эвристика) без собственной метрики; частичная генерация измерена
  на DW1 v1 (features-детектор).
- **DW1 v1** — внешний бенчмарк команды `lexndra/DoctorWeb1`; метрики partial AUC / char F1
  получены адаптированным features-детектором **с их весами** (с разрешения, атрибуция
  в `reference/doctorweb1_v1/NOTICE.md`).
- **Реальная почта заказчика** не проверялась; общий coverage 69% (новые модули ≥80%).
- Репозиторий **публичный**; в истории есть пакет с сырыми письмами (`956f4c7`).
  Перед передачей рекомендуется сделать репозиторий private (или почистить историю).

## Данные и атрибуция

- `data/datasheet.csv` — источники, лицензии, SHA-256.
- `reference/doctorweb1_v1/NOTICE.md` — DW1 v1 (публичная часть), разрешение авторов,
  отсутствие LICENSE в исходном репозитории, какие модели/код адаптированы.
- Сырые письма, модели и артефакты прогонов в git не входят (`data/` — локально).

## Теги и релиз

- Спринты: `m1`…`m7`; финальный тег выдачи — `m8` (M8 — отчёт) и `v1.0`.
- Ветка `archive/internal` — снимок внутренних материалов до чистки; в `main` только
  то, что нужно заказчику.

## Команда

Алина — RU/LLM-детекторы и данные; Ева — атаки/устойчивость; Жека — кампании,
изображения/QR, UI; Сергей — тимлид, фузия/калибровка, метрики, отчёт.
