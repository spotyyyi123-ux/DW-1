# DW-1 — Do Spammers Dream of Electric Sheep?

Система детекции писем и кампаний с признаками генеративного ИИ + **explainable
spam-enrichment** для аналитиков SOC. Заказчик: Doctor Web.

## Что это

Конвейер: письмо `.eml` → разбор частей (тема, текст, HTML, ссылки, заголовки, изображения,
QR) → 9 экстракторов → две независимые оси (**происхождение** и **намерение**) → группировка
в кампании → карточка-объяснение для аналитика.

Главный принцип: **«написано ИИ» ≠ «злонамеренно»** — маркетинговая рассылка тоже написана
ИИ, поэтому оси не смешиваются. Объяснения позлементные, уверенности калиброванные,
контр-свидетельства показываются явно.

## Команда

| Имя | Роль |
|---|---|
| Алина | задача 1 — LLM-детекторы, данные, бейзлайн |
| Ева | задача 2 — устойчивость к атакам маскировки |
| Жека | задача 3 — кампании v2, структура, images/QR |
| Сергей | тимлид — калибровка, фузия, легит-почта, отчёт |

## Быстрый старт

```powershell
git clone <repo-url> dw1
cd dw1
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,api,images]"
python -m dw1 tests\fixtures\sample.eml   # .eml -> Evidence JSON v1
python scripts\smoke.py                   # сквозная проверка
python -m pytest                          # тесты
```

## Основные команды

### Веб-интерфейс

После установки extras `[api,images]` запустите сервер из корня проекта:

```powershell
python -m uvicorn dw1.api.app:app --host 127.0.0.1 --port 8000
```

Откройте http://127.0.0.1:8000/ в браузере. Доступны загрузка EML, ввод текста,
карточка анализа, история, метрики и экспорт JSON. Подробности и подключение
моделей в [инструкции веб-интерфейса](docs/web-interface.md).

| Команда | Что делает |
|---|---|
| `python -m dw1 <file.eml> --out out.json` | разбор письма → Evidence JSON v1 |
| `python scripts\smoke.py` | сквозная проверка пайплайна |
| `python scripts\make_demo.py <eml>... --run sprint1` | демо-карточки писем |
| `python scripts\make_report.py` | дашборд по артефактам |
| `uvicorn dw1.api.app:app` | API (extras `[api]`) |

## Docker

```powershell
# из корня репозитория (Docker Desktop / Docker Engine)
docker build -t dw1:local .
docker run --rm -p 8000:8000 dw1:local          # минимальный запуск (эвристики без моделей)
docker compose up --build                       # с data/ и reports/ из репозитория
```

- Веб-интерфейс: http://127.0.0.1:8000/ · healthcheck: `/v1/ui/status`.
- Витрина проекта: http://127.0.0.1:8080/ (сервис `showcase`, nginx) — «как всё работает»,
  живой интерфейс, ключевые метрики и ссылки на отчёты.
- `docker compose` монтирует `./data` (модели, campaign_index) и `./reports` (вкладка «Метрики»)
  только на чтение, а SQLite Evidence/фидбека пишет в именованный volume `dw1-state`.
- Полный образ: `python:3.12-slim`, extras `[api,images,ru]`, non-root пользователь `dw1`,
  `EXPOSE 8000`, healthcheck на `/v1/ui/status`.
- Подробности и переменные окружения — [docs/docker.md](docs/docker.md).

## Тесты и CI

```powershell
python -m pytest      # все тесты
python -m ruff check src tests
python -m mypy src
```

CI (GitHub Actions) гоняет ruff + mypy + pytest на каждый push.

## Статус и метрики

Проект прошёл 7 спринтов (теги `m1–m7`); итоговый отчёт — [`docs/notes/final-report.md`](docs/notes/final-report.md),
матрица готовности — [`docs/notes/tz-readiness.md`](docs/notes/tz-readiness.md).
API + фидбек (SQLite) — `/v1/feedback`; PII-маскировка — `src/dw1/pii.py`; этика — [`docs/notes/ethics.md`](docs/notes/ethics.md).

Ключевые метрики:

| Метрика | Значение |
|---|---|
| Калибровка (ECE) | provenance 0.007→0.006, intent 0.361→0.007 |
| Intent TPR @ FPR 1.5% | 0.993 (порог 0.85 → TPR 0.96 при FPR 0.5%) |
| FP на легит-почте (Enron) | 0% (100 писем) |
| Fast-DetectGPT EN | ECE 0.243→0.024, F1 0.89→0.99, AUC 0.988 |
| RU v5 (CoAT) | AUC **0.9001** [0.891; 0.909], F1 0.792 |
| Fast-DetectGPT на письмах | AUC 0.913 (185 писем, перенос шкалы) |
| TF-IDF vs Fast-DetectGPT (23 теста) | AUC 1.000 / 0.992 |
| Атаки на 600 (intent) | TPR 0.97, деградация ≤0.8% |
| Атаки v2 локально (390) | prov TPR ≥0.967; intent −13.4 п.п. (гомоглифы) |
| Images v3 | clean 0.929, resize25 0.857, crop80 0.897 |
| QR v2 | 33/36 (0.917) |
| BCubed F1 кампаний (прокси-gold) | baseline 0.900, LSH+HDBSCAN 0.689 |
| TPR@FPR=1% / 0.1% (письма, стек) | 1.000 / 1.000; Fast-DetectGPT 0.933 / 0.933 |
| DW1 v1 (public test 1903), features-детектор | AUC 0.896, F1 0.837, FPR 0.167 / 0.021, **partial AUC 0.832**, **char F1 0.718** — пороги приёмки PASS |
| Latency p50 / p95 (CPU) | 56.8 / 312 мс; ~324 токена/письмо |
| Кампании | 20 304 письма → 427 кластеров |

## Структура репозитория

```
├── src/dw1/          # пайплайн: ingest, extractors (9), models (fusion, llm_detectors),
│                     #   campaigns, explain, eval, api
├── tests/            # тесты + фикстуры писем
├── scripts/          # демо, отчёты, калибровка, обучение моделей, атаки, внешний Colab-ноутбук
├── docs/             # SPEC (ТЗ), lit, datasets, docker, web-interface, notes (метрики/отчёты)
├── site/             # витрина проекта (nginx в docker compose)
├── reference/        # DW1 v1 (публичная часть, атрибуция DoctorWeb1) + модель features
├── reports/          # HTML-отчёт за 18.12.2026, итоговый сайт (в git — только ключевые)
├── data/             # данные и артефакты прогонов (в git — только datasheet и splits)
├── Dockerfile · docker-compose.yml · .dockerignore · .env.example
└── README.md
```

## Отчёт, вердикт и сводка

`/v1/analyze`, `/v1/ui/demo` и CLI `python -m dw1 <file.eml>` возвращают Evidence + поля
отчёта: `file_id`, `metadata`, `verdict` (бинарный, по порогу из настроек
`DW1_VERDICT_THRESHOLD[_EN|_RU]`), `threshold`, `zones` с символьными границами
(`ai_char_intervals`), `method`, русские `explanation`/`reasons`. Сводка по каталогу:
`python scripts/catalog_summary.py --dir <папка .eml> --out summary.json`.
Подробности — [docs/report.md](docs/report.md), настройки — [.env.example](.env.example).

## Документация

- [SPEC.md](docs/SPEC.md) — ТЗ, архитектура, контракты, метрики;
- [HANDOVER.md](docs/HANDOVER.md) — передача заказчику: что входит, как проверить, матрица приёмки;
- [lit.md](docs/lit.md) — литература; [datasets.md](docs/datasets.md) — датасеты и лицензии;
- [web-interface.md](docs/web-interface.md) — веб-интерфейс; [docker.md](docs/docker.md) — Docker;
- [notes/final-report.md](docs/notes/final-report.md) — итоговый отчёт;
- [notes/tz-readiness.md](docs/notes/tz-readiness.md) — готовность по ТЗ;
- [notes/llm-detectors.md](docs/notes/llm-detectors.md) — Fast-DetectGPT;
- [notes/attacks.md](docs/notes/attacks.md) — устойчивость к атакам;
- [report.md](docs/report.md) — поля отчёта, вердикт, сводный JSON;
- [notes/dw1-v1-dataset.md](docs/notes/dw1-v1-dataset.md) и [notes/dw1-v1-metrics.md](docs/notes/dw1-v1-metrics.md) — внешний бенчмарк DW1 v1 и метрики;
- [notes/ethics.md](docs/notes/ethics.md) — этика и dual-use.
