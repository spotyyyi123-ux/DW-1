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
| `python scripts\make_sprint2_site.py` | HTML-отчёт Sprint 2 (`reports/sprint2-site.html`) |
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
python -m pytest      # 72+ теста
python -m ruff check src tests
python -m mypy src
```

CI (GitHub Actions) гоняет ruff + mypy + pytest на каждый push.

## Статус

- **Sprint 1** — закрыт, тег `m1`: сквозной пайплайн, кластеризация кампаний, бейзлайн.
- **Sprint 2** — закрыт, тег `m2`: Fast-DetectGPT (EN), 7 атак устойчивости,
  кампании v2 + images/QR, калиброванная фузия, **FP 0% на легит-почте**.
- **Sprint 3** — закрыт, тег `m3`: Qwen vs GPT-Neo (RU — ограничение), скоры Fast-DetectGPT
  на письмах, атаки на 600, BCubed F1 кампаний (прокси-gold), сравнение детекторов.
- **Sprint 4** — закрыт ретроспективно, тег `m4`: внешняя валидация (перенос между доменами
  AUC 0.500), ансамбль TF-IDF+Fast-DetectGPT (AUC 1.000), отчёт/шпаргалка.
- **Sprint 5** — закрыт ретроспективно, тег `m5`: RU v3, QR v2 (33/36), Images v2 (AUC 0.877),
  инфраструктура human-gold.
- **Sprint 6** — закрыт, тег `m6`: RU v5 (CoAT AUC **0.9001**), Images v3 (resize25 **0.857**),
  атаки v2 локально (390 писем), лидерборд, сайт.

Готовность по ТЗ: `docs/notes/tz-readiness.md`; API + фидбек (SQLite) — `/v1/feedback`;
PII-маскировка — `src/dw1/pii.py`; этика — `docs/notes/ethics.md`.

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
| Latency p50 / p95 (CPU) | 56.8 / 312 мс; ~324 токена/письмо |
| Кампании | 20 304 письма → 427 кластеров |

## Структура репозитория

```
├── src/dw1/          # пайплайн: ingest, extractors (9), models (fusion, llm_detectors),
│                     #   campaigns, explain, eval, api
├── tests/            # 72+ тестов + фикстуры писем
├── scripts/          # демо, отчёты, калибровка, обучение моделей, атаки, внешний Colab-ноутбук
├── docs/             # SPEC (ТЗ), SPRINT-1/2/3, TEAM, lit, datasets, отчёты задач
├── reports/          # артефакты: HTML-отчёты Sprint 2/3, калибровка Fast-DetectGPT
├── data/             # данные и артефакты прогонов (в git — только datasheet и splits)
├── AGENTS.md         # инструкции для DSH-агентов
└── README.md
```

## Документация

- [SPEC.md](docs/SPEC.md) — ТЗ, архитектура, контракты, метрики;
- [SPRINT-2.md](docs/SPRINT-2.md) — закрытый спринт; [SPRINT-3.md](docs/SPRINT-3.md) — план;
- [sprint2-report.md](docs/sprint2-report.md) — отчёт Sprint 2 (текст + шпаргалка);
- [TEAM.md](docs/TEAM.md) — роли и регламент; [lit.md](docs/lit.md) — литература;
- [datasets.md](docs/datasets.md) — датасеты и лицензии;
- [notes/llm-detectors.md](docs/notes/llm-detectors.md) — Fast-DetectGPT;
- [notes/attacks.md](docs/notes/attacks.md) — устойчивость к атакам;
- [task3-campaigns-images.md](docs/task3-campaigns-images.md) — кампании v2 и images/QR.
