# DW-1 в Docker

Образ собирает API + веб-интерфейс аналитика (FastAPI + статика `src/dw1/api/web`).

## Сборка и запуск

```powershell
docker build -t dw1:local .
docker run --rm -p 8000:8000 dw1:local
```

Открыть http://127.0.0.1:8000/ ; healthcheck — http://127.0.0.1:8000/v1/ui/status.

С `data/` и `reports/` (модели, campaign_index, метрики для вкладки «Метрики»):

```powershell
docker run --rm -p 8000:8000 `
  -v "${PWD}/data:/app/data:ro" `
  -v "${PWD}/reports:/app/reports:ro" `
  -v dw1-state:/app/state `
  dw1:local
```

Или всё одной командой:

```powershell
docker compose up --build
```

## Что внутри образа

- `python:3.12-slim`, extras `pip install -e ".[api,images,ru]"` (FastAPI/uvicorn, OpenCV/pyzbar,
  onnxruntime; системные `libzbar0`, `libglib2.0-0`, `libgomp1`).
- Код, `scripts/`, `docs/`, `tests/` — из репозитория; `data/` и `reports/` в контекст сборки
  не входят (см. `.dockerignore`), а монтируются при запуске.
- Non-root пользователь `dw1` (uid 10001); приложение слушает `0.0.0.0:8000`.
- `DW1_REPO_ROOT=/app`, `DW1_API_DB=/app/state/feedback.db` — SQLite Evidence и фидбека.
- HEALTHCHECK: `GET /v1/ui/status` раз в 30 с (start-period 25 с).
- `uvicorn` — 1 воркер (достаточно для демо и приёмки; масштабирование — через `--workers`).

## Переменные окружения

| Переменная | По умолчанию в образе | Назначение |
|---|---|---|
| `DW1_REPO_ROOT` | `/app` | корень для путей `data/` и `reports/` |
| `DW1_API_DB` | `/app/state/feedback.db` | SQLite Evidence + фидбек |
| `DW1_PROV_MODEL` | `/app/data/runs/sprint2/prov_model.joblib` | модель происхождения (если файла нет — эвристика) |
| `DW1_INTENT_MODEL` | `/app/data/runs/sprint2/intent_model.joblib` | модель intent (если файла нет — эвристика) |
| `DW1_CAMPAIGN_INDEX` | `/app/data/runs/sprint1/campaign_index.json` | индекс кампаний для `/v1/campaign/{id}` |
| `DW1_IMAGE_MODEL` / `DW1_IMAGE_ENCODER` | не заданы | артефакты детектора изображений (без них — `model_unavailable`) |

## Проверка

```powershell
docker run --rm dw1:local python -m pytest -q tests/test_docker_config.py
docker compose ps
```

На машине без Docker проверено: чистая установка `pip install -e ".[api,images,ru]"` в новый venv
(Python 3.12) и запуск `uvicorn dw1.api.app:app` в этом окружении — `GET /`, `GET /v1/ui/status`,
`GET /v1/ui/demo`, `POST /v1/feedback` вернули 200, SQLite-файл создан. Сборку и запуск самого
образа (`docker build` / `docker run`) нужно подтвердить командами выше на машине с Docker.
