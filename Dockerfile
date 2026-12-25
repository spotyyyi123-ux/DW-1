# syntax=docker/dockerfile:1
# DW-1 — API + веб-интерфейс аналитика (SPEC §3, §4, M7).
# Сборка:  docker build -t dw1:local .
# Запуск:  docker run --rm -p 8000:8000 dw1:local
# UI/health: http://127.0.0.1:8000/  и  http://127.0.0.1:8000/v1/ui/status
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DW1_REPO_ROOT=/app \
    DW1_API_DB=/app/state/feedback.db

WORKDIR /app

# libzbar0 — pyzbar (QR); libglib2.0-0 / libgomp1 — OpenCV и sklearn в slim-образе.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libzbar0 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Код и метаданные: extras [api] (FastAPI/uvicorn), [images] (OpenCV/pyzbar), [ru] (onnxruntime).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[api,images,ru]" \
    && useradd --create-home --uid 10001 dw1 \
    && mkdir -p /app/data /app/reports /app/state \
    && chown -R dw1:dw1 /app

# Остальные каталоги — после установки зависимостей (быстрее пересборка).
COPY --chown=10001:10001 scripts ./scripts
COPY --chown=10001:10001 docs ./docs
COPY --chown=10001:10001 tests ./tests
# features-детектор и референс-бенчмарк DoctorWeb1 (нужны для полей отчёта/вердикта)
COPY --chown=10001:10001 reference ./reference

USER dw1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/ui/status', timeout=4)"

CMD ["python", "-m", "uvicorn", "dw1.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
