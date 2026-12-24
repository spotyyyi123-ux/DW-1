from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_builds_api():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim" in text
    assert 'pip install --no-cache-dir -e ".[api,images,ru]"' in text
    assert "EXPOSE 8000" in text
    assert "uvicorn" in text and "dw1.api.app:app" in text
    assert "/v1/ui/status" in text  # HEALTHCHECK
    assert "USER dw1" in text


def test_dockerignore_excludes_local_state():
    lines = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert {"data", "reports", ".git", ".venv"} <= lines


def test_compose_runs_api_with_volumes():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    service = compose["services"]["api"]
    assert "8000:8000" in service["ports"]
    joined = " ".join(service["volumes"])
    assert "/app/data" in joined and "/app/reports" in joined and "/app/state" in joined
    assert service["environment"]["DW1_API_DB"] == "/app/state/feedback.db"
    assert "dw1-state" in compose["volumes"]
    showcase = compose["services"]["showcase"]
    assert "8080:80" in showcase["ports"]
    showcase_volumes = " ".join(showcase["volumes"])
    assert "/usr/share/nginx/html" in showcase_volumes
    assert "./site" in showcase_volumes
