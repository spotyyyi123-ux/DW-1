"""Smoke-check a running DW-1 browser workspace via its real HTTP API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def request(base: str, path: str) -> bytes:
    with urlopen(base + path, timeout=60) as response:
        return response.read()


def upload(base: str, filename: str, content: bytes) -> dict:
    boundary = "dw1-smoke-boundary"
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: message/rfc822\r\n\r\n"
        ).encode()
        + content
        + f"\r\n--{boundary}--\r\n".encode()
    )
    query = Request(
        base + "/v1/analyze",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urlopen(query, timeout=60) as response:
        return json.load(response)


def assert_rejected(base: str, filename: str, payload: bytes, status: int) -> None:
    try:
        upload(base, filename, payload)
    except HTTPError as exc:
        if exc.code == status:
            return
        raise
    raise AssertionError(f"Upload {filename!r} unexpectedly accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    base = parser.parse_args().url.rstrip("/")
    assert b"DW-1" in request(base, "/")
    assert b"data-theme" in request(base, "/assets/style.css")
    assert b"/v1/analyze" in request(base, "/assets/app.js")
    assert json.loads(request(base, "/v1/ui/status"))["status"] == "ready"
    artifact = json.loads(request(base, "/v1/ui/metrics"))
    assert set(artifact) >= {"ru", "images", "campaigns"}
    demo = json.loads(request(base, "/v1/ui/demo"))
    sample = (ROOT / "tests/fixtures/sample.eml").read_bytes()
    analyzed = upload(base, "sample.eml", sample)
    assert analyzed["message_id"] == demo["message_id"]
    assert set(analyzed["fusion"]) >= {"ai_provenance", "intent"}
    assert len(analyzed["signals"]) == 9
    assert analyzed["parts"]["subject"]["text"]
    assert_rejected(base, "sample.txt", sample, 400)
    assert_rejected(base, "empty.eml", b"", 400)
    print("Web UI: page, assets, metrics, demo, upload, signals and invalid files passed.")


if __name__ == "__main__":
    main()
