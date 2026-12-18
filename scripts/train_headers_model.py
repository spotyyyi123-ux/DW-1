"""Обученная модель на признаках заголовков (SPEC W3): HistGB → intent.

Признаки (частично категориальные): spf/dkim/dmarc, наличие reply_to/return_path/
list_unsubscribe/precedence/in_reply_to/references/x_mailer, число Received,
несовпадение доменов from↔return_path/reply_to, наличие message_id_domain/date_tz.

Сплит детерминированный по хэшу файла (80/10/10). Выход:
data/runs/tz_metrics/headers_model.json + docs/notes/headers-model.md.
Запуск: python scripts/train_headers_model.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dw1.ingest.mime import parse_eml  # noqa: E402

BENCH = ROOT / "data/sprint2/bench"
OUT = ROOT / "data/runs/tz_metrics/headers_model.json"
MD = ROOT / "docs/notes/headers-model.md"

DOMAIN_RE = re.compile(r"@([\w.-]+)")


def domain_of(value: str) -> str:
    m = DOMAIN_RE.search(str(value or ""))
    return m.group(1).lower().rstrip(">") if m else ""


def split_for(name: str) -> str:
    bucket = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else ("validation" if bucket < 9 else "test")


def features(headers: dict) -> list[float]:
    def code(value: str) -> float:
        return {"pass": 1.0, "fail": 2.0, "none": 3.0}.get(str(value or "").lower(), 0.0)

    def present(key: str) -> float:
        return 1.0 if str(headers.get(key) or "").strip() else 0.0

    received = headers.get("received")
    try:
        received_count = float(len(json.loads(str(received or "[]"))))
    except Exception:
        received_count = 0.0
    from_domain = domain_of(str(headers.get("from") or ""))
    return [
        code(str(headers.get("spf") or "")),
        code(str(headers.get("dkim") or "")),
        code(str(headers.get("dmarc") or "")),
        present("reply_to"),
        present("return_path"),
        present("list_unsubscribe"),
        present("precedence"),
        present("in_reply_to"),
        present("references"),
        present("x_mailer"),
        received_count,
        1.0 if from_domain and from_domain != domain_of(str(headers.get("return_path") or ""))
        and present("return_path") else 0.0,
        1.0 if from_domain and from_domain != domain_of(str(headers.get("reply_to") or ""))
        and present("reply_to") else 0.0,
        1.0 if from_domain else 0.0,
        present("message_id_domain"),
        present("date_tz"),
    ]


def main() -> int:
    rows = list(csv.DictReader((BENCH / "labels.csv").open(encoding="utf-8-sig")))
    data = []
    for row in rows:
        try:
            headers = parse_eml(BENCH / row["file"])["parts"].get("headers", {})
        except Exception:
            continue
        x = features(headers)
        y = 1 if row["intent"] in ("phishing", "spam") else 0
        data.append((row["file"], split_for(row["file"]), x, y))

    train = [d for d in data if d[1] == "train"]
    test = [d for d in data if d[1] == "test"]
    X_train = np.array([d[2] for d in train], dtype=float)
    y_train = np.array([d[3] for d in train], dtype=int)
    X_test = np.array([d[2] for d in test], dtype=float)
    y_test = np.array([d[3] for d in test], dtype=int)

    model = HistGradientBoostingClassifier(max_iter=100, random_state=42)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    result = {
        "task": "intent (headers→HistGB)",
        "n_train": len(train),
        "n_test": len(test),
        "auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, (proba >= 0.5).astype(int), zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, (proba >= 0.5).astype(int))), 4),
        "features": 16,
        "note": "сплит по хэшу файла; признаки — заголовки (headers extractor); "
                "на легит-письмах проверять отдельно",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    MD.write_text(
        "# Модель на признаках заголовков (SPEC W3)\n\n"
        f"HistGB на 16 признаках заголовков; train {len(train)}, test {len(test)}.\n\n"
        f"- ROC-AUC: **{result['auc']}**\n- F1 (malicious): **{result['f1']}**\n"
        f"- Accuracy: **{result['accuracy']}**\n\n"
        "Признаки: spf/dkim/dmarc, reply_to, return_path, list_unsubscribe, precedence, "
        "in_reply_to, references, x_mailer, число Received, несовпадения доменов "
        "from↔return_path/reply_to, message_id_domain, date_tz.\n\n"
        "Оговорки: сплит по хэшу файла (не по кампаниям); признаки только заголовков, "
        "без текста; перенос на другую почту не проверен.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
