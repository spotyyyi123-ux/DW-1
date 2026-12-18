"""SQLite-хранилище Evidence и фидбека для API (SPEC §3, M7)."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def db_path() -> Path:
    return Path(os.environ.get("DW1_API_DB", str(ROOT / "data" / "feedback.db")))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute(
        "CREATE TABLE IF NOT EXISTS messages ("
        "message_id TEXT PRIMARY KEY, evidence_json TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS feedback ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT NOT NULL, "
        "axis TEXT, verdict TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL)"
    )
    return con


def save_message(evidence: dict) -> str:
    message_id = str(evidence.get("message_id", ""))
    con = _connect()
    try:
        con.execute(
            "INSERT OR REPLACE INTO messages (message_id, evidence_json, created_at) "
            "VALUES (?, ?, ?)",
            (message_id, json.dumps(evidence, ensure_ascii=False), _now()),
        )
        con.commit()
    finally:
        con.close()
    return message_id


def get_message(message_id: str) -> dict | None:
    con = _connect()
    try:
        row = con.execute(
            "SELECT evidence_json FROM messages WHERE message_id = ?", (message_id,)
        ).fetchone()
    finally:
        con.close()
    return json.loads(row["evidence_json"]) if row else None


def save_feedback(message_id: str, axis: str, verdict: str, note: str = "") -> int:
    con = _connect()
    try:
        cur = con.execute(
            "INSERT INTO feedback (message_id, axis, verdict, note, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (message_id, axis, verdict, note, _now()),
        )
        con.commit()
        return int(cur.lastrowid or 0)
    finally:
        con.close()


def get_feedback(message_id: str) -> list[dict]:
    con = _connect()
    try:
        rows = con.execute(
            "SELECT id, message_id, axis, verdict, note, created_at FROM feedback "
            "WHERE message_id = ? ORDER BY id",
            (message_id,),
        ).fetchall()
    finally:
        con.close()
    return [dict(r) for r in rows]


def export_feedback(out_path: str | Path) -> int:
    """Экспорт фидбека в JSONL — датасет для дообучения (SPEC §6 W5)."""
    con = _connect()
    try:
        rows = con.execute(
            "SELECT message_id, axis, verdict, note, created_at FROM feedback ORDER BY id"
        ).fetchall()
    finally:
        con.close()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    return len(rows)
