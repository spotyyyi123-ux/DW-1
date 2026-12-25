"""Собрать новый лицензированный бенчмарк для атак v2 из LLMGen и Nazario.

Скрипт намеренно не является заменой замороженному пакету Sprint 6: это новый
эксперимент на тех же публичных источниках с новым отбором. Для каждого
кандидата сверяются training-хэши обеих моделей из `models.json`, чтобы
исключить утечку. Сырые письма остаются в `data/`, в git они не попадают.

Запуск:
    python scripts/fetch_datasets.py llmgen-phishing
    python scripts/fetch_datasets.py nazario
    python scripts/build_attack_bench_licensed.py
    python scripts/attacks_v2.py prepare --benchmark data/sprint2/bench_attacks_licensed_new \
        --provenance docs/examples/attacks-v2-provenance-licensed.json \
        --out data/runs/sprint6/attacks/package_new --expected-messages 390
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import mailbox
import re
import shutil
from datetime import datetime, timezone
from email import policy
from email.header import decode_header
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import format_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLMGEN = ROOT / "data" / "raw" / "llmgen-phishing" / "GPT_Phishing_Email_dataset.csv"
NAZARIO = ROOT / "data" / "raw" / "nazario"
MODELS = ROOT / "data" / "runs" / "sprint6" / "attack_models" / "models.json"
OUT = ROOT / "data" / "sprint2" / "bench_attacks_licensed_new"
SELECTION_SALT = "dw1-new-licensed-attack-2026-12-25"
MIN_BODY_CHARS = 800
MAX_PROTECTED_SPANS = 5

LLMGEN_PATTERN = re.compile(
    r"Subject:\s*(?P<subject>.+?)\s+From:\s*(?P<sender>\S+@\S+)\s+(?P<body>.*)",
    re.DOTALL,
)
PROTECTED_SPAN = re.compile(
    r"https?://[^\s<>\"']+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\d+(?:[.,:/-]\d+)*"
)
HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")
GREETING = re.compile(r"(?i)(?<!\w)(?:Dear|Hello|Hi|Greetings)\b")
NAZARIO_YEARS = (2023, 2024, 2025)

COUNTS = {"ai_phishing": 200, "ai_legit": 100, "human_phishing": 90}
LABELS = {
    "ai_phishing": ("ai_generated", "phishing", "llmgen"),
    "ai_legit": ("ai_generated", "legitimate", "llmgen"),
    "human_phishing": ("human", "phishing", "nazario"),
}


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def clean_body(text: str, limit: int = 4000) -> str:
    text = HTML_TAG.sub(" ", text or "")
    text = html.unescape(text)
    return WHITESPACE.sub(" ", text).strip()[:limit]


def strip_llmgen_header(text: str) -> str:
    """Убрать служебный To:/Date:-префикс LLMGen, если дальше идёт приветствие."""
    if not text.lstrip().startswith("To:"):
        return text
    match = GREETING.search(text)
    if not match or match.start() > 1000:
        return text
    return text[match.start():].strip()


def decode_header_value(value) -> str:
    if not value:
        return ""
    out: list[str] = []
    for chunk, charset in decode_header(str(value)):
        if isinstance(chunk, bytes):
            for candidate in (charset, "utf-8", "latin-1"):
                if not candidate:
                    continue
                try:
                    out.append(chunk.decode(candidate))
                    break
                except (LookupError, UnicodeDecodeError, TypeError):
                    continue
            else:
                out.append(chunk.decode("utf-8", "replace"))
        else:
            out.append(chunk)
    return "".join(out)


def decode_payload(part) -> str:
    payload = part.get_payload(decode=True)
    if not payload:
        return ""
    for candidate in (part.get_content_charset(), "utf-8", "latin-1"):
        if not candidate:
            continue
        try:
            return payload.decode(candidate)
        except (LookupError, UnicodeDecodeError, TypeError):
            continue
    return payload.decode("utf-8", "replace")


def mbox_body(message) -> str:
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_type() == "text/plain":
                text = decode_payload(part)
                if text:
                    return clean_body(text)
        for part in message.walk():
            if part.get_content_type() == "text/html":
                text = decode_payload(part)
                if text:
                    return clean_body(text)
        return ""
    return clean_body(decode_payload(message))


def load_training_hashes(path: Path) -> tuple[set[str], set[str]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("training_hashes_complete") is not True:
        raise ValueError("models.json: training_hashes_complete != true")
    exact: set[str] = set()
    normalized: set[str] = set()
    for item in config["models"].values():
        exact.update(item.get("training_text_sha256", []))
        normalized.update(item.get("training_body_normalized_sha256", []))
    if not exact or not normalized:
        raise ValueError("models.json не содержит полных списков training-хэшей")
    return exact, normalized


def leaks(text: str, exact: set[str], normalized: set[str]) -> bool:
    variants = {text, text.rstrip("\n"), text + "\n", text.strip()}
    if any(sha_text(variant) in exact for variant in variants):
        return True
    normalized_hashes = {
        sha_text(normalize(text)),
        sha_text(normalize(text + "\n")),
    }
    return bool(normalized_hashes & normalized)


def load_llmgen(min_chars: int) -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = {"ai_phishing": [], "ai_legit": []}
    with LLMGEN.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                label = int(row["label"])
            except (TypeError, ValueError):
                continue
            if label not in (0, 1):
                continue
            match = LLMGEN_PATTERN.match((row.get("content") or "").strip())
            if not match:
                continue
            body = strip_llmgen_header(clean_body(match.group("body")))
            if len(body) < min_chars:
                continue
            kind = "ai_phishing" if label == 1 else "ai_legit"
            pools[kind].append(
                {
                    "kind": kind,
                    "subject": match.group("subject"),
                    "sender": match.group("sender"),
                    "body": body,
                }
            )
    return pools


def load_nazario(min_chars: int) -> list[dict]:
    items: list[dict] = []
    for year in NAZARIO_YEARS:
        path = NAZARIO / f"phishing-{year}"
        if not path.exists():
            raise FileNotFoundError(f"нет {path}; запустите scripts/fetch_datasets.py nazario")
        for message in mailbox.mbox(path, create=False):
            try:
                body = mbox_body(message)
            except Exception:  # noqa: BLE001 — повреждённые письма не должны ронять сборку
                continue
            if len(body) < min_chars:
                continue
            items.append(
                {
                    "kind": "human_phishing",
                    "subject": decode_header_value(message.get("Subject")),
                    "sender": decode_header_value(message.get("From")),
                    "body": body,
                }
            )
    return items


def safe_header(value: str, fallback: str) -> str:
    value = " ".join((value or "").replace("\r", " ").replace("\n", " ").split())
    return value[:200] or fallback


def make_message(item: dict, index: int) -> bytes:
    message = EmailMessage()
    message["From"] = safe_header(item["sender"], "unknown@example.org")
    message["To"] = "user@example.org"
    message["Subject"] = safe_header(item["subject"], "(no subject)")
    message["Date"] = format_datetime(datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc))
    message["Message-ID"] = f"<new-licensed-{item['kind']}-{index:04d}@bench.example>"
    message.set_content(item["body"])
    return message.as_bytes()


def extract_body(data: bytes) -> str:
    """Повторяет `scripts.attacks_v2.body_text` для уже собранного письма."""
    message = BytesParser(policy=policy.default).parsebytes(data)
    texts: list[str] = []
    for part in message.walk():
        if (
            part.get_content_type() == "text/plain"
            and part.get_content_disposition() != "attachment"
        ):
            value = part.get_content()
            if not isinstance(value, str):
                raise ValueError("non-text plain body")
            if value:
                texts.append(value)
    return "\n\n".join(texts)


def select(
    items: list[dict],
    count: int,
    seen: set[str],
    exact: set[str],
    normalized: set[str],
    min_chars: int,
    max_spans: int | None,
) -> list[tuple[bytes, dict]]:
    items = [item for item in items if not leaks(item["body"], exact, normalized)]
    items.sort(
        key=lambda item: sha_text(
            SELECTION_SALT + "\n" + item["kind"] + "\n" + normalize(item["body"])
        )
    )
    selected: list[tuple[bytes, dict]] = []
    for item in items:
        if len(selected) >= count:
            break
        data = make_message(item, len(selected))
        try:
            body = extract_body(data)
        except ValueError:
            continue
        if len(body) < min_chars or leaks(body, exact, normalized):
            continue
        if max_spans is not None and len(PROTECTED_SPAN.findall(body)) > max_spans:
            continue
        key = normalize(body)
        if key in seen:
            continue
        seen.add(key)
        selected.append((data, item))
    if len(selected) < count:
        kind = items[0]["kind"] if items else "unknown"
        raise ValueError(f"{kind}: найдено только {len(selected)} из {count} подходящих писем")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--min-chars", type=int, default=MIN_BODY_CHARS)
    parser.add_argument("--max-spans", type=int, default=MAX_PROTECTED_SPANS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not LLMGEN.is_file():
        raise SystemExit(
            f"нет {LLMGEN}; запустите scripts/fetch_datasets.py llmgen-phishing"
        )
    if not args.models.is_file():
        raise SystemExit(f"нет {args.models}; нужны training-хэши моделей атак v2")
    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            raise SystemExit(f"каталог {args.out} не пуст; используйте --force")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    exact, normalized = load_training_hashes(args.models)
    pools = load_llmgen(args.min_chars)
    pools["human_phishing"] = load_nazario(args.min_chars)
    seen: set[str] = set()
    rows: list[tuple[str, str, str, str]] = []
    candidates: dict[str, int] = {}
    selected_counts: dict[str, int] = {}
    for kind, count in COUNTS.items():
        cap = None if kind == "human_phishing" else args.max_spans
        candidates[kind] = sum(
            1
            for item in pools[kind]
            if not leaks(item["body"], exact, normalized)
            and (cap is None or len(PROTECTED_SPAN.findall(item["body"])) <= cap)
        )
        selected = select(
            pools[kind], count, seen, exact, normalized, args.min_chars, cap
        )
        selected_counts[kind] = len(selected)
        for index, (data, _item) in enumerate(selected):
            name = f"{kind}_{index:03d}.eml"
            (args.out / name).write_bytes(data)
            provenance, intent, source = LABELS[kind]
            rows.append((name, provenance, intent, source))

    labels_path = args.out / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "provenance", "intent", "source"])
        writer.writerows(rows)

    manifest = {
        "schema_version": 1,
        "purpose": "new-licensed-attack-benchmark",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_salt": SELECTION_SALT,
        "min_body_chars": args.min_chars,
        "max_protected_spans": args.max_spans,
        "strip_llmgen_headers": True,
        "counts": selected_counts,
        "candidate_counts": candidates,
        "training_hash_counts": {
            "text": len(exact),
            "normalized": len(normalized),
        },
        "models_manifest_sha256": sha_file(args.models),
        "sources": {
            "llmgen": {
                "file": str(LLMGEN.relative_to(ROOT)),
                "sha256": sha_file(LLMGEN),
            },
            "nazario": [
                {
                    "file": str((NAZARIO / f"phishing-{year}").relative_to(ROOT)),
                    "sha256": sha_file(NAZARIO / f"phishing-{year}"),
                }
                for year in NAZARIO_YEARS
            ],
        },
        "note": "Новый отбор на тех же публичных источниках; не замена Sprint 6.",
    }
    (args.out / "selection.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"готово: {args.out}")
    for kind, count in selected_counts.items():
        print(f"  {kind}: {count} (кандидатов после фильтра: {candidates[kind]})")
    print(f"  labels: {labels_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
