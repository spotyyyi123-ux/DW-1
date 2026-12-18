"""Audit preparation and independent human review progress for a frozen population."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dw1.campaigns.human_review import PROTOCOL, payload_for, read_package
from dw1.campaigns.v2 import load_embeddings
from dw1.eval.campaign_review import compare_reviewers, read_rows, validate_rows
from dw1.eval.human_gold import file_sha256, validate_human_rows


def inspect_review(package: dict, rows: list[dict]) -> tuple[dict, str]:
    """Accept an exact draft or a declared independent review of the frozen package."""
    expected = {row["id"]: row for row in payload_for(package, "A")["rows"]}
    manifest = package["manifest"]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Malformed annotation file")
    ids = [row.get("id") for row in rows]
    if any(not isinstance(doc_id, str) for doc_id in ids):
        raise ValueError("Malformed document ID")
    if len(ids) != len(expected) or set(ids) != set(expected):
        raise ValueError("Annotation file must cover the entire frozen population")
    authors = {row.get("annotator") for row in rows}
    slots = {row.get("reviewer_slot") for row in rows}
    sources = {row.get("annotation_source") for row in rows}
    if len(authors) != 1 or len(slots) != 1 or len(sources) != 1:
        raise ValueError("Each file must belong to one reviewer, slot and annotation source")
    author, slot, source = next(iter(authors)), next(iter(slots)), next(iter(sources))
    if not isinstance(author, str) or not author.strip() or author.strip() != author:
        raise ValueError("Invalid reviewer identity")
    if author.casefold().startswith(("proxy-", "automated-", "ui-test")):
        raise ValueError("Proxy or UI test identities do not count as human reviewers")
    if slot not in ("A", "B", "C") or source not in ("human", "unconfirmed"):
        raise ValueError("Unsupported reviewer slot or annotation source")
    resolved = 0
    unsure = 0
    for row in rows:
        target = expected[row["id"]]
        if (
            row.get("package_id") != manifest["package_id"]
            or row.get("text_sha256") != target["text_sha256"]
            or row.get("predicted_cluster") != target["predicted_cluster"]
            or row.get("protocol") != PROTOCOL
            or row.get("stage") != "independent"
        ):
            raise ValueError("Annotation does not match the frozen package or independent protocol")
        group, review = row.get("gold_group"), row.get("review")
        if not isinstance(group, str) or group != group.strip():
            raise ValueError("Invalid group string")
        if review not in ("", "near-dup", "different", "unsure"):
            raise ValueError("Invalid review choice")
        if "text" in row:
            raise ValueError("Use text-free reviewer exports")
        if source == "unconfirmed" and (
            row.get("human_confirmed") is not False or row.get("independent_confirmed") is not False
        ):
            raise ValueError("Draft must not contain human confirmation")
        resolved += int(bool(group) and review in ("near-dup", "different"))
        unsure += int(review == "unsure")
    complete = source == "human"
    if complete:
        validate_human_rows(rows, independent=True)
        validate_rows(rows, manifest, package["campaigns"])
    return {
        "slot": slot,
        "stage": "complete_declared_independent" if complete else "unconfirmed_draft",
        "resolved_documents": resolved,
        "unsure_documents": unsure,
        "remaining_documents": len(expected) - resolved,
    }, author


def audit(
    package_path: Path, review_paths: list[Path], embeddings_path: Path | None = None
) -> tuple[dict, dict | None]:
    package = read_package(package_path)
    progress = []
    rejected = []
    complete_rows = []
    complete_hashes = []
    slots: set[str] = set()
    authors: set[str] = set()
    for path in review_paths:
        checksum = file_sha256(path)
        try:
            rows = read_rows(path)
            entry, author = inspect_review(package, rows)
            # Multiple versions from the same person are not additional votes.
            key = author.casefold()
            if key in authors or entry["slot"] in slots:
                raise ValueError("Provide only one current export per person and slot")
        except (ValueError, KeyError, TypeError):
            rejected.append(
                {"sha256": checksum, "reason": "invalid, test-only, or duplicate export"}
            )
            continue
        authors.add(key)
        slots.add(entry["slot"])
        progress.append({**entry, "sha256": checksum})
        if entry["stage"] == "complete_declared_independent":
            complete_rows.append(rows)
            complete_hashes.append(checksum)

    embeddings = None
    if embeddings_path is not None:
        vectors, metadata = load_embeddings(embeddings_path, package["documents"])
        if metadata.get("package_id") != package["manifest"]["package_id"]:
            raise ValueError("Embedding package ID mismatch")
        if not metadata.get("model") or not metadata.get("revision"):
            raise ValueError("Missing embedding model provenance")
        embeddings = {
            "sha256": file_sha256(embeddings_path),
            "model": metadata["model"],
            "revision": metadata["revision"],
            "dimension": int(vectors.shape[1]),
        }
    agreement = compare_reviewers(complete_rows) if len(complete_rows) >= 2 else None
    private = None
    if agreement is not None:
        # Keep names/group labels/IDs in a private file for the adjudicating human.
        disputed = agreement["disagreement_ids"]
        groups: list[dict[str, list[str]]] = []
        for rows in complete_rows:
            by_group: dict[str, list[str]] = {}
            for row in rows:
                by_group.setdefault(row["gold_group"], []).append(row["id"])
            groups.append({row["id"]: sorted(by_group[row["gold_group"]]) for row in rows})
        private = {
            "protocol": PROTOCOL,
            "package_id": package["manifest"]["package_id"],
            "reviewer_annotations_sha256": complete_hashes,
            "reviewer_order": agreement["reviewers"],
            "disagreements": [
                {"id": doc_id, "memberships": [group[doc_id] for group in groups]}
                for doc_id in disputed
            ],
            "adjudication_required": bool(disputed),
            "human_confirmed": False,
        }
    done = len(complete_rows)
    needs_adjudication = bool(agreement and agreement["n_disagreements"])
    next_steps = []
    if done < 2:
        next_steps.append("collect at least two complete independent human exports")
    if needs_adjudication:
        next_steps.append("human adjudication of disputed groups")
    if embeddings is None:
        next_steps.append("obtain real package-bound external embeddings")
    if done >= 2 and not needs_adjudication and embeddings is not None:
        next_steps.append("run human-gold evaluation with one unanimous independent final")
    public = {
        "task": "Sprint 7 task 3",
        "package_id": package["manifest"]["package_id"],
        "source_archive_sha256": package["source_sha256"],
        "n_documents": len(package["documents"]),
        "n_source_clusters": len(package["campaigns"]["clusters"]),
        "minimum_independent_reviewers": 2,
        "received_independent_annotations": done,
        "confirmed_document_reviews": done * len(package["documents"]),
        "review_progress": sorted(progress, key=lambda x: x["slot"]),
        "rejected_exports": rejected,
        "empty_slots": sorted({"A", "B", "C"} - slots),
        "n_disagreements": agreement["n_disagreements"] if agreement else None,
        "embeddings": embeddings,
        "human_bcubed_f1": None,
        "status": "evaluation_pending",
        "next_steps": next_steps,
        "raw_text_published": False,
    }
    return public, private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, nargs="*", default=[])
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--private-disagreements", type=Path)
    args = parser.parse_args()
    public, private = audit(args.package, args.reviews, args.embeddings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.private_disagreements and private is not None:
        args.private_disagreements.parent.mkdir(parents=True, exist_ok=True)
        args.private_disagreements.write_text(
            json.dumps(private, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(public, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
