import json
import re
import zipfile

import pytest

from dw1.campaigns.human_review import payload_for, read_package, write_human_packet
from dw1.campaigns.review import prepare


def source_package(tmp_path):
    docs = [
        {"id": f"{i:02}-{j:02}", "text": f"PRIVATE SOURCE {i} {j} <script>noop</script>"}
        for i in range(50)
        for j in range(12)
    ]
    clusters = [
        {
            "cluster_id": f"campaign-{i}",
            "size": 12,
            "members": [f"{i:02}-{j:02}" for j in range(12)],
        }
        for i in range(50)
    ]
    package = prepare(
        {"model_version": "TEST FIXTURE", "clusters": clusters},
        docs,
        {
            "dataset": "TEST FIXTURE",
            "source": "unit-test",
            "license": "test-only",
            "approved_by": "fixture",
            "external_allowed": True,
        },
    )
    root = tmp_path / "source"
    root.mkdir()
    for key, name in (("manifest", "manifest.json"), ("campaigns", "campaigns.json")):
        (root / name).write_text(json.dumps(package[key], ensure_ascii=False), encoding="utf-8")
    (root / "documents.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in docs), encoding="utf-8"
    )
    # Deliberate old proxy answers must NEVER populate independent human packets.
    (root / "annotation.jsonl").write_text(
        json.dumps({"gold_group": "proxy-prefilled", "annotator": "proxy-cosine"}), encoding="utf-8"
    )
    return root


def payload_from_page(path):
    page = path.read_text(encoding="utf-8")
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    return page, json.loads(match.group(1))


def test_private_packet_preserves_all_ids_but_never_seeds_proxy(tmp_path):
    source = read_package(source_package(tmp_path))
    out = tmp_path / "human"
    protocol = write_human_packet(source, out)
    expected_ids = {d["id"] for d in source["documents"]}
    for slot in "ABC":
        page, payload = payload_from_page(out / f"reviewer-{slot}.html")
        assert {r["id"] for r in payload["rows"]} == expected_ids
        assert payload["reviewer_slot"] == slot
        assert all(r["gold_group"] == r["review"] == "" for r in payload["rows"])
        assert "proxy-prefilled" not in page and "proxy-cosine" not in page
        assert "<script>noop</script>" not in page
    assert protocol["export_contains_raw_text"] is False
    assert json.loads((out / "status.json").read_text())["human_bcubed_f1"] is None
    with zipfile.ZipFile(out / "human-review.zip") as archive:
        assert set(archive.namelist()) == {
            "START.html",
            "INSTRUCTIONS.txt",
            "protocol.json",
            "status.json",
            "reviewer-A.html",
            "reviewer-B.html",
            "reviewer-C.html",
        }


def test_same_package_identity_for_two_reviewers(tmp_path):
    source = read_package(source_package(tmp_path))
    out = tmp_path / "two"
    write_human_packet(source, out, n_reviewers=2)
    assert not (out / "reviewer-C.html").exists()
    a, b = payload_for(source, "A"), payload_for(source, "B")
    assert a["package_id"] == b["package_id"] == source["manifest"]["package_id"]
    assert a["rows"] == b["rows"]
    with pytest.raises(ValueError, match="overwrite"):
        write_human_packet(source, out)


def test_source_zip_root_or_review_prefix_and_no_arbitrary_extraction(tmp_path):
    root = source_package(tmp_path)
    for prefix in ("", "review/"):
        path = tmp_path / ("prefixed.zip" if prefix else "root.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name in ("manifest.json", "campaigns.json", "documents.jsonl"):
                archive.write(root / name, prefix + name)
            archive.writestr("../../untrusted.py", "must never be extracted")
        package = read_package(path)
        assert len(package["documents"]) == 600
        assert len(package["source_sha256"]) == 64
        assert not (tmp_path / "untrusted.py").exists()


def test_source_tampering_is_rejected_before_packet_written(tmp_path):
    root = source_package(tmp_path)
    path = root / "documents.jsonl"
    path.write_text(
        path.read_text(encoding="utf-8").replace("PRIVATE SOURCE 0 0", "EDITED"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="changed"):
        read_package(root)


def test_incomplete_or_ambiguous_archive_rejected(tmp_path):
    root = source_package(tmp_path)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.write(root / "manifest.json", "manifest.json")
        archive.write(root / "manifest.json", "review/manifest.json")
    with pytest.raises(ValueError, match="ambiguous"):
        read_package(bad)


def _export_fixture(package, path, slot, author, *, draft=False, changed=False):
    from dw1.campaigns.human_review import PROTOCOL

    payload = payload_for(package, slot)
    rows = []
    for index, row in enumerate(payload["rows"]):
        group = row["predicted_cluster"]
        if changed and index == 0:
            group = "different-group"
        if draft and index >= 3:
            group = ""
        rows.append(
            {
                "id": row["id"],
                "predicted_cluster": row["predicted_cluster"],
                "text_sha256": row["text_sha256"],
                "package_id": payload["package_id"],
                "gold_group": group,
                "review": ("near-dup" if group else ""),
                "annotator": author,
                "reviewer_slot": slot,
                "annotation_source": "unconfirmed" if draft else "human",
                "protocol": PROTOCOL,
                "stage": "independent",
                "human_confirmed": not draft,
                "independent_confirmed": not draft,
            }
        )
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_sprint7_progress_does_not_promote_drafts_or_duplicate_people(tmp_path):
    from dw1.eval.review_progress import audit

    root = source_package(tmp_path)
    package = read_package(root)
    a = _export_fixture(package, tmp_path / "synthetic-a.jsonl", "A", "fixture-one")
    duplicate = _export_fixture(package, tmp_path / "synthetic-b.jsonl", "B", "fixture-one")
    draft = _export_fixture(package, tmp_path / "synthetic-c.jsonl", "C", "fixture-two", draft=True)
    public, private = audit(root, [a, duplicate, draft])
    assert public["received_independent_annotations"] == 1
    assert public["confirmed_document_reviews"] == 600
    assert len(public["rejected_exports"]) == 1
    assert public["review_progress"][1]["resolved_documents"] == 3
    assert public["human_bcubed_f1"] is None
    assert private is None
    assert "fixture-one" not in json.dumps(public)


def test_sprint7_private_disagreement_lists_partitions_without_deciding(tmp_path):
    from dw1.eval.review_progress import audit

    root = source_package(tmp_path)
    package = read_package(root)
    a = _export_fixture(package, tmp_path / "synthetic-a.jsonl", "A", "fixture-one")
    b = _export_fixture(package, tmp_path / "synthetic-b.jsonl", "B", "fixture-two", changed=True)
    public, private = audit(root, [a, b])
    assert public["received_independent_annotations"] == 2
    assert public["n_disagreements"] == 12
    assert public["human_bcubed_f1"] is None
    assert private["human_confirmed"] is False
    assert len(private["disagreements"]) == 12
    assert "PRIVATE SOURCE" not in json.dumps(private)


def test_sprint7_packet_uses_new_label_and_same_frozen_identity(tmp_path):
    package = read_package(source_package(tmp_path))
    out = tmp_path / "sprint7"
    protocol = write_human_packet(package, out, sprint=7)
    page, payload = payload_from_page(out / "reviewer-A.html")
    assert payload["sprint"] == 7
    assert payload["package_id"] == protocol["package_id"]
    assert all(not row["gold_group"] for row in payload["rows"])
    assert "Sprint 7" in (out / "START.html").read_text(encoding="utf-8")
