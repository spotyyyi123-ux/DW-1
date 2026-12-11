"""Импортирует собственный ONNX-экспорт из Colab с проверкой архива и данных."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from dw1.models.ru_detector import FILES, REPO, REVISION, sha256, utf8_console


def import_model(archive: Path, expected: str, base: Path, out: Path, benchmark: Path):
    if sha256(archive) != expected:
        raise ValueError("Архив не соответствует SHA-256 из внешнего запуска")
    allowed = {"model.onnx", "training.json", "coat_fresh.manifest.json", "semantic.json"}
    with ZipFile(archive) as z:
        if set(z.namelist()) != allowed or any(i.file_size > 150_000_000 for i in z.infolist()):
            raise ValueError("Неизвестное содержимое архива")
        training = json.loads(z.read("training.json"))
        if training["base_repo"] != REPO or training["base_revision"] != REVISION:
            raise ValueError("Не совпадает исходная модель")
        semantic = json.loads(z.read("semantic.json"))
        frame = pd.read_parquet(benchmark)
        actual = hashlib.sha256(frame[["id", "split", "label"]].sort_values("id")
                                .to_json(orient="records").encode()).hexdigest()
        if actual != semantic["split_sha256"]:
            raise ValueError("Локальные ID, метки и разбиение отличаются от GPU-обучения")
        out.mkdir(parents=True, exist_ok=True)
        for name in allowed:
            (out / name).write_bytes(z.read(name))
    for name in FILES:
        if name not in {"model.onnx", "README.md"}:
            shutil.copy2(base / name, out / name)
    inference = json.loads((out / "inference.json").read_text(encoding="utf-8"))
    inference["weights"] = "int8"
    (out / "inference.json").write_text(json.dumps(inference, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    shutil.copy2(base / "README.md", out / "UPSTREAM_MODEL_CARD.md")
    (out / "README.md").write_text(
        "# DW-1 · CoAT-adapted mini-frida\n\n"
        f"Base: {REPO}@{REVISION}, MIT.\n"
        f"Additional CoAT training: {training['n_train']} examples; "
        f"validation: {training['n_validation']}.\n"
        "These are modified weights. Upstream benchmark scores do not describe this export.\n"
        "See training.json and reports/ru-v5/adaptation_report.md for measured results.\n"
        "The upstream model card and its license declaration are retained in "
        "UPSTREAM_MODEL_CARD.md.\n", encoding="utf-8")
    manifest = dict(repo=REPO, revision=REVISION, variant="coat-adapted", license="MIT",
                    training_sha256=sha256(out / "training.json"),
                    sha256={name: sha256(out / name) for name in FILES},
                    archive_sha256=expected, split_sha256=actual)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--base", type=Path, default=Path("data/models/ru-v5"))
    parser.add_argument("--out", type=Path, default=Path("data/models/ru-v5-coat"))
    parser.add_argument("--benchmark", type=Path,
                        default=Path("data/runs/ru-v5/coat_fresh.parquet"))
    args = parser.parse_args()
    print(json.dumps(import_model(args.archive, args.sha256, args.base, args.out, args.benchmark),
                     indent=2))


if __name__ == "__main__":
    main()
