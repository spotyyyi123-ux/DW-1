"""Скачивает закреплённую ONNX-модель Apache/MIT-совместимого русского детектора."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dw1.models.ru_detector import FILES, REPO, REVISION, sha256


def main():
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/models/ru-v5"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        hf_hub_download(repo_id=REPO, revision=REVISION, filename=name,
                        local_dir=args.out, token=False)
    manifest = dict(repo=REPO, revision=REVISION, license="MIT",
                    source=f"https://huggingface.co/{REPO}/tree/{REVISION}",
                    sha256={name: sha256(args.out / name) for name in FILES})
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Готово: {args.out}")


if __name__ == "__main__":
    main()
