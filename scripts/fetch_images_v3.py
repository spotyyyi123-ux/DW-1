"""Public MIT CIFAKE train expansion, fixed seed20261204; no torch imports."""

from __future__ import annotations


def main():
    import argparse
    import concurrent.futures
    import hashlib
    import json
    import random
    import urllib.request
    from pathlib import Path

    import numpy as np
    from PIL import Image

    ap = argparse.ArgumentParser(
        description="Expand only the frozen CIFAKE train split; preserve validation/test"
    )
    ap.add_argument("--raw", type=Path, default=Path("data/raw/images-v2"))
    a = ap.parse_args()
    raw = a.raw
    cfg = json.loads((raw / "dataset.json").read_text())
    if cfg["license"] != "MIT":
        raise ValueError("Only the licensed frozen CIFAKE source may be expanded")
    rev = cfg["revision"]
    repo = "jordan-bird/CIFAKE-Real-and-AI-Generated-Synthetic-Images"

    def get(url):
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "DW1-images-v3-train-expansion"}),
            timeout=90,
        ) as r:
            return r.read()

    jobs = []
    existing = {r["path"] for r in cfg["rows"]}
    for label, folder in ((0, "REAL"), (1, "FAKE")):
        listing = json.loads(
            get(f"https://api.github.com/repos/{repo}/contents/DATASET/train/{folder}?ref={rev}")
        )
        listing = sorted(
            [
                r
                for r in listing
                if r["type"] == "file" and f"train/{folder}/{r['name']}" not in existing
            ],
            key=lambda r: r["name"],
        )
        random.Random(20261204 + label).shuffle(listing)
        if len(listing) < 300:
            raise ValueError("Not enough unused training candidates in the frozen listing")
        for row in listing[:300]:
            jobs.append(
                dict(
                    path=f"train/{folder}/{row['name']}",
                    split="train",
                    label=label,
                    url=row["download_url"],
                )
            )

    def download(row):
        path = raw / "cifake" / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(get(row["url"]))
        with Image.open(path) as im:
            pixel = np.asarray(im.convert("RGB")).tobytes()
        return dict(
            row,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            pixel_sha256=hashlib.sha256(pixel).hexdigest(),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        added = list(pool.map(download, jobs))
    seen = {r["pixel_sha256"] for r in cfg["rows"]}
    for row in added:
        if row["pixel_sha256"] not in seen:
            cfg["rows"].append(row)
            seen.add(row["pixel_sha256"])
    cfg["selection"] += (
        "; Sprint6: +300/class from remaining API train candidates seed20261204, validation/test unchanged"
    )
    cfg["n_unique"] = len(cfg["rows"])
    cfg["n_downloaded"] += len(added)
    (raw / "dataset-s6.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8", newline="\n")
    print(
        "Expanded population",
        len(cfg["rows"]),
        "train",
        sum(r["split"] == "train" for r in cfg["rows"]),
    )


if __name__ == "__main__":
    main()
