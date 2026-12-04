"""Check deployed image_signal scores against frozen benchmark predictions."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from dw1.models.image_detector import image_signal, sha256  # noqa: E402
from scripts.images_v2 import distort  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=ROOT / "data/runs/sprint6/images")
    a = ap.parse_args()
    model = a.run / "model.npz"
    cfg = json.loads(model.with_suffix(".json").read_text())
    if sha256(a.dataset) != cfg["protocol"]["dataset_sha256"]:
        raise ValueError("Dataset receipt mismatch")
    predictions = a.run / "predictions.parquet"
    if sha256(predictions) != cfg["predictions_sha256"]:
        raise ValueError("Prediction receipt mismatch")
    os.environ["DW1_IMAGE_MODEL"] = str(model.resolve())
    os.environ["DW1_IMAGE_ENCODER"] = str(a.encoder.resolve())
    frame = pd.read_parquet(predictions)
    records = []
    for label in (0, 1):
        rows = frame[(frame.split == "test") & (frame.label == label)]
        image_id = sorted(set(rows.image_id))[0]
        source = a.dataset.parent / "cifake" / image_id
        if sha256(source) != rows[rows.image_id == image_id].original_sha256.iloc[0]:
            raise ValueError("Image receipt mismatch")
        with Image.open(source) as image:
            for attack in ("clean", "resize25", "crop80"):
                payload = io.BytesIO()
                distort(image, attack).save(payload, format="PNG")
                signal = image_signal(payload.getvalue())
                if signal.get("status") != "scored" or signal.get("intent") != "unknown":
                    raise ValueError("Runtime scoring failed or image score affected intent")
                expected = float(
                    rows[(rows.image_id == image_id) & (rows.attack == attack)].p_ai.iloc[0]
                )
                error = abs(expected - signal["p_ai"])
                if error > 1e-6:
                    raise ValueError("Deployed runtime differs from frozen predictions")
                records.append(
                    dict(
                        image_id=image_id,
                        attack=attack,
                        expected=expected,
                        runtime=signal["p_ai"],
                        absolute_error=error,
                    )
                )
    result = dict(
        status="passed",
        checks=len(records),
        tolerance=1e-6,
        model_sha256=sha256(model),
        predictions_sha256=sha256(predictions),
        max_absolute_error=max(r["absolute_error"] for r in records),
        intent="unknown",
        records=records,
    )
    (a.run / "integration_check.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
