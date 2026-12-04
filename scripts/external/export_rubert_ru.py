"""Внешний экспорт RuBERT CLS-эмбеддингов по официальному примеру модели."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Нужен внешний CUDA GPU")
    rows = [json.loads(line) for line in args.benchmark.read_text().splitlines()]
    for row in rows:
        digest = hashlib.sha256(row["text"].replace("\r\n", "\n").strip().encode()).hexdigest()
        if row["dataset"] != "coat" or row["language"] != "ru" or digest != row["text_sha256"]:
            raise ValueError("Нужны неизменённые публичные RU-тексты CoAT")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False)
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, token=False, use_safetensors=True, trust_remote_code=False
    ).to("cuda").eval()
    features = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        inputs = tokenizer([row["text"] for row in batch], padding=True,
                           truncation=True, max_length=512, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model(**inputs).last_hidden_state[:, 0, :]
            features.append(torch.nn.functional.normalize(output).cpu().numpy())
        if start % 80 == 0:
            print(f"Эмбеддинги {min(start + 8, len(rows))}/{len(rows)}", flush=True)
    matrix = np.concatenate(features)
    if not np.isfinite(matrix).all():
        raise ValueError("Неконечные эмбеддинги")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, embeddings=matrix,
                        text_sha256=np.array([row["text_sha256"] for row in rows], dtype="U64"))
    temporary.replace(args.out)
    manifest = {
        "status": "completed", "model": MODEL, "revision": REVISION, "license": "MIT",
        "pooling": "CLS + L2, официальный пример модели", "max_length": 512,
        "n_rows": len(rows), "dimension": matrix.shape[1],
        "input_sha256": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
    }
    args.out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Готово {matrix.shape}", flush=True)


if __name__ == "__main__":
    main()
