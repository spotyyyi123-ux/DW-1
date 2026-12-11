"""Дообучение RU-детектора на публичном CoAT только во внешней CUDA-среде."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dw1.models.ru_detector import REPO, REVISION

COAT_REVISION = "a2698e9e441144d39bedbc1d5812bb6351102d06"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/runs/ru-v5"))
    parser.add_argument("--cap", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Дообучение запускается только на внешнем GPU")
    seed = 20261211
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    root = args.root
    raw = Path("data/raw/coat/binary")
    for split in ["train", "validation"]:
        hf_hub_download(repo_id="RussianNLP/coat", repo_type="dataset", revision=COAT_REVISION,
                        filename=f"binary/{split}-00000-of-00001.parquet",
                        local_dir=raw.parent, token=False)
    subprocess.run([sys.executable, "scripts/prepare_ru_v5.py", "--raw", str(raw),
                    "--out", str(root), "--cap", str(args.cap)], check=True)
    frame = pd.read_parquet(root / "coat_fresh.parquet")
    # Test не используется ни для выбора эпохи, ни для ранней остановки.
    train = frame[frame.split == "train"].reset_index(drop=True)
    val = frame[frame.split == "validation"].reset_index(drop=True)
    meta_path = hf_hub_download(repo_id=REPO, revision=REVISION,
                                filename="inference.json", token=False)
    import re
    rules = json.loads(Path(meta_path).read_text())["normalize"]

    def normalize(text):
        for rule in rules:
            text = re.sub(rule["pattern"], rule["replacement"], text, flags=re.MULTILINE)
        return text.strip()

    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION, token=False,
                                               trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.initial) if args.initial else REPO,
        **({} if args.initial else dict(revision=REVISION, token=False)),
        use_safetensors=True, trust_remote_code=False).to("cuda")

    def collate(rows):
        encoded = tokenizer([normalize(row["text"]) for row in rows], truncation=True,
                            max_length=512, padding=True, return_tensors="pt")
        return {k: v.to("cuda") for k, v in encoded.items()}, torch.tensor(
            [row["label"] for row in rows], device="cuda")

    train_loader = DataLoader(train[["text", "label"]].to_dict("records"), batch_size=16,
                              shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val[["text", "label"]].to_dict("records"), batch_size=32,
                            collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    history, best = [], -1.0
    checkpoint = root / "checkpoint"
    for epoch in range(args.epochs):
        model.train()
        for step, (inputs, labels) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(**inputs, labels=labels).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if step % 200 == 0:
                print(f"Эпоха {epoch + 1}, шаг {step}, loss={float(loss):.4f}", flush=True)
        model.eval()
        probabilities, labels_all = [], []
        with torch.inference_mode():
            for inputs, labels in val_loader:
                probabilities.extend(model(**inputs).logits.softmax(-1)[:, 1].cpu().tolist())
                labels_all.extend(labels.cpu().tolist())
        auc = float(roc_auc_score(labels_all, probabilities))
        history.append(dict(epoch=epoch + 1, validation_auc=auc))
        print(history[-1], flush=True)
        if auc > best:
            best = auc
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
    # В ONNX — только выбранная по validation модель; никакого выбора по test.
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, use_safetensors=True).cpu().eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask).logits

    sample = tokenizer("Пример русского текста для экспорта модели", return_tensors="pt")
    onnx_path = root / "adapted.onnx"
    torch.onnx.export(Wrapper(model), (sample["input_ids"], sample["attention_mask"]),
                      str(onnx_path), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                      "attention_mask": {0: "batch", 1: "sequence"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(onnx_path), str(root / "adapted_int8.onnx"), weight_type=QuantType.QInt8)
    (root / "training.json").write_text(json.dumps(dict(
        seed=seed, base_repo=REPO, base_revision=REVISION, epochs=args.epochs, lr=args.lr,
        initial=str(args.initial) if args.initial else None,
        batch_size=16, max_length=512, history=history,
        selection="maximum validation AUC; test never used",
        n_train=len(train), n_validation=len(val), gpu=torch.cuda.get_device_name(0)), indent=2))
    print("Дообучение и экспорт завершены", flush=True)


if __name__ == "__main__":
    main()
