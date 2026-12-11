"""Русский ONNX-детектор: локальный вывод на CPU, без torch и облачных запросов."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = "toiletsandpaper/russian-ai-text-detector-mini-frida"
REVISION = "2dad4ea50f8b2c5eb3b08d64c2472ba52bab179c"
VERSION = f"ru-mini-frida-onnx@{REVISION}"
FILES = ("model.onnx", "tokenizer.json", "inference.json", "config.json", "README.md")
log = logging.getLogger(__name__)


def utf8_console() -> None:
    """Windows с перенаправленным stdout тоже должен печатать русские результаты."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_russian(text: str) -> bool:
    """Консервативный фильтр: короткий или преимущественно другой язык пропускается."""
    letters = re.findall(r"[^\W\d_]", text, re.UNICODE)
    cyrillic = re.findall(r"[А-Яа-яЁё]", text)
    return len(cyrillic) >= 20 and len(cyrillic) / max(1, len(letters)) >= 0.5


class RussianDetector:
    def __init__(self, directory: Path):
        # Не загружаем необязательные библиотеки, пока детектор не включён.
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("repo") != REPO or manifest.get("revision") != REVISION:
            raise ValueError("Неизвестная версия RU-модели")
        variant = manifest.get("variant", "pretrained")
        if variant not in {"pretrained", "coat-adapted"}:
            raise ValueError("Неизвестный вариант RU-модели")
        for name in FILES:
            if sha256(directory / name) != manifest["sha256"].get(name):
                raise ValueError(f"Повреждён файл RU-модели: {name}")
        self.config = json.loads((directory / "inference.json").read_text(encoding="utf-8"))
        if (self.config.get("labels") != ["human", "ai"]
                or self.config.get("max_length") != 512
                or self.config.get("output") != "logits"):
            raise ValueError("Неизвестный контракт RU-модели")
        self.rules = [(re.compile(r["pattern"], re.MULTILINE), r["replacement"])
                      for r in self.config["normalize"]]
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.config["pad_id"], pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "model.onnx"),
                                            sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        if self.inputs != {"input_ids", "attention_mask"}:
            raise ValueError("Неизвестные входы ONNX")
        self.manifest = manifest
        self.version = VERSION
        if variant == "coat-adapted":
            training = directory / "training.json"
            if sha256(training) != manifest.get("training_sha256"):
                raise ValueError("Не совпадает манифест дообучения")
            self.version = "ru-frida-coat-adapted@" + manifest["sha256"]["model.onnx"][:16]
        self.calibration = None
        calibration = directory / "calibration.json"
        if calibration.is_file():
            config = json.loads(calibration.read_text(encoding="utf-8"))
            if (config.get("model_sha256") != manifest["sha256"]["model.onnx"]
                    or not np.isfinite([config["coefficient"], config["intercept"]]).all()
                    or config["coefficient"] <= 0):
                raise ValueError("Некорректная калибровка RU-модели")
            self.calibration = config
            self.version += ":platt-" + sha256(calibration)[:12]

    def normalize(self, text: str) -> str:
        result = text[:self.config["max_chars"]]
        for pattern, replacement in self.rules:
            result = pattern.sub(replacement, result)
        return result.strip()

    def predict(self, texts: list[str]) -> np.ndarray:
        """Вероятность класса ai. Порядок классов проверен в манифесте модели."""
        if not texts:
            return np.empty(0)
        encoded = self.tokenizer.encode_batch([self.normalize(text) for text in texts])
        inputs = {"input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
                  "attention_mask": np.asarray([e.attention_mask for e in encoded],
                                               dtype=np.int64)}
        logits = np.asarray(self.session.run(["logits"], inputs)[0], dtype=float)
        if logits.shape != (len(texts), 2) or not np.isfinite(logits).all():
            raise ValueError("Некорректный результат ONNX")
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp[:, 1] / exp.sum(axis=1)

    def signal(self, text: str) -> dict | None:
        if not is_russian(text):
            return None
        probability = float(self.predict([text])[0])
        if self.calibration:
            clipped = np.clip(probability, 1e-7, 1 - 1e-7)
            z = self.calibration["coefficient"] * np.log(clipped / (1 - clipped))
            z += self.calibration["intercept"]
            probability = float(1 / (1 + np.exp(-np.clip(z, -700, 700))))
        label = "ai_generated" if probability >= 0.5 else "human"
        return dict(label=label, confidence=max(probability, 1 - probability),
                    model_version=self.version, evidence=[dict(
                        signal="ru_detector", weight=1.0, value=dict(
                            p_ai=probability, language="ru", calibrated=bool(self.calibration),
                            inference="onnx_cpu", max_tokens=512,
                            calibration_source=(self.calibration["source"]
                                                if self.calibration else None),
                            scope="general_ru_text_not_validated_on_emails",
                            variant=self.manifest.get("variant", "pretrained"),
                            model_version=self.version))])


@lru_cache(maxsize=2)
def _load(directory: str, mtime: int) -> RussianDetector:
    return RussianDetector(Path(directory))


def ru_signal(text: str) -> dict | None:
    directory = os.environ.get("DW1_RU_MODEL_DIR", str(
        Path(__file__).resolve().parents[3] / "data/models/ru-v5"))
    if not directory or not is_russian(text):
        return None
    try:
        manifest = Path(directory) / "manifest.json"
        if not manifest.is_file():
            return None
        calibration = Path(directory) / "calibration.json"
        mtime = max(manifest.stat().st_mtime_ns,
                    calibration.stat().st_mtime_ns if calibration.is_file() else 0)
        return _load(directory, mtime).signal(text)
    except Exception as exc:  # Ошибка необязательного движка не отключает ось intent.
        log.warning("RU-детектор не подключён: %s", exc)
        return None


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/ru-v5"))
    parser.add_argument("--text-file", type=Path, required=True)
    args = parser.parse_args()
    result = RussianDetector(args.model_dir).signal(args.text_file.read_text(encoding="utf-8"))
    print(json.dumps(result or {"label": "unknown", "reason": "нужен русский текст"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
