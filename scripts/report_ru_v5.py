"""Сводит измеренные результаты двух RU-вариантов в один итоговый отчёт."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dw1.extractors.text_utils import tokenize_words
from dw1.models.ru_detector import is_russian


def main():
    root = Path("data/runs/ru-v5")
    out = Path("reports/ru-v5")
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    adapted = json.loads((root / "adaptation_metrics.json").read_text(encoding="utf-8"))
    small_training = json.loads(Path("data/models/ru-v5-coat/training.json").read_text())
    large_training = json.loads(Path("data/models/ru-v5-coat-large/training.json").read_text())
    rows = ["# RU v5 · Итог Алины", "",
            "Детектор теперь вычисляет оценку нового русского текста на CPU; старый кэш не требуется.",
            "Готовый mini-frida и наше дополнительное дообучение CoAT — два отдельных варианта.",
            "", "| Вариант и проверка | n | ROC-AUC | Accuracy | F1 | ECE |",
            "|---|---:|---:|---:|---:|---:|"]
    cases = [("Готовый mini-frida · LLMTrace", original["metrics"]["llmtrace"]),
             ("Дообученный · прежний CoAT", adapted["metrics"]["coat_legacy"]),
             ("Дообученный · свежий CoAT", adapted["metrics"]["coat_fresh"]),
             ("Дообученный · перенос на LLMTrace", adapted["metrics"]["llmtrace_transfer"])]
    for title, record in cases:
        m = record["calibrated"]
        rows.append(f"| {title} | {m['n']} | {m['roc_auc']:.4f} | {m['accuracy']:.4f} | "
                    f"{m['f1']:.4f} | {m['ece']:.4f} |")
    rows += ["", "Порог AUC≥0.9 достигнут на LLMTrace готовой моделью и на прежнем CoAT адаптированной.",
             "На свежем CoAT порог не достигнут. AUC не равен доле правильных ответов.",
             "Дообучение под CoAT ухудшило перенос на LLMTrace; единого подтверждённого AUC≥0.9 для любого русского текста нет.",
             "По умолчанию используется готовый LLMTrace-вариант. CoAT-вариант включается явно.",
             "", "## Что обучено и как проверено", "",
             f"Сначала {small_training['epochs']} эпохи на {small_training['n_train']} CoAT-текстов, "
             f"затем {large_training['epochs']} на {large_training['n_train']}, "
             f"GPU {large_training['gpu']}.",
             f"CPU-экспорт выбран по {adapted['selection']['n_common_validation']} общей validation: "
             + adapted["selection"]["selected"] + ". Test не выбирал параметры и эпоху.",
             "На той же validation обучен Platt, порог решения 0.5. В metrics сохранены raw и calibrated результаты.",
             "Старый тест — те же 158 текстов Sprint 6; свежий — 2000 из исходной validation CoAT.",
             "Прежние 600 ID исключены из train. Контроль точных пересечений — overlap_audit.json.",
             "LSH фиксирован на datasketch 1.6.5; в неполных исходных группах CoAT возможна остаточная тематическая утечка.",
             "LLMTrace: 1000 validation и 2000 test, по одному на тему. Готовая модель знакома автору этого бенчмарка: это репликация, не новый слепой тест.",
             "", "## Рост на одном и том же свежем CoAT test", "",
             "| Метод | ROC-AUC |", "|---|---:|"]
    for title, key in [("Готовый mini-frida", "pretrained_coat_fresh"),
                        ("TF-IDF слова/символы + LR, 20k train", "linear_coat_fresh"),
                        ("Дообученная нейросеть", "coat_fresh")]:
        m = adapted["metrics"][key]
        rows.append(f"| {title} | {m.get('calibrated', m['raw'])['roc_auc']:.4f} |")
    rows += ["", "Парные bootstrap-интервалы прироста и интервалы AUC/ECE — в adaptation_metrics.json.",
             "", "## Запуск и границы", "",
             "[Команды для Windows, Linux и macOS](../../docs/notes/ru-v5.md). Обучение — внешний GPU; обычный вывод — локальный ONNX CPU без torch.",
             "Полная готовая модель и реальный ONNX-движок прошли CI на трёх ОС; адаптированные прогнозы измерены локально.",
             "Сквозной разбор нового синтетического письма прошёл, intent не изменился: integration.json. Это проверка подключения, не почтового качества.",
             "Модель читает начало до 512 токенов. Калибровка оценена на сбалансированных корпусах, не на распределении корпоративной почты.",
             "Лицензированных размеченных RU-писем нет. Поэлементный модуль не заменяет проверку почты и не закрывает оставшиеся командные атаки/human gold.",
             "CoAT и LLMTrace — Apache-2.0; исходный детектор и производные веса — MIT. Веса и исходные тексты вне Git."]
    coverage = {}
    for name, path in [("llmtrace", root / "llmtrace_holdout.parquet"),
                        ("coat_fresh", Path("data/runs/ru-v5-large/coat_fresh.parquet"))]:
        frame = pd.read_parquet(path)
        frame = frame[frame.split == "test"]
        eligible = frame.text.map(lambda text: is_russian(text) and len(tokenize_words(text)) >= 5)
        coverage[name] = dict(n_model_test=len(frame), n_body_path_eligible=int(eligible.sum()))
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    rows += ["", "Таблица качества относится к самой модели (все test-тексты). "
             f"В сквозной RU-маршрут проходят {coverage['llmtrace']['n_body_path_eligible']} "
             f"из {coverage['llmtrace']['n_model_test']} LLMTrace и "
             f"{coverage['coat_fresh']['n_body_path_eligible']} "
             f"из {coverage['coat_fresh']['n_model_test']} CoAT; короткие/неподдержанные входы могут дать unknown."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
