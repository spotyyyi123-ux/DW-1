# Sprint 6 — атаки v2: локальная предварительная оценка (390 писем)

Пакет: `data/runs/sprint6/attacks/package` (390 писем: 78 validation / 312 test;
200 LLMGen AI-фишинг + 100 LLMGen AI-легит + 90 Nazario human — только лицензионные источники).
Скрипт: `scripts/attacks_v2_partial.py`; артефакт: `data/runs/sprint6/attacks/partial_eval.json`.

## Что посчитано

- **7 скриптовых атак** (paraphrase, back_translation, synonym_replacement,
  sentence_reordering, typo_injection, homoglyphs_zerowidth, burstiness_split_merge)
  на 4 уровнях силы — локально, без внешнего контура.
- Модели: TF-IDF provenance + intent (веса из `models/models.json`, хэши проверены).
- Порог: clean validation при FPR ≤ 1% (prov 0.812, intent 0.974), метрики — на test.
- **LLM-перефраз не включён** — требует внешнего прогона (1200 запросов, `requests.jsonl`).

## Результаты (test 312 писем × 4 силы)

| Атака | n | Prov TPR | Prov FPR | Intent TPR | Intent FPR |
|---|---:|---:|---:|---:|---:|
| clean | 312 | 0.9958 | 0.0556 | 0.4612 | 0.1125 |
| paraphrase (скриптовый) | 1248 | 0.9958 | 0.0556 | 0.4644 | 0.1125 |
| back_translation | 1248 | 0.9958 | 0.0556 | 0.4634 | 0.1125 |
| synonym_replacement | 1248 | 0.9958 | 0.0556 | 0.3847 | 0.1219 |
| sentence_reordering | 1248 | 0.9958 | 0.0556 | 0.4623 | 0.1062 |
| typo_injection | 1248 | 0.9854 | 0.0556 | 0.4418 | 0.1156 |
| homoglyphs_zerowidth | 1248 | **0.9667** | 0.0556 | **0.3276** | 0.0938 |
| burstiness_split_merge | 1248 | 0.9958 | 0.0556 | 0.4612 | 0.1125 |

## Выводы (честно)

1. **Provenance устойчив**: худший TPR 0.967 (гомоглифы), потеря 2.9 п.п.; typo — 1.0 п.п.
2. **Intent на этом subset слабый**: clean TPR 0.46 при FPR 11.3%. Модель intent обучена
   на seven+enron, а здесь «легитимные» — AI-письма LLMGen: доменный сдвиг. Это ограничение
   subset, а не спринта.
3. **Худшие атаки для intent**: гомоглифы (−13.4 п.п.), синонимы (−7.7 п.п.), typo (−1.9 п.п.).
4. **FPR на test 5.6%** при пороге, выбранном на validation ≤1% — порог не гарантирует FPR
   на test (маленькая validation); в отчёт как «достигнутый FPR», не «гарантия».
5. Критерий Sprint 6 на **600 письмах остаётся непроверенным**: это 390-письменный
   лицензионный subset; для LLM-перефраза нужен внешний прогон.

## Следующий шаг

Внешний прогон `package.zip` (1200 запросов) → `external_result.json` →
`python scripts/attacks_v2.py score ...` даст полную таблицу и кривые для 390 писем.
