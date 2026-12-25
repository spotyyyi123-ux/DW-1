# Локальный LLM-перефраз атак v2

Статус на 2026-12-24: окружение и модель развёрнуты на машине тимлида
(Windows 11, AMD Ryzen 5 3600, 32 ГБ RAM, NVIDIA GeForce RTX 4060 8 ГБ).
Сквозной тест на **4 синтетических письмах** пройден; реальный пакет на 390/600 писем
на машине отсутствует, поэтому метрик проекта здесь нет.

## Почему локально

Это прямое решение владельца проекта на этой сессии: запускать
`scripts/external/run_attacks_v2.py` на локальной CUDA-видеокарте, не отправляя письма
в Colab/облако. Это отступление от общего правила `AGENTS.md` «без torch/transformers
на локальных машинах»; для остальных машин правило не меняется. Внешний контур по-прежнему
нужен для тех задач, где нет локального GPU.

## Что установлено

| Компонент | Значение |
|---|---|
| Корень проекта | `D:\dw1` — git-репозиторий, remote `origin` = GitHub `spotyyyi123-ux/DW-1`, ветка `w2/local-llm-paraphrase` |
| Python | 3.12.14 (встроенный рантайм DSH), venv `D:\dw1\.venv` |
| PyTorch | 2.9.1+cu128, CUDA работает: `torch.cuda.is_available() == True`, capability 8.9 |
| Transformers | 4.57.6 |
| Модель | `Qwen/Qwen2.5-1.5B-Instruct` |
| Ревизия модели | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (40-char commit) |
| Кэш модели | `D:\dw1\.hf-cache` — задаёт переменную `HF_HOME` |
| Вес `model.safetensors` | SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` проверен |

Проверка GPU:

```powershell
& D:\dw1\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Ожидаемо: `2.9.1+cu128 True NVIDIA GeForce RTX 4060`.

## Запуск

Из `D:\dw1`. На машине нет системного Python, поэтому используется venv.

```powershell
cd D:\dw1
$env:HF_HOME = 'D:\dw1\.hf-cache'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

.\.venv\Scripts\python.exe scripts\external\run_attacks_v2.py `
  --package data\runs\sprint6\attacks\package `
  --out data\runs\sprint6\attacks\external-local `
  --paraphrase-model Qwen/Qwen2.5-1.5B-Instruct `
  --paraphrase-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 `
  --detector-model Qwen/Qwen2.5-1.5B-Instruct `
  --detector-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

`--package` — замороженный пакет атак (`manifest.json`, `variants.jsonl`, `requests.jsonl`,
`provenance.json`). Путь выше — стандартный для Sprint 6, но самого пакета в репозитории нет.
`--out` должен быть новым (или пустым): runner ведёт чекпойнты и не должен смешивать
прогоны с разными настройками. Для продолжения после обрыва используется тот же `--out`
и те же аргументы.

После генерации runner создаёт `paraphrases.partial.jsonl`, `external_variants.jsonl`,
`semantic_review.html`, `semantic_review.jsonl`, `fd_scores.parquet`,
`external_result.json`. Человеческая проверка смысла обязательна; автоматические проверки
не заменяют её.

### Важно про изменения runner

Локально в `scripts/external/run_attacks_v2.py` внесены две правки (и тесты к ним):

1. Защита URL ошибочно считала запятую/точку, перенесённую моделью к границе placeholder,
   частью URL. Теперь хвостовая пунктуация не валит корректный перефраз, но изменение самого
   URL/адреса/числа по-прежнему запрещено (`_protected_spans_survive`).
2. Число детерминированных попыток перефраза увеличено с 3 до 10
   (`MAX_REWRITE_ATTEMPTS`): Qwen2.5-1.5B периодически вставляет новое число (например,
   `24/7`) или меняет placeholder, и проверка протокола такое отвергает. Для длинных
   локальных прогонов бюджет можно увеличить флагом `--max-paraphrase-attempts`;
   значение попадает в `run_config.json`.

Из-за этого SHA-256 runner отличается от исходного: пакет атак, подготовленный **до** этих
правок, надо пересобрать через `scripts/attacks_v2.py prepare` перед запуском. Изменения
нужно провести через обычный MR и получить ревью, прежде чем использовать прогон как
результат проекта.

## Новый бенчмарк и direct-режим (2026-12-25)

Оригинальный пакет Sprint 6 на машине не найден. Для нового локального эксперимента
собран [новый лицензированный бенчмарк](new-licensed-attack-benchmark.md). На нём
Qwen2.5-1.5B плохо удерживает маскированные placeholder'ы, поэтому добавлен режим
`--preserve-mode direct`: модель видит настоящие URL/числа, а сохранение защищённых
span'ов проверяется после генерации. Режим `placeholders` остаётся по умолчанию;
режимы несовместимы по чекпойнтам и `run_config.json`.

## Тестовый прогон (не метрика проекта)

- Бенчмарк: 4 синтетических письма (`data/runs/local_smoke/bench`), 2 AI + 2 human,
  33 условия на письмо.
- Пакет: `data/runs/local_smoke/attacks/package`, 8 LLM-запросов.
- Результат: `data/runs/local_smoke/attacks/external` — 8/8 перефразов прошли
  автоматическую проверку, 132/132 вариантов получили FD-скор, `status: completed`,
  `skipped: []`. Всего сделано 24 генерации (были повторы).
- `semantic_review.jsonl` остаётся с пустыми отметками: это синтетика, не человеческое
  согласование и не допуск к проектным метрикам.

Проверка тестов:

```powershell
cd D:\dw1
$env:PYTHONPATH = 'D:\dw1\src'
.\.venv\Scripts\python.exe -m pytest -q tests\test_attacks_v2_inputs.py tests\test_attacks_v2_external.py
```

## Чего не хватает для реального прогона

В публичном GitHub (`main` и все ветки, PR, releases) нет ни `models.json`, ни
`prov_model.joblib`/`intent_model.joblib`, ни пакета 390/600 писем: `data/runs/` в git
не хранится.

| Артефакт | Где ожидается | Кто по ролям / откуда |
|---|---|---|
| Пакет 390 писем | `data/runs/sprint6/attacks/package` | Sprint 6, задача 2 (Ева) + Сергей; код готовил PR #12 (Жека) |
| `models.json`, `prov_model.joblib`, `intent_model.joblib` | `data/runs/sprint6/attack_models/` | собирает `scripts/build_models_manifest.py`; исходные модели — `data/runs/sprint2/*_model.joblib` (Алина, задача 1); `attested_by` в скрипте — «Сергей (тимлид, владелец моделей)» |
| 600 писем для критерия | `data/sprint2/bench/` | приватный бенчмарк; в git отсутствует |
| Provenance/лицензии | `docs/examples/attacks-v2-provenance-licensed.json` | публичные источники LLMGen (Apache-2.0) и Nazario (CC-BY-4.0); seven-phishing/Enron не входят |
| Human semantic review | `external/semantic_review.jsonl` | обязательна, автоматически не заполняется |

Чтобы получить `models.json` без готового архива, нужны не только два `.joblib`, но и
полные хэши обучающих текстов: `build_models_manifest.py` вычисляет их из датасетов
(`train_multi_gen.py`, `train_intent_model.py`). Поэтому проще запросить готовый архив
Sprint 6, чем пересобирать манифест.

## Ограничения

- Qwen2.5-1.5B — маленькая модель. Она может добавлять подписи, `Subject:`-строки и
  обобщения; часть таких правок автоматические правила пропускают (они не меняют
  защищённые URL/адреса/числа), но человеческая проверка их отклонит.
- Для 600-писемного критерия и окончательного результата нужен более сильный генератор
  или больший объём ручной перегенерации. Текущий прогон — инженерный smoke-test.
- `run_attacks_v2.py` не заменяет `scripts/attacks_v2.py score`: для финальных метрик
  нужны `models.json`, веса, одобренный `semantic_review.jsonl` и отдельный local scoring.
- Git установлен как переносимый MinGit 2.56.1.2 (без администратора):
  `C:\Users\Sergey\AppData\Local\Programs\MinGit\cmd\git.exe`. Для удобства можно добавить
  `...\MinGit\cmd` в `PATH` или вызывать git по полному пути.
