# RU-детектор со стилистическими признаками

Новый детектор учитывает длину предложений, разнообразие слов, повторы,
пунктуацию и форматирование. Он также сравнивает частотность сочетаний букв
и слов с профилями двух классов и использует оценку модели из PR №19.
Модель работает на CPU в scikit-learn. Подключение идёт через `DW1_RU_MODEL`.

## Первый прогон

На 4992 одинаковых тестовых текстах AUC вырос с **0.829588** до
**0.898253**, F1 с 0.742 до
0.799, ECE снизился с 0.026 до
0.018. 95% bootstrap-интервал AUC —
[0.890396, 0.905658]. Цель 0.900000
в этом прогоне осталась выше точечной оценки. Выбран ансамбль с равными весами,
его AUC на проверочной выборке 0.896886. Метрики и предсказания сохранены в
`data/runs/ru-style-stack-release`.

## Данные и сравнение

Обе модели проверяются на одних и тех же новых текстах из размеченной
части CoAT. Источник — [RussianNLP/CoAT](https://huggingface.co/datasets/RussianNLP/coat),
Apache-2.0, ревизия `a2698e9e441144d39bedbc1d5812bb6351102d06`, SHA исходных файлов
в `source.json`. Правила разбиения и ограничения CoAT описаны в
[статье авторов](https://www.cambridge.org/core/journals/natural-language-processing/article/coat-corpus-of-artificial-texts/7E2CA97E21663CC031FB6BAFE56E0046).

Профили классов строятся на 57 999 текстах из официального train. На других
32 000 текстах из него учится HistGradientBoosting с оценкой прежней модели
и признаками стиля. Сравнили два набора профилей и среднее сырых оценок двух моделей. Первый использует
последовательности из 2, 3, 4, 5, 6 и 8 символов. Второй добавляет слова,
биграммы, триграммы и их частотность с учётом предыдущих слов. Сравнение
кандидатов и финальная калибровка проводятся по validation.

Тест фиксирован до выбора модели. Из официальной размеченной validation
детерминированно выбраны 5000 текстов, которых не было в предыдущем эксперименте.
Проверка по индексированным пятисловным последовательностям исключила ещё восемь
примеров с Jaccard ≥ 0,8 по отношению к обучению, validation или прежним тестам.
Итоговый тест содержит 4992 текста. Два близких повтора также исключены из
validation. Первый символьный прогон выбрал свою конфигурацию на всех 2000
записях. Его сравнение с расширенным вариантом и финальная калибровка используют
одинаковые 1998 проверенных записей. Результаты итогового теста не участвуют
в выборе.

Качество измерено внутри CoAT. Форматирование и типы текстов могут отличаться
в русской почте, поэтому для её оценки нужен отдельный размеченный корпус.
Имена авторов, ID и порядок строк не используются как признаки.

## Повторное обучение на расширенной выборке

Второй прогон начат после результата 0.898253. Частотные профили остаются из
первого прогона. Для бустинга добавлены 24 000 ранее не использованных текстов
из официального train. На 1996 проверенных validation-примерах сравниваются
пары символьного и расширенного деревьев, в том числе комбинации с первым
прогоном. Порог целевой метрики остаётся 0.900000. Новый тест отобран до
выбора параметров и исключает ID, точные повторы и близкие совпадения с
предыдущими тестами. После проверки 21 близкого совпадения в тесте осталось
7979 текстов. На них оцениваются модель PR №19, первый ансамбль и выбранный
по validation вариант второго прогона.

## Запуск

В PowerShell из корня ветки с изменениями, в установленном окружении проекта:

```powershell
$env:PYTHONPATH = "src"
$env:DW1_RU_MODEL = (Resolve-Path data/runs/ru-style-stack-release/model.joblib).Path
python -m dw1 path/to/russian-email.eml
```

Пересчёт метрик из опубликованных предсказаний:

```bash
make eval RU_STYLE=1 RU_STYLE_OUT=data/runs/ru-style-stack-release
```

Для обучения подготовьте CoAT командой `python scripts/fetch_datasets.py coat`.
Предыдущие списки ID и веса уже находятся в `data/runs/ru-word-char-expanded`.
Оригинальные тексты автоматически сопоставляются с ID, метками и хешами.
Затем выполните из свежей рабочей копии:

```powershell
$env:PYTHONPATH = "src"
python -m scripts.train_ru_style --prepare-only
python -m scripts.audit_ru_style_holdout
python -m scripts.train_ru_style
New-Item -ItemType Directory -Force data/runs/ru-style-stack-words | Out-Null
Copy-Item data/runs/ru-style-stack/private_population.parquet,data/runs/ru-style-stack/holdout_audit.json,data/runs/ru-style-stack/source.json data/runs/ru-style-stack-words
python -m scripts.train_ru_style --enhanced --out data/runs/ru-style-stack-words
python -m scripts.select_ru_style --out data/runs/ru-style-retrain
python -m scripts.evaluate_ru_style --run data/runs/ru-style-retrain --score
```

Для повторного обучения символьной модели эти команды сразу исключают два
найденных повтора из validation. Списки тестовых примеров и правило выбора
зафиксированы в артефактах. Используйте веса из доверенного checkout проекта.

Чтобы повторить расширение на опубликованных весах первого прогона, сначала
локально восстановите его отбор текстов из закреплённого CoAT:

```powershell
$env:PYTHONPATH = "src"
python -m scripts.train_ru_style --prepare-only --out data/runs/ru-style-stack-release
python -m scripts.expand_ru_style --out data/runs/ru-style-retrain-expanded
python -m scripts.evaluate_ru_style --run data/runs/ru-style-retrain-expanded --score --reference data/runs/ru-style-stack-release/model.joblib
```
