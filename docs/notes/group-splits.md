# Сплит по группам near-dup (SPEC §5)

Файлов: 600; групп: 596.

- **train**: 480 писем; источники {'enron_spam': 120, 'llmgen': 149, 'seven-phishing': 211}
- **validation**: 64 писем; источники {'enron_spam': 14, 'llmgen': 25, 'seven-phishing': 25}
- **test**: 56 писем; источники {'enron_spam': 16, 'llmgen': 26, 'seven-phishing': 14}

Метод: MinHash/LSH (порог 0.7) по 3-граммам слов темы+тела; группа целиком в один сплит.
Файл разметки: `data/bench_groups.csv`; метаданные — `data/splits.yaml` (email_group_splits).
