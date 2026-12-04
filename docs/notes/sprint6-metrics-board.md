# Sprint 6 — лидерборд метрик

Собрано из артефактов (`data/runs/*`, `reports/*`).

| Задача | Метод | Показатель |
|---|---|---|
| RU | Qwen2.5-0.5B, train_direction (Sprint 5) | AUC 0.5968 · F1 0.5147 · ECE 0.0581 · n=158 |
| RU | gptneo (Sprint 3) | AUC 0.3816 · F1 0.381 · ECE 0.169 |
| RU | qwen (Sprint 3) | AUC 0.3608 · F1 0.4 · ECE 0.3125 |
| images | CIFAKE clean | AUC 0.8773 · F1 0.8099 · ECE 0.067 · n=400 |
| images | CIFAKE resize25 | AUC 0.7259 · F1 0.6667 · ECE 0.423 · n=400 |
| images | CIFAKE crop80 | AUC 0.8131 · F1 0.6051 · ECE 0.1963 · n=400 |
| QR | QR raw | 28/36 (0.7778) |
| QR | QR v2 | 33/36 (0.9167) |
| campaigns | BCubed baseline | BCubed F1 0.9 · P 0.9294 · R 0.8724 |
| campaigns | BCubed LSH+HDBSCAN | BCubed F1 0.6891 · P 0.5408 · R 0.9494 |
| attacks | intent max degradation (7 атак, 600) | деградация 0.8% |
| attacks | v2 локально (390): худшая intent-атака homoglyphs_zerowidth | intent TPR 0.3276 · падение 13.36 п.п. · prov TPR 0.9667 |
| emails | stack (LR на train) | AUC 1.0 · F1 1.0 · ECE 0.0511 · n=23 |
| emails | stack @ FPR<=1% (thr=0.48) | AUC 1.0 · F1 1.0 · ECE 0.0511 · n=23 |

## Примечания

- QR: accuracy — доля корректно декодированных QR на синтетическом наборе.
- BCubed — прокси-gold (TF-IDF cosine); human gold — задача Жеки.
- Атаки: intent max degradation по 7 атакам на 600 письмах.
- emails: стекинг TF-IDF + Fast-DetectGPT (LR на train), test — общие письма.
