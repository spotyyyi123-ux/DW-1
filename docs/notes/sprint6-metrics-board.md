# Sprint 6 — лидерборд метрик

Собрано из артефактов (`data/runs/*`, `reports/*`).

| Задача | Метод | Показатель |
|---|---|---|
| RU | Qwen2.5-0.5B, train_direction (Sprint 5) | AUC 0.5968 · F1 0.5147 · ECE 0.0581 · n=158 |
| RU | RU TF-IDF (Sprint 6) | AUC 0.6611 · F1 0.5156 · ECE 0.0469 · n=158 |
| RU | RU ensemble TF-IDF+Qwen (Sprint 6) | AUC 0.6484 · F1 0.5986 · ECE 0.043 · n=158 |
| RU | RU ensemble RuBERT+TF-IDF+Qwen (Sprint 6) | AUC 0.603 · F1 0.4812 · ECE 0.0754 · n=158 |
| RU | RU v5 лексический ансамбль (CoAT, 110k) | AUC 0.9001 · F1 0.7925 · ECE None · n=3994 |
| RU | gptneo (Sprint 3) | AUC 0.3816 · F1 0.381 · ECE 0.169 |
| RU | qwen (Sprint 3) | AUC 0.3608 · F1 0.4 · ECE 0.3125 |
| images | CIFAKE v3 clean (v2 0.87735 → 0.928925) | AUC 0.9289 · F1 0.8482 · ECE 0.065 · n=400 |
| images | CIFAKE v3 resize25 (v2 0.7259499999999999 → 0.8566499999999999) | AUC 0.8566 · F1 0.7424 · ECE 0.0764 · n=400 |
| images | CIFAKE v3 crop80 (v2 0.8131499999999999 → 0.896575) | AUC 0.8966 · F1 0.7905 · ECE 0.072 · n=400 |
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
