# AI-assisted gold BCubed (шаблонная группировка, НЕ люди)

Документов: 600; групп по typed-скелету: 302.

| Разбиение | BCubed P | BCubed R | BCubed F1 | ARI | Homogeneity | Completeness |
|---|---:|---:|---:|---:|---:|---:|
| baseline_cluster | 0.5669 | 1.0 | **0.7236** | 0.9472 | 0.7527 | 1.0 |
| predicted_cluster | 0.2676 | 1.0 | **0.4222** | 0.4097 | 0.5881 | 1.0 |

Оговорка: gold построен алгоритмически (typed skeleton, переменные заменены слотами); это не человеческая разметка и не заменяет её — дополнительная проверка BCubed к прокси-gold (`docs/notes/sprint3-campaigns.md`).
