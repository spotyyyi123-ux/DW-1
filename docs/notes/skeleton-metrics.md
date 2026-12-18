# Точность скелета шаблона (прокси-метрика)

Кластеров: 50; среднее покрытие литеральными токенами: **99.80%**; кластеров с покрытием ≥80% участников: **50/50** (100%).

| Кластер | size | literal tokens | mean coverage | ≥0.8 |
|---|---:|---:|---:|---:|
| campaign-0 | 102 | 205 | 1.00 | 1.00 |
| campaign-1 | 97 | 196 | 1.00 | 1.00 |
| campaign-2 | 82 | 198 | 1.00 | 1.00 |
| campaign-3 | 19 | 72 | 1.00 | 1.00 |
| campaign-4 | 16 | 335 | 0.99 | 1.00 |
| campaign-5 | 15 | 54 | 1.00 | 1.00 |
| campaign-8 | 15 | 140 | 1.00 | 1.00 |
| campaign-10 | 13 | 181 | 0.97 | 1.00 |
| campaign-11 | 13 | 87 | 1.00 | 1.00 |
| campaign-7 | 12 | 73 | 1.00 | 1.00 |
| campaign-6 | 11 | 73 | 1.00 | 1.00 |
| campaign-12 | 9 | 73 | 1.00 | 1.00 |
| campaign-17 | 9 | 69 | 1.00 | 1.00 |
| campaign-18 | 9 | 84 | 1.00 | 1.00 |
| campaign-19 | 9 | 179 | 1.00 | 1.00 |

Примеры скелетов:

- `CNN.com Daily Top 10 >+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+= >THE DAILY TOP 10 >from CNN.com >Top videos and stories as of: Aug 1, 2008 3:58 PM EDT >+=+=+=+=+=+=+=+=+=+=+=+=+=+=+`
- `CNN.com Daily Top 10 >+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+= >THE DAILY TOP 10 >from CNN.com >Top videos and stories as of: Aug 1, 2008 3:58 PM EDT >+=+=+=+=+=+=+=+=+=+=+=+=+=+=+`
- `CNN.com Daily Top 10 >+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+= >THE DAILY TOP 10 >from CNN.com >Top videos and stories as of: Aug 1, 2008 3:58 PM EDT >+=+=+=+=+=+=+=+=+=+=+=+=+=+=+`
- `CNN Alerts: My Custom Alert CNN Alerts: My Custom Alert Alert Name: My Custom Alert {VARIABLE} Aug 2008 {VARIABLE} FULL STORY You have agreed to receive this email from CNN.com as a result of your CNN`
- `{VARIABLE} Email Special Offer unsubscribe me SEARCH Software TOP 10 NEW TITLES ON SALE NOW! 1 Office Pro 2003 2 Windows XP Pro 3 Adobe Creative Suite Premium 4 Norton Antivirus 2005 5 Flash MX 2004 6`

Оговорка: это автоматическая прокси-метрика точности скелета; читаемость и семантическая корректность требуют человеческой оценки.
