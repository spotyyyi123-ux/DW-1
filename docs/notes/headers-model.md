# Модель на признаках заголовков (SPEC W3)

HistGB на 16 признаках заголовков; train 479, test 58.

- ROC-AUC: **0.5233**
- F1 (malicious): **0.8515**
- Accuracy: **0.7414**

Признаки: spf/dkim/dmarc, reply_to, return_path, list_unsubscribe, precedence, in_reply_to, references, x_mailer, число Received, несовпадения доменов from↔return_path/reply_to, message_id_domain, date_tz.

Оговорки: сплит по хэшу файла (не по кампаниям); признаки только заголовков, без текста; перенос на другую почту не проверен.
