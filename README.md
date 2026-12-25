# Классификация интентов обращений в сфере ЖКХ

Учебно-практический проект по автоматической классификации текстовых обращений пользователей (ЖКХ) на 7 целевых интентов с учётом сильного дисбаланса классов, маскировки персональных данных и анализа порогов уверенности.

---

## 1. Цель проекта

Построить и сравнить несколько подходов к классификации интентов (Zero-Shot, классический ML-бейзлайн, дообученная трансформерная модель) на малом объёме доменных данных и определить стратегию маршрутизации неуверенных запросов (abstention / перевод на оператора).

## 2. Данные

Исходные файлы лежат в папке `data/`:

| Файл | Назначение | Размер |
|---|---|---|
| `data/train.csv` | Исходная обучающая выборка (после фильтрации служебной строки) | 1162 строки |
| `data/test.csv` | Тестовая выборка | 294 строки |
| `data/train_split.csv` | Обучающая часть после стратифицированного сплита (85%) | 987 строк |
| `data/val_split.csv` | Валидационная часть (15%) | 175 строк |
| `data/all_zero_shot_predictions.csv` | Предсказания Zero-Shot бейзлайна из ноутбука 02 | 294 строки |

Колонки: `text` (текст обращения), `intent` (целевой класс).

### Целевые классы (7 шт.) и дисбаланс

| Класс | Кол-во в train | Доля |
|---|---:|---:|
| `create_ticket` | 568 | ~48.9% |
| `check_ticket_status` | 204 | ~17.6% |
| `no_request_accidental_call` | 109 | ~9.4% |
| `request_operator` | 76 | ~6.5% |
| `billing_consultation` | 73 | ~6.3% |
| `submit_meter_readings` | 67 | ~5.8% |
| `company_basic_info` | 65 | ~5.6% |

Из-за выраженного дисбаланса основной метрикой выбрана **F1-Macro**, а при обучении используются веса классов (`class_weight="balanced"` / `CrossEntropyLoss(weight=...)`).

### Персональные данные (PII)

- В исходных данных не обнаружено email-адресов и длинных последовательностей цифр (`@` — 0 совпадений, номера от 10 цифр — 0 совпадений).
- Для отчётов и предпросмотров применяется функция маскировки `mask_pii` и усечение текста (`safe_text`). Исходные тексты не изменяются перед обучением.

---

## 3. Структура проекта

```text
praktica/
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── train_split.csv
│   ├── val_split.csv
│   └── all_zero_shot_predictions.csv
├── results/                              # все новые артефакты и отчёты
│   ├── zero_shot_predictions.csv
│   ├── tfidf_predictions.csv
│   ├── tfidf_metrics.json
│   ├── finetuned_predictions.csv
│   ├── finetuned_metrics.json
│   ├── finetuned_rubert_tiny2/           # веса и токенизатор
│   ├── model_comparison.csv / .png
│   ├── per_class_metrics.csv
│   ├── confusion_matrix.csv / .png
│   ├── threshold_analysis.csv
│   ├── threshold_curves.png
│   ├── misclassified_examples.csv
│   ├── nb03_conclusion.md
│   └── summary_report.md
├── 01_eda_and_preprocessing.ipynb
├── 02_zero_shot_benchmarks.ipynb
├── 03_finetuning_experiments.ipynb
├── 04_evaluation_and_thresholds.ipynb
└── README.md