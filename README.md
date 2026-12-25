# Классификация интентов обращений в сфере ЖКХ

Учебно-практический проект по классификации текстовых обращений пользователей (ЖКХ) на 7 интентов с учётом сильного дисбаланса классов, маскировки персональных данных (PII) и анализа порогов уверенности.

---

## 1. Цель проекта

Построить и сравнить подходы к классификации интентов (Zero-Shot, классический ML-бейзлайн, дообученная трансформерная модель) на небольшом объёме доменных данных и определить стратегию маршрутизации неуверенных запросов оператору (abstention / ручная проверка).

---

## 2. Данные

Исходные файлы находятся в папке `data/`:

| Файл | Назначение | Размер |
|---|---|---:|
| `data/train.csv` | Исходная обучающая выборка (после фильтрации служебной строки) | 1162 строки |
| `data/test.csv` | Тестовая выборка | 294 строки |
| `data/train_split.csv` | Обучающая часть после стратифицированного сплита (85%) | 987 строк |
| `data/val_split.csv` | Валидационная часть (15%) | 175 строк |
| `data/all_zero_shot_predictions.csv` | Предсказания Zero-Shot бейзлайна из ноутбука 02 | 294 строки |

Колонки: `text` (текст обращения), `intent` (целевой класс).

### Целевые классы и дисбаланс

| Класс | Кол-во в train | Доля |
|---|---:|---:|
| `create_ticket` | 568 | ~48.9% |
| `check_ticket_status` | 204 | ~17.6% |
| `no_request_accidental_call` | 109 | ~9.4% |
| `request_operator` | 76 | ~6.5% |
| `billing_consultation` | 73 | ~6.3% |
| `submit_meter_readings` | 67 | ~5.8% |
| `company_basic_info` | 65 | ~5.6% |

Из-за дисбаланса основная метрика — **F1-Macro**, при обучении используются веса классов (`class_weight="balanced"` / `CrossEntropyLoss(weight=...)`).

### Персональные данные (PII)

- В исходных данных не обнаружено email-адресов и длинных последовательностей цифр (`@` — 0 совпадений, номера от 10 цифр — 0 совпадений).
- Для отчётов и предпросмотров применяется функция маскировки `mask_pii` и усечение текста (`safe_text`).
- Исходные тексты не изменяются перед обучением.

> Сырые данные в репозиторий не включены (скрыты через `.gitignore`). Перед запуском ноутбуков положите `train.csv` и `test.csv` в папку `data/`.

---

## 3. Структура проекта

```text
praktica/
├── data/                                 # исходные и подготовленные данные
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
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   ├── per_class_metrics.csv
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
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
```

Папка `data/` используется для чтения исходных данных, все новые метрики, графики, предсказания и веса сохраняются в `results/`.

---

## 4. Пайплайн и ноутбуки

### `01_eda_and_preprocessing.ipynb`
- Загрузка `train.csv` и `test.csv`, удаление служебной строки `intent == "intent"`.
- Анализ распределения классов и длины текстов.
- Проверка наличия PII и маскировка для просмотра.
- Стратифицированное разбиение train на `train_split` (987) и `val_split` (175), `random_state=42`.
- Сохранение `data/train_split.csv` и `data/val_split.csv`.

### `02_zero_shot_benchmarks.ipynb`
- Zero-Shot классификация через эмбеддинги `cointegrated/rubert-tiny2` и косинусное сходство с описаниями классов.
- Замер задержки инференса.
- Результаты на `test.csv`:
  - **Accuracy:** `0.1156`
  - **F1-Macro:** `0.1874`
  - **P95 latency:** `8.1 мс`
- Предсказания сохранены в `data/all_zero_shot_predictions.csv`.

### `03_finetuning_experiments.ipynb`
1. Копирует Zero-Shot предсказания в `results/zero_shot_predictions.csv`.
2. Обучает бейзлайн **TF-IDF + LinearSVC** с балансировкой классов и сохраняет:
   - `results/tfidf_predictions.csv`
   - `results/tfidf_metrics.json`
3. Дообучает **`cointegrated/rubert-tiny2`** (`AutoModelForSequenceClassification`):
   - веса классов через `compute_class_weight`;
   - выбор лучшей эпохи по `val_f1_macro`;
   - сохраняет предсказания, метрики и веса модели в `results/`.
4. Формирует сводку `results/nb03_conclusion.md`.

### `04_evaluation_and_thresholds.ipynb`
- Сводное сравнение моделей (`model_comparison.csv`, `model_comparison.png`).
- Метрики по классам (`per_class_metrics.csv`).
- Матрица ошибок (`confusion_matrix.csv`, `confusion_matrix.png`).
- Анализ порогов уверенности (`threshold_analysis.csv`, `threshold_curves.png`).
- Анализ ошибок (`misclassified_examples.csv`).
- Итоговый отчёт (`summary_report.md`).

---

## 5. Запуск

Ноутбуки запускаются строго по порядку:

1. `01_eda_and_preprocessing.ipynb` — EDA, маскировка PII, разбиение на train/val.
2. `02_zero_shot_benchmarks.ipynb` — Zero-Shot бейзлайн.
3. `03_finetuning_experiments.ipynb` — TF-IDF + LinearSVC и дообучение `rubert-tiny2`.
4. `04_evaluation_and_thresholds.ipynb` — сравнение моделей, матрица ошибок, пороги уверенности.

### Зависимости

```bash
pip install pandas numpy scikit-learn matplotlib torch transformers sentence-transformers
```

---

## 6. Результаты и выводы

Все метрики, предсказания и графики сохраняются в папке `results/`:

- `model_comparison.csv` / `.png` — сравнение моделей
- `per_class_metrics.csv` — метрики по классам
- `confusion_matrix.csv` / `.png` — матрица ошибок
- `threshold_analysis.csv`, `threshold_curves.png` — анализ порогов уверенности
- `misclassified_examples.csv` — примеры ошибок
- `summary_report.md` — итоговый отчёт

Основные выводы:
- Zero-Shot `rubert-tiny2` без дообучения плохо различает специфику домена ЖКХ (F1-Macro `0.1874`).
- Из-за сильного дисбаланса классов важна метрика F1-Macro и веса классов.
- Дообучение и классический бейзлайн сравниваются в ноутбуке 04; порог уверенности позволяет отправлять неуверенные запросы оператору, повышая точность автоматической обработки.