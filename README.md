# 🔍 Bitcoin AML Detector — Дипломний проект

Система виявлення шахрайських Bitcoin-транзакцій на основі **графових нейронних мереж (GCN)** та **класичного машинного навчання (Random Forest)**. Побудована на датасеті [Elliptic Bitcoin Dataset](https://www.kaggle.com/ellipticco/elliptic-data-set).

---

## 🎯 Мета

Порівняти здатність **Graph Convolutional Network (GCN)** та **Random Forest** виявляти транзакції, пов'язані з відмиванням грошей (AML — Anti-Money Laundering). Ключова гіпотеза: GCN ефективніша, оскільки враховує **структуру мережі** транзакцій, а не лише числові ознаки.

---

## 📊 Датасет — Elliptic Bitcoin Dataset

| Параметр | Значення |
|---|---|
| Вузли | ~203 000 транзакцій Bitcoin |
| Ребра | ~234 000 зв'язків між транзакціями |
| Ознаки | 165 (фінансові характеристики) |
| Мітки | `0` = Licit, `1` = Illicit, `2` = Unknown |
| Часові кроки | 49 (≈ 2-тижневі інтервали, 2013–2017) |

Джерело: [Elliptic](https://www.elliptic.co/) + [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)

---

## 🏗️ Структура проекту

```
Diploma/
├── 01_load_data.py        # Завантаження та перевірка датасету
├── 02_train_gcn.py        # Навчання Graph Convolutional Network
├── 03_train_classic.py    # Навчання Random Forest (baseline)
├── app.py                 # Streamlit веб-дашборд (головний застосунок)
├── find_hubs.py           # Аналіз мережевих хабів (вузлів-концентраторів)
├── find_illicit.py        # Утиліта: перелік шахрайських вузлів
├── top_illicit_degrees.py # Утиліта: топ illicit-вузлів за ступенем зв'язності
├── models/
│   ├── gcn_model.pth      # Збережена GCN-модель (PyTorch)
│   └── rf_model.pkl       # Збережена RF-модель (scikit-learn)
└── data/Elliptic/         # Датасет (завантажується автоматично)
    ├── raw/
    └── processed/
```

---

## ⚙️ Встановлення

### 1. Клонування репозиторію

```bash
git clone <your-repo-url>
cd Diploma
```

### 2. Створення та активація virtualenv

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 3. Встановлення залежностей

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install torch_geometric
pip install streamlit scikit-learn joblib networkx plotly pandas numpy
```

> **Примітка:** Для GPU-версії PyTorch та PyG замініть `cpu` на відповідний CUDA-рядок.

---

## 🚀 Запуск

### Крок 1 — Завантажити дані (один раз)

```bash
python 01_load_data.py
```

### Крок 2 — Навчити моделі (один раз)

```bash
python 02_train_gcn.py       # ~2-5 хв на CPU
python 03_train_classic.py   # ~1-3 хв на CPU
```

> Після цього з'являться файли `models/gcn_model.pth` і `models/rf_model.pkl`.

### Крок 3 — Запустити дашборд

```bash
streamlit run app.py
```

Відкрийте браузер за адресою [http://localhost:8501](http://localhost:8501).

---

## 🖥️ Опис дашборду

### Вкладка 1 — 🔍 Transaction Analysis

- Вибір транзакції вручну або зі списку підозрілих
- **Граф-візуалізація** k-hop сусідства (1 або 2 хопи)
  - 🔵 Синій — вибраний вузол
  - 🟢 Зелений — Licit
  - 🔴 Червоний — Illicit
  - ⚫ Сірий — Unknown
- Прогнози GCN та RF з ймовірностями (illicit score)
- Кнопка **"Explain Prediction"** — запускає GNNExplainer, підсвічує важливі ребра
- Топ-10 важливих ознак (Random Forest feature importance)
- Порівняння значень вузла із середніми по класах

### Вкладка 2 — 📊 Model Comparison

- ROC-криві з AUC для GCN та Random Forest
- **Таблиця метрик**: Precision, Recall, F1-Score, Support (по класах та в середньому)
- Матриці плутанини (Confusion Matrices) для обох моделей

### Вкладка 3 — ⏱️ Time Analysis

- Стекований бар-чарт: обсяг транзакцій (Licit / Illicit / Unknown) по 49 часових кроках
- Графік динаміки **частки шахрайських транзакцій** у часі
- Порівняння кількості виявлених illicit-транзакцій GCN vs RF vs фактичних по кожному часовому кроку
- Таблиця з детальною статистикою по кожному часовому кроку

---

## 🧮 Моделі

### Graph Convolutional Network (GCN)

```
Input (165) → GCNConv(16) → ReLU → GCNConv(2) → Softmax
```

- Враховує граф-структуру транзакцій: кожен вузол агрегує інформацію від своїх сусідів
- Оптимізатор: Adam (lr=0.01)
- Функція втрат: CrossEntropyLoss
- 100 епох навчання, 80/20 train/test split

### Random Forest (Baseline)

- 100 дерев рішень, `random_state=42`
- Використовує **лише ознаки вузла**, без граф-структури
- Служить базовою лінією для порівняння з GCN

---

## 📈 Аналіз хабів

Запуск `find_hubs.py` виводить:
- Статистику ступенів вузлів (mean, std, max)
- Розподіл класів серед хабів (mean + 2σ поріг)
- Топ-20 хабів за кількістю зв'язків
- Найнебезпечніший Illicit-хаб

```bash
python find_hubs.py
```

---

## 📦 Залежності

| Бібліотека | Призначення |
|---|---|
| `torch` | Глибоке навчання |
| `torch_geometric` | Граф нейронні мережі |
| `scikit-learn` | Random Forest, метрики |
| `streamlit` | Веб-дашборд |
| `plotly` | Інтерактивні графіки |
| `networkx` | Маніпуляції з графами |
| `pandas`, `numpy` | Обробка даних |
| `joblib` | Збереження моделей |

---

## 📄 Ліцензія

MIT License. Датасет Elliptic — [умови використання Elliptic](https://www.elliptic.co/).

---

*Дипломна робота. 2025–2026.*
