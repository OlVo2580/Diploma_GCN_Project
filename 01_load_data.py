import torch
from torch_geometric.datasets import EllipticBitcoinDataset
import pandas as pd

print("⏳ Завантажуємо датасет Elliptic Bitcoin (це займе хвилину при першому запуску)...")

# 1. Завантаження датасету
# Воно створить папку 'data' і скачає туди все саме
dataset = EllipticBitcoinDataset(root='data/Elliptic')

# 2. Отримання графа
data = dataset[0]  # У нас один великий граф

print("\n✅ ДАНІ ЗАВАНТАЖЕНО УСПІШНО!")
print("=" * 40)
print(f"Кількість вузлів (транзакцій): {data.num_nodes}")
print(f"Кількість ребер (зв'язків):    {data.num_edges}")
print(f"Кількість ознак (features):    {data.num_features}")
print("=" * 40)

# 3. Перевірка класів
# 0 = 'Licit' (легальні), 1 = 'Illicit' (шахрайські)
# В оригіналі є ще 'Unknown', вони маскуються як -1, але PyG це обробляє
labels = data.y
print(f"Розподіл класів:")
print(f"Кількість шахрайських (Illicit): {(labels == 1).sum().item()}")
print(f"Кількість легальних (Licit):     {(labels == 0).sum().item()}")
print(f"Невідомі (Unknown):              {(labels == -1).sum().item()}")

print("\nМожна приступати до навчання GCN!")