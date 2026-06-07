"""
find_hubs.py — Аналіз мережевих хабів у графі Bitcoin-транзакцій.

Хаби — це вузли з аномально великою кількістю зв'язків (ступінь вузла >> середнє).
У контексті AML такі вузли можуть бути:
  - Міксерами (Bitcoin mixers / tumblers)
  - Біржами або пулами
  - Вузлами-агрегаторами шахрайських мереж
"""

import torch
from torch_geometric.datasets import EllipticBitcoinDataset
import numpy as np

# ── 1. Завантаження датасету ──────────────────────────────────────────────────
print("⏳ Завантажуємо Elliptic Bitcoin Dataset...")
dataset = EllipticBitcoinDataset(root='data/Elliptic')
data = dataset[0]
print(f"✅ Завантажено: {data.num_nodes:,} вузлів, {data.num_edges:,} ребер\n")

# ── 2. Розрахунок ступенів (in-degree + out-degree → total degree) ────────────
# edge_index[0] — джерело, edge_index[1] — призначення
out_degree = data.edge_index[0].bincount(minlength=data.num_nodes)
in_degree  = data.edge_index[1].bincount(minlength=data.num_nodes)
total_degree = out_degree + in_degree

# ── 3. Статистика ступенів ────────────────────────────────────────────────────
deg_np = total_degree.numpy()
mean_deg = deg_np.mean()
std_deg  = deg_np.std()
threshold_2std = mean_deg + 2 * std_deg   # правило двох сигм
threshold_3std = mean_deg + 3 * std_deg   # правило трьох сигм

print("=" * 55)
print("  ЗАГАЛЬНА СТАТИСТИКА СТУПЕНІВ ВУЗЛІВ")
print("=" * 55)
print(f"  Середній ступінь    : {mean_deg:.2f}")
print(f"  Стд. відхилення     : {std_deg:.2f}")
print(f"  Максимальний ступінь: {deg_np.max()}")
print(f"  Мінімальний ступінь : {deg_np.min()}")
print(f"  Поріг (mean+2σ)     : {threshold_2std:.1f}")
print(f"  Поріг (mean+3σ)     : {threshold_3std:.1f}")
print("=" * 55)

# ── 4. Визначення хабів ───────────────────────────────────────────────────────
hub_mask = total_degree > threshold_2std
hub_indices = torch.where(hub_mask)[0]
print(f"\n🔵 Хабів (ступінь > mean+2σ): {len(hub_indices):,}")

# ── 5. Розбивка хабів по класах ───────────────────────────────────────────────
y = data.y  # 0=Licit, 1=Illicit, 2=Unknown

hub_licit   = ((y[hub_indices] == 0)).sum().item()
hub_illicit = ((y[hub_indices] == 1)).sum().item()
hub_unknown = ((y[hub_indices] == 2)).sum().item()

total_hubs = len(hub_indices)
print("\n📊 РОЗПОДІЛ КЛАСІВ СЕРЕД ХАБІВ:")
print(f"  Легальні  (Licit)  : {hub_licit:5d}  ({100*hub_licit/total_hubs:.1f}%)")
print(f"  Шахрайські(Illicit): {hub_illicit:5d}  ({100*hub_illicit/total_hubs:.1f}%)")
print(f"  Невідомі  (Unknown): {hub_unknown:5d}  ({100*hub_unknown/total_hubs:.1f}%)")

# Для порівняння — розподіл в усьому графі
known_mask = y != 2
total_known = known_mask.sum().item()
global_illicit_rate = (y[known_mask] == 1).sum().item() / total_known * 100

hub_known = hub_licit + hub_illicit
hub_illicit_rate = hub_illicit / hub_known * 100 if hub_known > 0 else 0

print(f"\n  Частка illicit серед хабів (known): {hub_illicit_rate:.1f}%")
print(f"  Частка illicit у всьому графі      : {global_illicit_rate:.1f}%")

rel = hub_illicit_rate / global_illicit_rate if global_illicit_rate > 0 else 0
print(f"  → Хаби мають у {rel:.1f}x {'БІЛЬШЕ' if rel >= 1 else 'МЕНШЕ'} шахрайства відносно середнього")

# ── 6. Топ-20 хабів ───────────────────────────────────────────────────────────
top_k = 20
top_deg_vals, top_idx_local = torch.topk(total_degree[hub_indices], min(top_k, len(hub_indices)))
top_node_ids = hub_indices[top_idx_local]

label_map = {0: "Licit  ", 1: "ILLICIT", 2: "Unknown"}

print(f"\n{'='*60}")
print(f"  ТОП-{top_k} ХАБІВ ЗА КІЛЬКІСТЮ ЗВ'ЯЗКІВ")
print(f"{'='*60}")
print(f"  {'Rank':>4} | {'Node ID':>8} | {'Degree':>6} | {'In':>5} | {'Out':>5} | {'Label'}")
print(f"  {'-'*4}-+-{'-'*8}-+-{'-'*6}-+-{'-'*5}-+-{'-'*5}-+-{'-'*7}")
for rank, (node_id, deg) in enumerate(zip(top_node_ids, top_deg_vals), 1):
    nid = node_id.item()
    ind = in_degree[nid].item()
    outd = out_degree[nid].item()
    lbl = label_map.get(y[nid].item(), "?")
    print(f"  {rank:>4} | {nid:>8} | {deg.item():>6} | {ind:>5} | {outd:>5} | {lbl}")

# ── 7. Аналіз підозрілих хабів (Illicit) ─────────────────────────────────────
illicit_hubs = hub_indices[y[hub_indices] == 1]
if len(illicit_hubs) > 0:
    illicit_hub_degs = total_degree[illicit_hubs]
    max_deg_idx = illicit_hub_degs.argmax()
    max_node = illicit_hubs[max_deg_idx].item()

    print(f"\n🔴 НАЙНЕБЕЗПЕЧНІШИЙ ХАБ (Illicit з макс. step'єм):")
    print(f"   Node ID  : {max_node}")
    print(f"   Degree   : {total_degree[max_node].item()} (in={in_degree[max_node].item()}, out={out_degree[max_node].item()})")
    print(f"   Features : min={data.x[max_node].min().item():.4f}, max={data.x[max_node].max().item():.4f}, mean={data.x[max_node].mean().item():.4f}")
else:
    print("\n✅ Серед хабів немає позначених як Illicit.")

print(f"\n✅ Аналіз завершено.")
