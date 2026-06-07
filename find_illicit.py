import torch
from torch_geometric.datasets import EllipticBitcoinDataset

# Load the dataset
print("Loading Elliptic Bitcoin Dataset...")
dataset = EllipticBitcoinDataset(root='data/Elliptic')
data = dataset[0]

# Find indices where y == 1 (Illicit)
illicit_indices = torch.where(data.y == 1)[0]

# Print the first 20
print("First 20 node indices with Illicit label (y=1):")
for i, idx in enumerate(illicit_indices[:20]):
    print(f"{i+1:2d}. Node index: {idx.item()}")

print(f"\nTotal illicit nodes: {len(illicit_indices)}")
