import torch
from torch_geometric.datasets import EllipticBitcoinDataset

# Load the dataset
print("Loading Elliptic Bitcoin Dataset...")
dataset = EllipticBitcoinDataset(root='data/Elliptic')
data = dataset[0]

# Calculate degrees for all nodes
degrees = data.edge_index[1].bincount(minlength=data.num_nodes)

# Get illicit nodes
illicit_mask = data.y == 1
illicit_indices = torch.where(illicit_mask)[0]
illicit_degrees = degrees[illicit_indices]

# Get top 20 by degree
top_degrees, top_indices = torch.topk(illicit_degrees, min(20, len(illicit_degrees)))

print("Top 20 illicit nodes by degree (most connections):")
print("Rank | Node ID | Degree")
print("-" * 25)
for rank, (idx_local, degree) in enumerate(zip(top_indices, top_degrees), 1):
    node_id = illicit_indices[idx_local].item()
    print(f"{rank:3d} | {node_id:6d} | {degree:3d}")

print(f"\nTotal illicit nodes: {len(illicit_indices)}")
print(f"Average degree of illicit nodes: {illicit_degrees.float().mean().item():.2f}")
print(f"Max degree among illicit nodes: {illicit_degrees.max().item()}")