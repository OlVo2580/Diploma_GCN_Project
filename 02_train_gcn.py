import torch
import torch.nn.functional as F
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.nn import GCNConv
import torch.optim as optim

# Load the dataset
print("Loading Elliptic Bitcoin Dataset...")
dataset = EllipticBitcoinDataset(root='data/Elliptic')
data = dataset[0]

# Filter out nodes with class 2 (Unknown)
valid_mask = data.y != 2
valid_indices = torch.where(valid_mask)[0]

# Split into train (80%) and test (20%)
num_valid = valid_indices.size(0)
train_size = int(0.8 * num_valid)
test_size = num_valid - train_size

# Shuffle the valid indices
perm = torch.randperm(num_valid)
train_indices = valid_indices[perm[:train_size]]
test_indices = valid_indices[perm[train_size:]]

# Create masks
train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
train_mask[train_indices] = True
test_mask[test_indices] = True

# Define GCN model
class GCN(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_features, 16)
        self.conv2 = GCNConv(16, num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x

# Initialize model, optimizer, and loss
model = GCN(data.num_features, 2)  # 2 classes: 0 and 1
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

# Training loop
model.train()
for epoch in range(1, 101):
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = criterion(out[train_mask], data.y[train_mask])
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        # Evaluate accuracy on test set
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            pred = out.argmax(dim=1)
            correct = (pred[test_mask] == data.y[test_mask]).sum()
            acc = int(correct) / int(test_mask.sum())
        model.train()
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Accuracy: {acc:.4f}')

print("Training completed!")

# Save the model
import os
os.makedirs('models', exist_ok=True)
torch.save(model.state_dict(), 'models/gcn_model.pth')
print("GCN model saved to 'models/gcn_model.pth'")
