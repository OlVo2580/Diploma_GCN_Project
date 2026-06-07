import torch
from torch_geometric.datasets import EllipticBitcoinDataset
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load the dataset
print("Loading Elliptic Bitcoin Dataset...")
dataset = EllipticBitcoinDataset(root='data/Elliptic')
data = dataset[0]

# Filter out nodes with class 2 (Unknown) - note: dataset uses 2 for unknown, not -1
valid_mask = data.y != 2
x_np = data.x[valid_mask].numpy()
y_np = data.y[valid_mask].numpy()

print(f"Dataset size after filtering: {x_np.shape[0]} samples, {x_np.shape[1]} features")

# Split into train/test (80/20) with random_state=42
X_train, X_test, y_train, y_test = train_test_split(
    x_np, y_np, test_size=0.2, random_state=42
)

print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# Train Random Forest
print("Training Random Forest Classifier...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Evaluate
print("Evaluating...")
pred = rf.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Accuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, pred))

# Save model
os.makedirs('models', exist_ok=True)
joblib.dump(rf, 'models/rf_model.pkl')
print("Model saved to 'models/rf_model.pkl'")
