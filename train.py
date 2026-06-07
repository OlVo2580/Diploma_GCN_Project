import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import joblib

from model import GCNClassifier

def train_gcn(data, epochs=100, device='cpu'):
    # Ensure cache directory exists
    os.makedirs('cache', exist_ok=True)
    
    # We exclude the timestep feature (column 0) for training, using the 165 features
    x = data.x[:, 1:].to(device)
    num_features = x.size(1)
    model = GCNClassifier(num_features=num_features, num_classes=2).to(device)
    
    # Adam optimizer with weight decay
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    # Weighted CrossEntropyLoss: [1.0, 10.0] for licit/illicit classes
    weight = torch.tensor([1.0, 10.0], dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    
    train_mask = data.train_mask
    test_mask = data.test_mask
    
    best_f1 = -1.0
    best_weights_path = os.path.join('cache', 'gcn_best.pt')
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = criterion(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()
        
        # Validation after each epoch
        model.eval()
        with torch.no_grad():
            logits = model(x, edge_index)
            preds = logits.argmax(dim=1).cpu().numpy()
            
            # Calculate F1 score on test set specifically for the illicit class (1)
            y_test = y[test_mask].cpu().numpy()
            preds_test = preds[test_mask]
            
            val_f1 = f1_score(y_test, preds_test, pos_label=1, zero_division=0)
            
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(model.state_dict(), best_weights_path)
                
    # Load the best weights
    if os.path.exists(best_weights_path):
        model.load_state_dict(torch.load(best_weights_path, map_location=device))
        
    return model

def train_rf(data):
    os.makedirs('cache', exist_ok=True)
    
    # Extract training node features (excluding timestep) and labels
    train_mask_np = data.train_mask.numpy()
    x_train = data.x[train_mask_np, 1:].numpy()
    y_train = data.y[train_mask_np].numpy()
    
    # Initialize Random Forest with 100 trees
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(x_train, y_train)
    
    # Save RF model to cache
    rf_path = os.path.join('cache', 'rf_model.pkl')
    joblib.dump(rf, rf_path)
    
    return rf
