import os
import torch
import pandas as pd
import numpy as np
from torch_geometric.data import InMemoryDataset, Data
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class EllipticDataset(InMemoryDataset):
    def __init__(self, root='data/Elliptic', transform=None, pre_transform=None, pre_filter=None):
        super(EllipticDataset, self).__init__(root, transform, pre_transform, pre_filter)
        
        # We check if cache directory exists, and if the processed data file exists
        self.cache_dir = 'cache'
        self.cache_path = os.path.join(self.cache_dir, 'graph_data.pt')
        
        if os.path.exists(self.cache_path):
            print(f"Loading data from cache: {self.cache_path}")
            self.data, self.slices = torch.load(self.cache_path, weights_only=False)
        else:
            print("Cache not found. Processing dataset...")
            os.makedirs(self.cache_dir, exist_ok=True)
            self.process_custom()
            
    @property
    def raw_file_names(self):
        return ['elliptic_txs_features.csv', 'elliptic_txs_classes.csv', 'elliptic_txs_edgelist.csv']

    @property
    def processed_file_names(self):
        return ['data.pt']

    def download(self):
        # Data is already downloaded in data/Elliptic/raw/
        pass

    def process_custom(self):
        # 1. Read files
        raw_dir = os.path.join(self.root, 'raw')
        features_df = pd.read_csv(os.path.join(raw_dir, 'elliptic_txs_features.csv'), header=None)
        classes_df = pd.read_csv(os.path.join(raw_dir, 'elliptic_txs_classes.csv'))
        edges_df = pd.read_csv(os.path.join(raw_dir, 'elliptic_txs_edgelist.csv'))

        # Map classes: "1" -> 1 (illicit), "2" -> 0 (licit), "unknown" -> -1
        class_map = {'1': 1, '2': 0, 'unknown': -1}
        classes_df['class_int'] = classes_df['class'].map(class_map)

        # Merge classes and features by txId
        # First column of features_df is txId, second is timestep, rest 165 features
        features_df.columns = ['txId', 'timestep'] + [f'feat_{i}' for i in range(165)]
        
        df = pd.merge(features_df, classes_df, on='txId', how='left')
        df = df.sort_values('txId').reset_index(drop=True)

        # Create mapping from txId to node index
        tx_id_to_idx = {tx_id: idx for idx, tx_id in enumerate(df['txId'])}
        
        # Build features x
        # Features x should have shape N x 166.
        # Column 0: timestep, Columns 1..165: features
        x_np = df[['timestep'] + [f'feat_{i}' for i in range(165)]].values.astype(np.float32)
        
        # Labels y (0 = licit, 1 = illicit, -1 = unknown)
        y_np = df['class_int'].values.astype(np.int64)

        # Build edge_index
        # Map edge txIds to node indices
        edges_mapped = []
        for _, row in edges_df.iterrows():
            u = row['txId1']
            v = row['txId2']
            if u in tx_id_to_idx and v in tx_id_to_idx:
                edges_mapped.append([tx_id_to_idx[u], tx_id_to_idx[v]])
        
        edge_index = torch.tensor(edges_mapped, dtype=torch.long).t().contiguous()

        # Create train and test masks
        # Valid nodes are those with y != -1
        valid_indices = np.where(y_np != -1)[0]
        train_indices, test_indices = train_test_split(valid_indices, test_size=0.2, random_state=42)

        train_mask = torch.zeros(len(y_np), dtype=torch.bool)
        test_mask = torch.zeros(len(y_np), dtype=torch.bool)
        train_mask[train_indices] = True
        test_mask[test_indices] = True

        # Normalize features using StandardScaler
        # StandardScaler is fit on train nodes features (excluding timestep or including it? Let's fit on features 1..165)
        scaler = StandardScaler()
        # Scale columns 1..165 (indices 1 to 166)
        scaler.fit(x_np[train_indices, 1:])
        x_np[:, 1:] = scaler.transform(x_np[:, 1:])

        # Convert to tensors
        x = torch.tensor(x_np, dtype=torch.float)
        y = torch.tensor(y_np, dtype=torch.long)

        # Store txId for mapping
        tx_ids = torch.tensor(df['txId'].values, dtype=torch.long)

        # Create Data object
        data = Data(x=x, edge_index=edge_index, y=y)
        data.train_mask = train_mask
        data.test_mask = test_mask
        data.tx_ids = tx_ids

        # Collate
        self.data, self.slices = self.collate([data])
        
        # Save to cache
        torch.save((self.data, self.slices), self.cache_path)
        print(f"Data processed and saved to cache at {self.cache_path}")

    def process(self):
        # Required by InMemoryDataset base class but handled in __init__ / process_custom
        pass
