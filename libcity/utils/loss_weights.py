import os
import pandas as pd
import numpy as np
import torch

def compute_topo_weights(dataset_dir, rho=0.2):
    dataset_name = os.path.basename(dataset_dir.rstrip('/'))
    rel_path = os.path.join(dataset_dir, f"{dataset_name}.rel")
    geo_path = os.path.join(dataset_dir, f"{dataset_name}.geo")
    
    if not os.path.exists(rel_path) or not os.path.exists(geo_path):
        # Fallback if files don't exist, return uniform weights
        print(f"Warning: Missing graph files in {dataset_dir}, using uniform topo weights.")
        return None
        
    geo = pd.read_csv(geo_path)
    node_ids = geo['geo_id'].values
    
    rel = pd.read_csv(rel_path)
    degree_counts = rel.groupby('origin_id').size().to_dict()
    degrees = np.array([degree_counts.get(nid, 0) for nid in node_ids], dtype=np.float32)
    
    
    if degrees.max() > degrees.min():
        normalized_degree = (degrees - degrees.min()) / (degrees.max() - degrees.min())
    else:
        normalized_degree = np.zeros_like(degrees)
        
    edge_score = 1.0 - normalized_degree
    edge_score = edge_score - np.mean(edge_score)
    
    w_t = 1.0 + rho * edge_score
    w_t = np.clip(w_t, 0.8, 1.2)
    w_t = w_t / np.mean(w_t) 
    
    return torch.tensor(w_t, dtype=torch.float32)

class RunningMAEManager:
    def __init__(self, momentum=0.9):
        self.running_mae = None
        self.momentum = momentum
        
    def update(self, current_mae):
        if self.running_mae is None:
            self.running_mae = current_mae
        else:
            self.running_mae = self.momentum * self.running_mae + (1 - self.momentum) * current_mae
        return self.running_mae
