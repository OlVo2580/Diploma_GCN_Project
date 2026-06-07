import torch
from torch_geometric.explain import Explainer, GNNExplainer

def explain_node(model, node_idx, x, edge_index):
    """
    Computes node explanation using GNNExplainer.
    Returns:
        edge_mask: Tensor of shape [E] with normalized edge importance values in [0, 1]
        feat_mask: Tensor of shape [F] with normalized feature importance values in [0, 1]
    """
    # Initialize the Explainer
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200),
        explanation_type='model',
        node_mask_type='attributes',
        edge_mask_type='object',
        model_config=dict(
            mode='multiclass_classification',
            task_level='node',
            return_type='raw'
        )
    )
    
    # Run the explanation
    explanation = explainer(x, edge_index, index=node_idx)
    
    # Extract edge mask
    edge_mask = explanation.edge_mask
    if edge_mask is not None:
        # If edge_mask is 2D or has an extra dimension, squeeze it
        if len(edge_mask.shape) > 1:
            edge_mask = edge_mask.squeeze()
        # Normalize
        if edge_mask.max() > 0:
            edge_mask = edge_mask / edge_mask.max()
    else:
        edge_mask = torch.zeros(edge_index.size(1))
        
    # Extract feature mask (node_mask) and compute node-level importance
    if hasattr(explanation, 'node_mask') and explanation.node_mask is not None:
        raw_node_mask = explanation.node_mask
        if len(raw_node_mask.shape) == 2:
            node_mask = raw_node_mask.abs().mean(dim=1)
            feat_mask = raw_node_mask.abs().mean(dim=0)
        else:
            node_mask = torch.ones(x.size(0))
            feat_mask = raw_node_mask.abs()
        
        # Normalize
        if node_mask.max() > 0:
            node_mask = node_mask / node_mask.max()
        if feat_mask.max() > 0:
            feat_mask = feat_mask / feat_mask.max()
    else:
        node_mask = torch.zeros(x.size(0))
        feat_mask = torch.zeros(x.size(1))
        
    return edge_mask, feat_mask, node_mask
