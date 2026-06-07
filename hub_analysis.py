import networkx as nx
import pandas as pd
import numpy as np

def detect_hubs(G, k):
    """
    Identifies hubs in NetworkX graph G where degree > mean_degree + k * std_degree.
    Calculates betweenness centrality, PageRank, and clustering coefficient for hubs.
    Returns a pandas DataFrame.
    """
    if len(G) == 0:
        return pd.DataFrame()
        
    # 1. Compute degrees
    degrees = dict(G.degree())
    deg_values = list(degrees.values())
    
    mean_deg = np.mean(deg_values)
    std_deg = np.std(deg_values)
    threshold = mean_deg + k * std_deg
    
    # Identify hubs
    hub_nodes = [node for node, deg in degrees.items() if deg > threshold]
    
    if len(hub_nodes) == 0:
        return pd.DataFrame(columns=['node_id', 'degree', 'betweenness', 'pagerank', 'clustering', 'class'])
        
    # 2. Compute clustering coefficient for hubs (fast because we restrict to hub_nodes)
    clustering = nx.clustering(G, nodes=hub_nodes)
    
    # 3. Compute PageRank for the entire graph (very fast, usually 1-2 seconds even for 200k nodes)
    try:
        pagerank_all = nx.pagerank(G, max_iter=100)
    except Exception:
        # Fallback if PageRank fails to converge
        pagerank_all = {node: 1.0 / len(G) for node in G.nodes()}
    pagerank = {node: pagerank_all[node] for node in hub_nodes}
    
    # 4. Compute betweenness centrality
    # For large graphs, exact betweenness is extremely slow. We use sampling (k parameter).
    if len(G) > 1000:
        betweenness_all = nx.betweenness_centrality(G, k=min(50, len(G)), normalized=True)
    else:
        betweenness_all = nx.betweenness_centrality(G, normalized=True)
    betweenness = {node: betweenness_all.get(node, 0.0) for node in hub_nodes}
    
    # 5. Build DataFrame
    rows = []
    for node in hub_nodes:
        # Extract class label 'y' from node attributes if it exists
        y_label = G.nodes[node].get('y', -1)
        # Handle PyG mapping: class 2 is unknown in PyG but in our data.py we mapped it to -1
        # Let's keep it general
        rows.append({
            'node_id': node,
            'degree': degrees[node],
            'betweenness': betweenness[node],
            'pagerank': pagerank[node],
            'clustering': clustering[node],
            'class': y_label
        })
        
    df = pd.DataFrame(rows)
    return df
