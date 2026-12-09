import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data


def load_elliptic_data(
    features_path="elliptic_txs_features.csv",
    classes_path="elliptic_txs_classes.csv",
    edgelist_path="elliptic_txs_edgelist.csv",
):
    features_df = pd.read_csv(features_path, header=None)
    n_feature_cols = features_df.shape[1] - 2
    feature_cols = ["txId", "time_step"] + [f"feat_{i}" for i in range(n_feature_cols)]
    features_df.columns = feature_cols

    classes_df = pd.read_csv(classes_path)
    classes_df.columns = ["txId", "class"]

    edges_df = pd.read_csv(edgelist_path)
    edges_df.columns = ["txId1", "txId2"]

    # Merge features with labels
    merged = features_df.merge(classes_df, on="txId", how="left")

    # Map txId -> contiguous node index (0..N-1)
    tx_id_to_idx = {tx_id: idx for idx, tx_id in enumerate(merged["txId"])}
    merged["node_idx"] = merged["txId"].map(tx_id_to_idx)

    # Remap labels: '1' (illicit) -> 1, '2' (licit) -> 0, 'unknown' -> -1
    label_map = {"1": 1, "2": 0, "unknown": -1}
    merged["label"] = merged["class"].astype(str).map(label_map).fillna(-1).astype(int)

    feature_columns = [c for c in merged.columns if c.startswith("feat_")]
    x = torch.tensor(merged[feature_columns].values, dtype=torch.float)
    y = torch.tensor(merged["label"].values, dtype=torch.long)
    time_steps = torch.tensor(merged["time_step"].values, dtype=torch.long)

    valid_src = edges_df["txId1"].map(tx_id_to_idx)
    valid_dst = edges_df["txId2"].map(tx_id_to_idx)
    valid_mask = valid_src.notna() & valid_dst.notna()

    edge_index = torch.tensor(
        np.array([valid_src[valid_mask].values, valid_dst[valid_mask].values]),
        dtype=torch.long,
    )

    # Make the graph undirected
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.time_step = time_steps

    labeled_mask = y != -1
    data.labeled_mask = labeled_mask

    print(
        f"Loaded graph: {data.num_nodes} nodes, {data.num_edges} edges, "
        f"{x.shape[1]} features/node"
    )
    print(
        f"Labeled nodes: {labeled_mask.sum().item()} "
        f"(illicit: {(y == 1).sum().item()}, licit: {(y == 0).sum().item()})"
    )
    return data


def make_train_test_split(data, train_time_cutoff=34):
    labeled = data.labeled_mask
    train_mask = labeled & (data.time_step <= train_time_cutoff)
    test_mask = labeled & (data.time_step > train_time_cutoff)

    data.train_mask = train_mask
    data.test_mask = test_mask

    print(
        f"Train nodes: {train_mask.sum().item()}, "
        f"Test nodes: {test_mask.sum().item()}"
    )
    return data


if __name__ == "__main__":
    data = load_elliptic_data()
    data = make_train_test_split(data)
