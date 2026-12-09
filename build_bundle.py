import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data_loader import load_elliptic_data, make_train_test_split
from model import GraphSAGE


def build_compact_bundle():
    print("1/3 Loading Elliptic graph and trained GraphSAGE weights...")
    device = torch.device("cpu")
    data = load_elliptic_data()
    data = make_train_test_split(data, train_time_cutoff=34)

    tx_ids = pd.read_csv("elliptic_txs_features.csv", header=None, usecols=[0])[0].to_numpy(dtype=np.int64)

    model = GraphSAGE(
        in_channels=data.x.shape[1],
        hidden_channels=64,
        out_channels=2,
        dropout=0.3,
    ).to(device)

    state_dict = torch.load("gnn_aml_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    print("2/3 Computing GraphSAGE risk scores for all 203,769 transactions...")
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = F.softmax(logits, dim=1).cpu().numpy().astype(np.float32)
        preds = logits.argmax(dim=1).cpu().numpy().astype(np.int8)

    print("3/3 Saving compressed bundle to aml_bundle.npz...")
    np.savez_compressed(
        "aml_bundle.npz",
        tx_ids=tx_ids,
        time_step=data.time_step.cpu().numpy().astype(np.int16),
        y=data.y.cpu().numpy().astype(np.int8),
        train_mask=data.train_mask.cpu().numpy(),
        test_mask=data.test_mask.cpu().numpy(),
        probs=probs,
        preds=preds,
        edge_src=data.edge_index[0].cpu().numpy().astype(np.int32),
        edge_dst=data.edge_index[1].cpu().numpy().astype(np.int32),
    )

    size_mb = os.path.getsize("aml_bundle.npz") / (1024 * 1024)
    print(f"Done! Created aml_bundle.npz ({size_mb:.2f} MB).")


if __name__ == "__main__":
    build_compact_bundle()