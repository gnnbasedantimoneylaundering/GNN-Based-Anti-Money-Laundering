import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from data_loader import load_elliptic_data, make_train_test_split
from model import GraphSAGE


def compute_class_weights(y, mask):
    labels = y[mask]
    n_licit = (labels == 0).sum().item()
    n_illicit = (labels == 1).sum().item()
    total = n_licit + n_illicit

    weight_licit = total / (2.0 * n_licit)
    weight_illicit = total / (2.0 * n_illicit)
    return torch.tensor([weight_licit, weight_illicit], dtype=torch.float)


def _quick_f1(model, data, mask):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        preds = out.argmax(dim=1)
        y_true = data.y[mask].cpu().numpy()
        y_pred = preds[mask].cpu().numpy()
        return f1_score(y_true, y_pred, pos_label=1, zero_division=0)


def run_training(
    epochs=100, hidden_channels=64, lr=0.01, weight_decay=5e-4, device=None
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = load_elliptic_data()
    data = make_train_test_split(data)
    data = data.to(device)

    class_weights = compute_class_weights(data.y, data.train_mask).to(device)

    model = GraphSAGE(
        in_channels=data.x.shape[1],
        hidden_channels=hidden_channels,
        out_channels=2,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "train_f1": [], "test_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(
            out[data.train_mask], data.y[data.train_mask], weight=class_weights
        )
        loss.backward()
        optimizer.step()

        train_f1 = _quick_f1(model, data, data.train_mask)
        test_f1 = _quick_f1(model, data, data.test_mask)

        history["train_loss"].append(loss.item())
        history["train_f1"].append(train_f1)
        history["test_f1"].append(test_f1)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | "
                f"Train F1: {train_f1:.4f} | Test F1: {test_f1:.4f}"
            )

    return model, data, history


if __name__ == "__main__":
    model, data, history = run_training(epochs=100)
    torch.save(model.state_dict(), "gnn_aml_model.pt")
    print("Model saved to gnn_aml_model.pt")
