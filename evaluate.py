import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_model(model, data):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        out = model(data.x.to(device), data.edge_index.to(device))
        preds = out.argmax(dim=1).cpu()

    y_true = data.y[data.test_mask].cpu().numpy()
    y_pred = preds[data.test_mask.cpu()].numpy()

    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    print("=== Test Set Results (illicit = positive class) ===")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nFull classification report:")
    print(classification_report(y_true, y_pred, target_names=["licit", "illicit"]))

    _plot_confusion_matrix(cm)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
    }


def _plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["licit", "illicit"])
    ax.set_yticklabels(["licit", "illicit"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix GraphSAGE AML Detection")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print("Saved confusion_matrix.png")


def plot_training_curve(history):
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(history["train_loss"], label="Train Loss", color="tab:red")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="tab:red")

    ax2 = ax1.twinx()
    ax2.plot(history["train_f1"], label="Train F1", color="tab:blue")
    ax2.plot(history["test_f1"], label="Test F1", color="tab:green")
    ax2.set_ylabel("F1-score")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")

    plt.title("Training Curve GraphSAGE AML Detection")
    plt.tight_layout()
    plt.savefig("training_curve.png", dpi=150)
    plt.show()
    print("Saved training_curve.png")


if __name__ == "__main__":
    print(
        "Run train.py first to get a trained model, then call "
        "evaluate_model(model, data) from this module."
    )
