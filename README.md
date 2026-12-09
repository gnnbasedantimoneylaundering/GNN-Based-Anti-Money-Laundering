# Graph Neural Network AML Detection

This project explores anti-money-laundering (AML) detection as a **node-classification task** on the Elliptic Bitcoin transaction graph. It uses a two-layer GraphSAGE model to classify labeled transactions as licit or illicit, with a chronological train/test split intended to evaluate performance on later time steps.

The repository also includes a Streamlit dashboard for inspecting transaction predictions, their connected graph neighbors, and test-set metrics.

> **Scope:** This README documents the files and behavior present in the project. It does not make claims about the model's suitability for real-world financial decisions. Treat predictions as experimental outputs that require independent validation.

## Contents

- [Project overview](#project-overview)
- [Repository layout](#repository-layout)
- [Data and preprocessing](#data-and-preprocessing)
- [Model and training](#model-and-training)
- [Evaluation](#evaluation)
- [Streamlit dashboard](#streamlit-dashboard)
- [Setup](#setup)
- [Usage](#usage)
- [Outputs and artifacts](#outputs-and-artifacts)
- [Current limitations and notes](#current-limitations-and-notes)

## Project overview

Each transaction is represented as a graph node. An edge connects two transactions when that relationship appears in the supplied edge list. Node features describe the transaction, while labels identify known licit and illicit examples; transactions with the `unknown` label are retained as unlabeled nodes in the graph.

The model learns from node features and graph neighborhoods. Its two GraphSAGE convolution layers allow information to be aggregated across up to two graph hops before a linear classifier produces two class scores:

| Class index | Meaning |
| --- | --- |
| `0` | Licit |
| `1` | Illicit |

The code treats illicit transactions as the positive class when reporting precision, recall, and F1.

## Repository layout

| File or directory | Purpose |
| --- | --- |
| `data_loader.py` | Loads the feature, class, and edge CSV files; builds a PyTorch Geometric graph and temporal masks. |
| `model.py` | Defines the two-layer GraphSAGE network and output classifier. |
| `train.py` | Computes class weights and trains the model; its script entry point saves `gnn_aml_model.pt`. |
| `evaluate.py` | Provides test-set metric reporting and plotting helpers. |
| `app.py` | Streamlit dashboard for transaction inspection and model metrics. |
| `requirements.txt` | Python package requirements. |
| `elliptic_txs_features.csv` | Transaction IDs, time steps, and node features. |
| `elliptic_txs_classes.csv` | Transaction class labels. |
| `elliptic_txs_edgelist.csv` | Transaction-to-transaction relationships. |
| `gnn_aml_model.pt` | A saved model state dictionary currently present in the project. |
| `confusion_matrix.png` | A confusion-matrix image currently present in the project. |
| `training_curve.png` | A training-curve image currently present in the project. |
| `drive-download-20261119T163344Z-1-001/` | A bundled download copy containing several duplicate project files and data/artifacts. The scripts use paths relative to the working directory, so run them from the project root with the root-level data files available. |

## Data and preprocessing

The loader expects these three CSV files in the current working directory:

1. `elliptic_txs_features.csv` — read without a header. The first column is treated as `txId`, the second as `time_step`, and the remaining columns as numeric features.
2. `elliptic_txs_classes.csv` — transaction ID and class. The loader renames the two columns to `txId` and `class`.
3. `elliptic_txs_edgelist.csv` — two transaction ID columns describing edges. The loader renames them to `txId1` and `txId2`.

Labels are mapped as follows:

| Input label | Internal label |
| --- | ---: |
| `1` | `1` (illicit) |
| `2` | `0` (licit) |
| `unknown` or an unrecognized/missing label | `-1` (unlabeled) |

Feature rows establish a contiguous node index for each transaction. Edges whose transaction IDs are absent from the feature table are dropped. Each remaining edge is mirrored, making the graph undirected in the constructed `edge_index`. The time-step column is stored separately from the feature tensor: the model receives only columns named `feat_*` as its node features.

`make_train_test_split()` uses a time-step cutoff of 34 by default:

- **Training mask:** labeled nodes with `time_step <= 34`
- **Test mask:** labeled nodes with `time_step > 34`
- **Unlabeled nodes:** retained in the graph but excluded from both masks and supervised loss/metrics

The split is based on labels and time step, while message passing uses the full graph's edge list. Consequently, the graph structure and node features from later time steps remain present during training-time forward passes. This is a transductive setup; the split does not isolate the future graph from the training computation.

## Model and training

`GraphSAGE` in `model.py` consists of:

1. A `SAGEConv` layer mapping the input features to 64 hidden channels by default.
2. ReLU activation and dropout (0.3 by default).
3. A second `SAGEConv` layer with 64 hidden channels, followed by ReLU and dropout.
4. A linear layer producing two class logits per node.

`run_training()` in `train.py` defaults to 100 epochs, hidden size 64, Adam learning rate `0.01`, and weight decay `5e-4`. It chooses CUDA when available, otherwise CPU, unless a device is supplied. The training loss is cross-entropy on training-mask nodes only. Class weights are calculated from the training labels to compensate for class imbalance. The script prints loss, training F1, and test F1 at epoch 1 and every 10 epochs.

The function returns `(model, data, history)`. The history contains per-epoch `train_loss`, `train_f1`, and `test_f1` lists. Running `train.py` directly trains with the defaults and saves only `model.state_dict()` to `gnn_aml_model.pt` in the current directory.

## Evaluation

`evaluate_model(model, data)` in `evaluate.py` scores nodes selected by `data.test_mask`, treating class 1 as positive. It reports precision, recall, F1, a confusion matrix, and a scikit-learn classification report. It also plots and saves `confusion_matrix.png` in the current directory, then calls `plt.show()`.

`plot_training_curve(history)` plots training loss and training/test F1 across epochs, saves `training_curve.png`, and calls `plt.show()`.

The module's direct script entry point only prints a reminder; it does not load a checkpoint or run evaluation by itself. To evaluate a model from Python, load the graph and split, instantiate the matching model, load the state dictionary, then call `evaluate_model`:

```python
import torch

from data_loader import load_elliptic_data, make_train_test_split
from evaluate import evaluate_model
from model import GraphSAGE

data = make_train_test_split(load_elliptic_data())
model = GraphSAGE(in_channels=data.x.shape[1], hidden_channels=64, out_channels=2)
model.load_state_dict(torch.load("gnn_aml_model.pt", map_location="cpu", weights_only=True))

metrics = evaluate_model(model, data)
print(metrics["f1"])
```

## Streamlit dashboard

`app.py` provides three tabs:

- **Live Transaction Auditor:** enter a transaction ID or load a random labeled test, labeled train, or unlabeled sample. The dashboard displays predicted class, class probabilities, time step, known label, and up to 15 directly connected neighbors.
- **Evaluation & Training Curves:** displays illicit-class precision, recall, and F1 computed on the test mask. It shows the existing confusion-matrix and training-curve images when those files are available.
- **Architecture & Viva Notes:** summarizes the GraphSAGE architecture, temporal split, and class-weighted loss rationale.

The app loads the complete graph and checkpoint on CPU and caches the result as a Streamlit resource. It expects the checkpoint and data CSVs at paths relative to the directory from which Streamlit is launched. It also expects a checkpoint compatible with the model definition in `model.py`.

## Setup

Use Python 3.10 or newer as a practical starting point for the listed package versions. Create and activate a virtual environment, then install the declared requirements:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements include PyTorch and PyTorch Geometric. PyTorch installation can depend on the operating system and whether CPU or CUDA is used; if the default package installation does not match your machine, install a compatible PyTorch build first using the official PyTorch instructions, then install the remaining requirements. The project does not pin package versions beyond the minimums in `requirements.txt`.

Confirm the three CSV files and (for dashboard use) `gnn_aml_model.pt` are in the project root before running commands. The CSV files in this repository are large, especially the features file.

## Usage

Run commands from the project root so the relative data and output paths resolve correctly.

### Train a model

```bash
python train.py
```

This runs the default 100-epoch training routine and writes `gnn_aml_model.pt`, replacing that filename if it already exists.

### Launch the dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. The dashboard requires the CSV data and compatible `gnn_aml_model.pt` checkpoint. It shows the supplied image artifacts if they are present.

### Load the data or use the evaluation helpers

The loader can be invoked directly to print graph counts and split sizes:

```bash
python data_loader.py
```

Evaluation helpers are intended to be imported and called from Python after loading the data and model. `python evaluate.py` alone does not perform evaluation.

## Outputs and artifacts

| Output | Created by | Description |
| --- | --- | --- |
| `gnn_aml_model.pt` | `python train.py` | PyTorch model state dictionary. |
| `confusion_matrix.png` | `evaluate_model()` | Test-set confusion matrix. |
| `training_curve.png` | `plot_training_curve(history)` | Loss and F1 history plot. |

The repository currently contains all three artifacts. They may reflect an earlier run; the README does not assert that they were generated from the current code or current data files.

## Current limitations and notes

- The dashboard and scripts use relative file paths, so the working directory matters.
- Training currently calculates test F1 every epoch and reports it during training. Use a separate validation set if model selection is required; the current code does not define one.
- Since graph message passing uses the full edge list for both masks, the chronological evaluation should be interpreted as transductive rather than a strict simulation in which future graph information is unavailable.
- The dashboard computes its own test metrics from the loaded checkpoint and data. The image files are displayed as existing artifacts and are not recomputed when the app starts.
- `app.py` labels the training and future windows in its interface and assumes an illicit test sample exists when it initializes the default selected transaction.
- The CSV schema, node ordering, and feature count used to train a checkpoint must match those used to load it. A mismatch can prevent loading or make predictions invalid.
- The project is an educational/research demonstration. It does not include production data validation, monitoring, decision thresholds, or an operational AML review workflow.
