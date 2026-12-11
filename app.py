import os
import socket
import datetime
import numpy as np
import pandas as pd
import requests
import streamlit as st
import urllib3.util.connection as urllib3_cn
from sklearn.metrics import precision_score, recall_score, f1_score

# Force IPv4 on cloud containers (prevents [Errno 101] Network is unreachable on Render)
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

st.set_page_config(
    page_title="GNN-Based Anti-Money Laundering System",
    page_icon="🛡️",
    layout="wide",
)

HEADERS = {"User-Agent": "MCA-GNN-AML-Project/1.0"}


@st.cache_resource
def load_elliptic_bundle():
    bundle = np.load("aml_bundle.npz")
    tx_ids = bundle["tx_ids"]
    tx_id_to_idx = {int(tx): idx for idx, tx in enumerate(tx_ids)}
    return {
        "tx_ids": tx_ids,
        "tx_id_to_idx": tx_id_to_idx,
        "time_step": bundle["time_step"],
        "y": bundle["y"],
        "train_mask": bundle["train_mask"],
        "test_mask": bundle["test_mask"],
        "probs": bundle["probs"],
        "preds": bundle["preds"],
        "edge_src": bundle["edge_src"],
        "edge_dst": bundle["edge_dst"],
    }


def fetch_recent_mempool_txs():
    # Primary: Blockchain.info (fastest & reliable on Render)
    try:
        resp = requests.get(
            "https://blockchain.info/unconfirmed-transactions?format=json",
            headers=HEADERS,
            timeout=6,
        )
        if resp.status_code == 200:
            raw_txs = resp.json().get("txs", [])[:10]
            normalized = []
            for tx in raw_txs:
                total_out = sum(o.get("value", 0) for o in tx.get("out", []))
                normalized.append(
                    {
                        "txid": tx.get("hash", ""),
                        "fee": tx.get("fee", 0),
                        "vsize": max(tx.get("size", 200), 1),
                        "value": total_out,
                    }
                )
            if normalized:
                return normalized
    except Exception:
        pass

    # Fallback: Mempool.space / Blockstream.info
    for url in [
        "https://mempool.space/api/mempool/recent",
        "https://blockstream.info/api/mempool/recent",
    ]:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=4)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and len(data) > 0:
                    return data
        except Exception:
            continue

    raise RuntimeError("Could not fetch live transactions from Bitcoin APIs.")


@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_tx_details(txid: str):
    txid = txid.strip()
    last_err = None

    # Primary: Blockchain.info (responds in <1s on Render)
    try:
        resp = requests.get(
            f"https://blockchain.info/rawtx/{txid}?format=json",
            headers=HEADERS,
            timeout=6,
        )
        if resp.status_code == 200:
            raw = resp.json()
            vin = []
            for inp in raw.get("inputs", []):
                prev = inp.get("prev_out") or {}
                tx_idx = prev.get("tx_index")
                vin.append(
                    {
                        "txid": f"TxIndex-{tx_idx}" if tx_idx is not None else "Coinbase",
                        "prevout": {
                            "scriptpubkey_address": prev.get("addr") or "SegWit / Script Wallet",
                            "value": prev.get("value", 0),
                        },
                    }
                )
            vout = [{"value": o.get("value", 0)} for o in raw.get("out", [])]
            block_height = raw.get("block_height")
            return {
                "vin": vin,
                "vout": vout,
                "fee": raw.get("fee", 0),
                "weight": max(raw.get("weight", raw.get("size", 200) * 4), 4),
                "status": {
                    "confirmed": block_height is not None,
                    "block_height": block_height,
                    "block_time": raw.get("time", 0),
                },
            }
        last_err = f"HTTP {resp.status_code}"
    except Exception as exc:
        last_err = str(exc)

    # Fallback: Mempool.space / Blockstream.info
    for url in [
        f"https://mempool.space/api/tx/{txid}",
        f"https://blockstream.info/api/tx/{txid}",
    ]:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=4)
            if resp.status_code == 200:
                return resp.json()
            last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)

    raise RuntimeError(f"Could not fetch transaction details ({last_err}).")


def analyze_live_tx_forensics(tx: dict):
    vin = tx.get("vin", [])
    vout = tx.get("vout", [])
    num_inputs = len(vin)
    num_outputs = len(vout)

    total_sats = sum(out.get("value", 0) for out in vout)
    total_btc = total_sats / 1e8

    fee_sats = tx.get("fee", 0)
    weight = max(tx.get("weight", 4), 4)
    vsize = weight / 4.0
    fee_rate = fee_sats / vsize

    risk_score = 5
    flags = []

    if num_outputs >= 10:
        risk_score += 35
        flags.append(f"High Fan-Out Structuring ({num_outputs} output wallets — potential peeling/smurfing)")
    elif num_outputs >= 5:
        risk_score += 20
        flags.append(f"Moderate Fan-Out Splitting ({num_outputs} output wallets)")

    if num_inputs >= 10:
        risk_score += 30
        flags.append(f"High Fan-In Consolidation ({num_inputs} input UTXOs merged together)")
    elif num_inputs >= 5:
        risk_score += 15
        flags.append(f"Moderate Input Consolidation ({num_inputs} input UTXOs)")

    if total_btc >= 5.0:
        risk_score += 25
        flags.append(f"High-Value Transfer ({total_btc:.4f} BTC moved in single transaction)")
    elif total_btc >= 1.0:
        risk_score += 15
        flags.append(f"Elevated Transfer Volume ({total_btc:.4f} BTC)")

    if fee_rate >= 50.0:
        risk_score += 15
        flags.append(f"Urgent Priority Fee Spike ({fee_rate:.1f} sat/vB to rush block confirmation)")

    if not flags:
        flags.append("Standard peer-to-peer wallet topology (no structural AML anomalies detected)")

    risk_score = min(risk_score, 99)
    return {
        "num_inputs": num_inputs,
        "num_outputs": num_outputs,
        "total_btc": total_btc,
        "fee_sats": fee_sats,
        "fee_rate": fee_rate,
        "risk_score": risk_score,
        "flags": flags,
    }


st.title("🛡️ GNN-Based Anti-Money Laundering (AML) System")
st.caption("GraphSAGE Benchmark Auditor (Elliptic Dataset) + Real-Time Bitcoin Blockchain Monitor")

if not os.path.exists("aml_bundle.npz"):
    st.error("`aml_bundle.npz` not found! Run `python build_bundle.py` once in your terminal first.")
    st.stop()

graph = load_elliptic_bundle()
num_nodes = len(graph["tx_ids"])
num_edges = len(graph["edge_src"])

# Sidebar summary
st.sidebar.header("System Overview")
st.sidebar.metric("Elliptic Graph Nodes", f"{num_nodes:,}")
st.sidebar.metric("Undirected Payment Edges", f"{num_edges:,}")
st.sidebar.metric("Train Nodes (t ≤ 34)", f"{int(graph['train_mask'].sum()):,}")
st.sidebar.metric("Test Nodes (t > 34)", f"{int(graph['test_mask'].sum()):,}")
st.sidebar.info(
    "**Module 1:** 2-Layer GraphSAGE (`165 → 64 → 64 → 2`)\n\n"
    "**Module 2:** Live Bitcoin Blockchain Forensics"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Elliptic GraphSAGE Auditor",
        "🌐 Live Bitcoin Network",
        "📈 Evaluation & Curves",
        "🧠 System Architecture & Viva",
    ]
)

# ==============================================================================
# TAB 1: ELLIPTIC DATASET AUDITOR (OFFLINE GRAPHSAGE MODEL)
# ==============================================================================
with tab1:
    st.subheader("Audit Historical Bitcoin Transactions (Elliptic Benchmark Dataset)")
    st.write(
        "Select a sample transaction from the unseen future test set (`time_step > 34`) or enter any dataset `txId`."
    )

    test_indices = np.where(graph["test_mask"])[0]
    illicit_test = test_indices[graph["y"][test_indices] == 1]
    licit_test = test_indices[graph["y"][test_indices] == 0]
    unlabeled_all = np.where(graph["y"] == -1)[0]

    if "selected_tx_id" not in st.session_state:
        st.session_state.selected_tx_id = int(graph["tx_ids"][illicit_test[0]])

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🚨 Load Sample Illicit Tx (Test Set)", use_container_width=True):
            pick = np.random.choice(illicit_test)
            st.session_state.selected_tx_id = int(graph["tx_ids"][pick])
    with b2:
        if st.button("✅ Load Sample Licit Tx (Test Set)", use_container_width=True):
            pick = np.random.choice(licit_test)
            st.session_state.selected_tx_id = int(graph["tx_ids"][pick])
    with b3:
        if st.button("❓ Load Sample Unlabeled Tx", use_container_width=True):
            pick = np.random.choice(unlabeled_all)
            st.session_state.selected_tx_id = int(graph["tx_ids"][pick])

    tx_input = st.number_input(
        "Elliptic Transaction ID (txId):",
        value=int(st.session_state.selected_tx_id),
        step=1,
        format="%d",
    )

    if tx_input not in graph["tx_id_to_idx"]:
        st.warning("Transaction ID not found in the Elliptic dataset. Use a sample button or copy a Neighbor txId below.")
    else:
        idx = graph["tx_id_to_idx"][tx_input]
        illicit_prob = float(graph["probs"][idx, 1]) * 100
        licit_prob = float(graph["probs"][idx, 0]) * 100
        pred_class = int(graph["preds"][idx])
        actual_label = int(graph["y"][idx])
        t_step = int(graph["time_step"][idx])

        label_map = {1: "Illicit", 0: "Licit", -1: "Unknown"}
        split_label = "Test" if t_step > 34 else "Train"

        st.markdown("---")
        if pred_class == 1:
            st.error(f"🚨 **GraphSAGE Prediction: ILLICIT TRANSACTION** (Laundering Risk: **{illicit_prob:.2f}%**)")
        else:
            st.success(f"✅ **GraphSAGE Prediction: LICIT TRANSACTION** (Normal Confidence: **{licit_prob:.2f}%**)")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Illicit Risk Score", f"{illicit_prob:.2f}%")
        m2.metric("Licit Confidence", f"{licit_prob:.2f}%")
        m3.metric("Time Step (1–49)", f"{t_step} ({split_label})")
        m4.metric("Ground Truth", label_map[actual_label])

        neighbor_indices = np.unique(graph["edge_dst"][graph["edge_src"] == idx])
        st.markdown(f"### Connected Payment Neighbors ({len(neighbor_indices)} Direct Links)")
        st.caption("GraphSAGE aggregates feature information across 2 hops of these connected transactions.")

        if len(neighbor_indices) > 0:
            rows = []
            for n_idx in neighbor_indices[:15]:
                rows.append(
                    {
                        "Neighbor txId": int(graph["tx_ids"][n_idx]),
                        "Time Step": int(graph["time_step"][n_idx]),
                        "Ground Truth": label_map[int(graph["y"][n_idx])],
                        "Predicted Class": "Illicit" if int(graph["preds"][n_idx]) == 1 else "Licit",
                        "Illicit Risk (%)": round(float(graph["probs"][n_idx, 1]) * 100, 2),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No direct edges recorded for this transaction.")

# ==============================================================================
# TAB 2: LIVE BITCOIN NETWORK MONITOR (REAL-TIME MEMPOOL API)
# ==============================================================================
with tab2:
    st.subheader("Real-Time Bitcoin Blockchain Monitor (Live Mempool Stream)")
    st.write(
        "Pull live unconfirmed transactions happening right now on the global Bitcoin network, or paste any real 64-character Bitcoin transaction hash (`txid`)."
    )

    if st.button("🔄 Fetch Latest Live Bitcoin Transactions", type="primary"):
        try:
            with st.spinner("Connecting to live Bitcoin network..."):
                st.session_state.live_recent_txs = fetch_recent_mempool_txs()
        except Exception as e:
            st.warning(f"Could not reach live Bitcoin API: {e}")

    recent_list = st.session_state.get("live_recent_txs", [])
    default_live_txid = recent_list[0]["txid"] if recent_list else ""

    if recent_list:
        st.markdown("#### Live Unconfirmed Mempool Feed (Latest Broadcasts)")
        feed_rows = []
        for item in recent_list:
            btc_val = item.get("value", 0) / 1e8
            vsize = max(item.get("vsize", 1), 1)
            fee_rate = item.get("fee", 0) / vsize
            feed_rows.append(
                {
                    "Live Bitcoin txid": item["txid"],
                    "Amount (BTC)": round(btc_val, 6),
                    "Fee Rate (sat/vB)": round(fee_rate, 1),
                    "Size (vBytes)": vsize,
                }
            )
        st.dataframe(pd.DataFrame(feed_rows), use_container_width=True)

        chosen_from_feed = st.selectbox(
            "Or pick one of the live transactions above to inspect:",
            options=[item["txid"] for item in recent_list],
        )
        default_live_txid = chosen_from_feed

    live_txid_input = st.text_input(
        "Enter or Paste Any Real Bitcoin Transaction Hash (64-char txid):",
        value=default_live_txid,
        placeholder="e.g., paste any live Bitcoin txid from the table above or a block explorer...",
    )

    if st.button("🔍 Audit Live Bitcoin Transaction") and live_txid_input.strip():
        try:
            with st.spinner("Fetching full wallet inputs, outputs, and upstream links..."):
                tx_data = fetch_live_tx_details(live_txid_input)
                report = analyze_live_tx_forensics(tx_data)

            st.markdown("---")
            score = report["risk_score"]
            if score >= 50:
                st.error(f"🚨 **HIGH STRUCTURAL AML RISK** (Forensic Risk Score: **{score}%**)")
            elif score >= 25:
                st.warning(f"⚠️ **MODERATE AML WATCHLIST** (Forensic Risk Score: **{score}%**)")
            else:
                st.success(f"✅ **LOW STRUCTURAL RISK** (Forensic Risk Score: **{score}%**)")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Forensic Risk Score", f"{score}%")
            c2.metric("Total Transferred", f"{report['total_btc']:.5f} BTC")
            c3.metric("Wallet Topology", f"{report['num_inputs']} In → {report['num_outputs']} Out")
            c4.metric("Fee Rate", f"{report['fee_rate']:.1f} sat/vB")

            status = tx_data.get("status", {})
            if status.get("confirmed"):
                ts = datetime.datetime.fromtimestamp(status.get("block_time", 0), tz=datetime.timezone.utc)
                st.caption(f"Status: Confirmed in Block #{status.get('block_height')} ({ts.strftime('%Y-%m-%d %H:%M UTC')})")
            else:
                st.caption("Status: Unconfirmed (Live in Bitcoin Mempool)")

            st.markdown("#### Forensic Risk Indicators")
            for flag in report["flags"]:
                st.write(f"- {flag}")

            vin = tx_data.get("vin", [])
            parent_rows = []
            for i, inp in enumerate(vin[:10]):
                prevout = inp.get("prevout") or {}
                parent_rows.append(
                    {
                        "Input #": i + 1,
                        "Upstream Parent txid": inp.get("txid", "Coinbase"),
                        "Source Wallet": prevout.get("scriptpubkey_address", "Hidden / Script"),
                        "Input Value (BTC)": round(prevout.get("value", 0) / 1e8, 6),
                    }
                )

            if parent_rows:
                st.markdown("#### Connected Upstream Transactions (Live Graph Inputs)")
                st.caption("Copy any Upstream Parent txid above to trace the money trail backward on the Bitcoin blockchain.")
                st.dataframe(pd.DataFrame(parent_rows), use_container_width=True)

        except Exception as e:
            st.error(f"Unable to audit live transaction: {e}")

# ==============================================================================
# TAB 3: EVALUATION METRICS & SAVED CHARTS
# ==============================================================================
with tab3:
    st.subheader("GraphSAGE Evaluation on Future Test Set (Time Steps 35–49)")

    y_true = graph["y"][graph["test_mask"]]
    y_pred = graph["preds"][graph["test_mask"]]

    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    k1, k2, k3 = st.columns(3)
    k1.metric("Illicit Precision", f"{prec:.4f}")
    k2.metric("Illicit Recall", f"{rec:.4f}")
    k3.metric("Illicit F1-Score", f"{f1:.4f}")

    st.markdown("---")
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.markdown("#### Confusion Matrix")
        if os.path.exists("confusion_matrix.png"):
            st.image("confusion_matrix.png", use_container_width=True)
    with col_img2:
        st.markdown("#### Training Loss & F1 Curve")
        if os.path.exists("training_curve.png"):
            st.image("training_curve.png", use_container_width=True)

# ==============================================================================
# TAB 4: SYSTEM ARCHITECTURE & VIVA NOTES
# ==============================================================================
with tab4:
    st.subheader("How the GNN-Based AML Architecture Works")
    st.markdown(
        """
        1. **Module 1 — Supervised GraphSAGE (Elliptic Benchmark):** Evaluates historical Bitcoin transactions using 165 standardized features and 2-hop neighborhood message passing, validated with ground-truth `Licit` and `Illicit` labels.
        2. **Module 2 — Real-Time Blockchain Forensics (Public Bitcoin APIs):** Connects directly to the public Bitcoin network to inspect live unconfirmed transactions and wallet topologies (fan-out splitting, fan-in consolidation, and high-value transfers) where pre-computed Elliptic features and ground-truth labels do not yet exist.
        3. **Lightweight Deployment Bundle (`aml_bundle.npz`):** Pre-computes GraphSAGE node probabilities and graph edges into a ~4 MB compressed archive so the dashboard runs within 512 MB RAM on cloud platforms like Render.
        """
    )