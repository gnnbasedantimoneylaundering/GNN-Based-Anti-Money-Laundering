import os
import math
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
    initial_sidebar_state="expanded",
)

HEADERS = {"User-Agent": "MCA-GNN-AML-Project/2.0"}


def render_html(raw_html: str):
    """Strip leading indentation so Streamlit Markdown never renders HTML as a code block."""
    cleaned = "\n".join(line.strip() for line in raw_html.strip().splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


# ==============================================================================
# GLOBAL CYBER-FORENSICS THEME & CUSTOM CSS
# ==============================================================================
render_html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    code, .mono {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main container spacing */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0b1324 0%, #132238 55%, #0d2b45 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 22px 28px;
        margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.38);
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.08em;
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 28px;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 14px;
        color: #94a3b8;
        margin: 0;
    }

    /* KPI Stat Cards */
    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.88) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid #38bdf8;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
    }
    .kpi-card.danger { border-top-color: #ef4444; }
    .kpi-card.safe { border-top-color: #10b981; }
    .kpi-card.warn { border-top-color: #f59e0b; }
    .kpi-label {
        font-size: 11.5px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 22px;
        font-weight: 700;
        color: #f1f5f9;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 11.5px;
        color: #64748b;
        margin-top: 4px;
    }

    /* Risk Gauge Banner */
    .verdict-box {
        border-radius: 12px;
        padding: 16px 20px;
        margin: 12px 0 16px 0;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .verdict-danger {
        background: linear-gradient(90deg, rgba(127, 29, 29, 0.55) 0%, rgba(30, 41, 59, 0.85) 100%);
        border-left: 5px solid #ef4444;
    }
    .verdict-warn {
        background: linear-gradient(90deg, rgba(120, 53, 15, 0.55) 0%, rgba(30, 41, 59, 0.85) 100%);
        border-left: 5px solid #f59e0b;
    }
    .verdict-safe {
        background: linear-gradient(90deg, rgba(6, 78, 59, 0.55) 0%, rgba(30, 41, 59, 0.85) 100%);
        border-left: 5px solid #10b981;
    }
    .gauge-track {
        width: 100%;
        height: 10px;
        background: rgba(15, 23, 42, 0.9);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 10px;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Graph Container Card */
    .graph-panel {
        background: #0b1120;
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 12px;
        margin-top: 8px;
        margin-bottom: 14px;
    }

    /* Architecture Module Cards */
    .arch-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 18px 20px;
        height: 100%;
    }
    .arch-step {
        background: rgba(30, 41, 59, 0.7);
        border-left: 3px solid #38bdf8;
        padding: 10px 14px;
        border-radius: 8px;
        margin-bottom: 10px;
        font-size: 13.5px;
        color: #e2e8f0;
    }

    /* Styled Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.65);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
    }
    </style>
    """
)


def kpi_card(label: str, value: str, sub: str = "", tone: str = ""):
    tone_cls = f"kpi-card {tone}".strip()
    render_html(
        f"""
        <div class="{tone_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """
    )


def render_verdict_banner(title: str, subtitle: str, score_pct: float, level: str):
    if level == "danger":
        box_cls = "verdict-box verdict-danger"
        bar_color = "linear-gradient(90deg, #f59e0b, #ef4444)"
    elif level == "warn":
        box_cls = "verdict-box verdict-warn"
        bar_color = "linear-gradient(90deg, #10b981, #f59e0b)"
    else:
        box_cls = "verdict-box verdict-safe"
        bar_color = "linear-gradient(90deg, #059669, #34d399)"

    clamped = max(3.0, min(100.0, float(score_pct)))
    render_html(
        f"""
        <div class="{box_cls}">
            <div style="font-size:17px; font-weight:700; color:#f8fafc;">{title}</div>
            <div style="font-size:13px; color:#cbd5e1; margin-top:3px;">{subtitle}</div>
            <div class="gauge-track">
                <div class="gauge-fill" style="width:{clamped:.1f}%; background:{bar_color};"></div>
            </div>
        </div>
        """
    )


def build_elliptic_ego_svg(center_tx: int, center_pred: int, center_prob: float, neighbors: list) -> str:
    """Render an interactive SVG 1-hop neighborhood topology graph around the selected Elliptic transaction."""
    w, h = 760, 350
    cx, cy = w // 2, h // 2 - 10
    center_color = "#ef4444" if center_pred == 1 else "#10b981"
    center_ring = "rgba(239,68,68,0.28)" if center_pred == 1 else "rgba(16,185,129,0.28)"

    shown = neighbors[:10]
    n = len(shown)
    edges_svg = []
    nodes_svg = []

    if n == 0:
        nodes_svg.append(
            f'<text x="{cx}" y="{cy + 65}" text-anchor="middle" fill="#64748b" font-size="12">'
            f"Isolated node (0 direct edges in benchmark graph)</text>"
        )
    else:
        rx, ry = 265, 118
        for i, nb in enumerate(shown):
            angle = (2 * math.pi * i / n) - (math.pi / 2)
            nx = cx + rx * math.cos(angle)
            ny = cy + ry * math.sin(angle)

            if nb["pred"] == 1 or nb["gt"] == "Illicit":
                n_color = "#ef4444"
                edge_color = "rgba(239, 68, 68, 0.55)"
            elif nb["gt"] == "Unknown":
                n_color = "#64748b"
                edge_color = "rgba(148, 163, 184, 0.35)"
            else:
                n_color = "#10b981"
                edge_color = "rgba(16, 185, 129, 0.45)"

            edges_svg.append(
                f'<line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" '
                f'stroke="{edge_color}" stroke-width="2" stroke-dasharray="4,2" />'
            )

            short_id = str(nb["txid"])[-6:]
            nodes_svg.append(
                f'<g>'
                f'<title>Neighbor txId: {nb["txid"]} | GT: {nb["gt"]} | Illicit Risk: {nb["risk"]}%</title>'
                f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="20" fill="#0f172a" stroke="{n_color}" stroke-width="2.5" />'
                f'<text x="{nx:.1f}" y="{ny - 2:.1f}" text-anchor="middle" fill="#f8fafc" font-size="9.5" font-family="JetBrains Mono">..{short_id}</text>'
                f'<text x="{nx:.1f}" y="{ny + 10:.1f}" text-anchor="middle" fill="{n_color}" font-size="9" font-weight="bold">{nb["risk"]:.0f}%</text>'
                f"</g>"
            )

    svg = (
        f'<div class="graph-panel">'
        f'<div style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:4px; letter-spacing:0.04em;">'
        f"GRAPHSAGE 1-HOP PAYMENT NEIGHBORHOOD TOPOLOGY (HOVER NODES FOR DETAILS)</div>"
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="320" xmlns="http://www.w3.org/2000/svg">'
        f"{''.join(edges_svg)}"
        f"{''.join(nodes_svg)}"
        f'<circle cx="{cx}" cy="{cy}" r="38" fill="{center_ring}" />'
        f'<circle cx="{cx}" cy="{cy}" r="29" fill="#0f172a" stroke="{center_color}" stroke-width="3.5" />'
        f'<text x="{cx}" y="{cy - 4}" text-anchor="middle" fill="#f8fafc" font-size="10" font-weight="bold">TARGET</text>'
        f'<text x="{cx}" y="{cy + 10}" text-anchor="middle" fill="{center_color}" font-size="11" font-weight="bold">{center_prob:.1f}%</text>'
        f'<circle cx="195" cy="{h - 14}" r="6" fill="#ef4444" />'
        f'<text x="207" y="{h - 10}" fill="#cbd5e1" font-size="11">Illicit Node</text>'
        f'<circle cx="325" cy="{h - 14}" r="6" fill="#10b981" />'
        f'<text x="337" y="{h - 10}" fill="#cbd5e1" font-size="11">Licit Node</text>'
        f'<circle cx="445" cy="{h - 14}" r="6" fill="#64748b" />'
        f'<text x="457" y="{h - 10}" fill="#cbd5e1" font-size="11">Unlabeled Bridge Node</text>'
        f"</svg></div>"
    )
    return svg


def build_live_utxo_svg(tx_data: dict, report: dict) -> str:
    """Render a curved UTXO input-to-output forensic flow diagram for a live Bitcoin transaction."""
    w, h = 760, 290
    cx, cy = w // 2, h // 2
    score = report["risk_score"]
    hub_color = "#ef4444" if score >= 50 else ("#f59e0b" if score >= 25 else "#10b981")

    vin = tx_data.get("vin", [])
    vout = tx_data.get("vout", [])
    shown_in = vin[:4]
    shown_out = vout[:4]

    elems = []

    # Draw Input Boxes (Left)
    in_count = max(len(shown_in), 1)
    for i, inp in enumerate(shown_in):
        y = 48 + i * (190 // in_count)
        prev = inp.get("prevout") or {}
        btc = prev.get("value", 0) / 1e8
        addr = prev.get("scriptpubkey_address") or "Wallet Input"
        short_addr = (addr[:8] + "..." + addr[-4:]) if len(addr) > 14 else addr
        elems.append(
            f'<path d="M 185 {y + 16} C 265 {y + 16}, 295 {cy}, {cx - 36} {cy}" '
            f'fill="none" stroke="rgba(56, 189, 248, 0.45)" stroke-width="2" />'
        )
        elems.append(
            f'<rect x="16" y="{y}" width="169" height="32" rx="7" fill="#0f172a" stroke="rgba(56,189,248,0.4)" />'
            f'<text x="26" y="{y + 13}" fill="#94a3b8" font-size="9.5" font-family="JetBrains Mono">{short_addr}</text>'
            f'<text x="26" y="{y + 25}" fill="#38bdf8" font-size="10" font-weight="bold">{btc:.5f} BTC</text>'
        )

    if len(vin) > 4:
        elems.append(
            f'<text x="100" y="{h - 14}" text-anchor="middle" fill="#f59e0b" font-size="11" font-weight="bold">'
            f"+ {len(vin) - 4} more consolidated inputs</text>"
        )

    # Draw Output Boxes (Right)
    out_count = max(len(shown_out), 1)
    for j, out in enumerate(shown_out):
        y = 48 + j * (190 // out_count)
        btc = out.get("value", 0) / 1e8
        elems.append(
            f'<path d="M {cx + 36} {cy} C 465 {cy}, 495 {y + 16}, 575 {y + 16}" '
            f'fill="none" stroke="{hub_color}" stroke-opacity="0.55" stroke-width="2" />'
        )
        elems.append(
            f'<rect x="575" y="{y}" width="169" height="32" rx="7" fill="#0f172a" stroke="{hub_color}" stroke-opacity="0.6" />'
            f'<text x="585" y="{y + 13}" fill="#94a3b8" font-size="9.5">Output #{j + 1}</text>'
            f'<text x="585" y="{y + 25}" fill="#f8fafc" font-size="10" font-weight="bold">{btc:.5f} BTC</text>'
        )

    if len(vout) > 4:
        elems.append(
            f'<text x="660" y="{h - 14}" text-anchor="middle" fill="#f59e0b" font-size="11" font-weight="bold">'
            f"+ {len(vout) - 4} more split outputs</text>"
        )

    svg = (
        f'<div class="graph-panel">'
        f'<div style="font-size:12px; font-weight:600; color:#94a3b8; margin-bottom:4px; letter-spacing:0.04em;">'
        f"LIVE BITCOIN UTXO TOPOLOGY FLOW ({report['num_inputs']} INPUTS → {report['num_outputs']} OUTPUTS)</div>"
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="275" xmlns="http://www.w3.org/2000/svg">'
        f"{''.join(elems)}"
        f'<circle cx="{cx}" cy="{cy}" r="36" fill="#0f172a" stroke="{hub_color}" stroke-width="3.5" />'
        f'<text x="{cx}" y="{cy - 4}" text-anchor="middle" fill="#cbd5e1" font-size="9.5" font-weight="bold">RISK</text>'
        f'<text x="{cx}" y="{cy + 11}" text-anchor="middle" fill="{hub_color}" font-size="13" font-weight="bold">{score}%</text>'
        f"</svg></div>"
    )
    return svg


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
    # Primary: Blockchain.info (fast & reliable on Render)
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

    # Primary: Blockchain.info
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


# ==============================================================================
# TOP HERO HEADER
# ==============================================================================
render_html(
    """
    <div class="hero-banner">
        <div class="hero-badge">● GraphSAGE Neural Engine + Live Blockchain Telemetry</div>
        <h1 class="hero-title">🛡️ GNN-Based Anti-Money Laundering (AML) System</h1>
        <p class="hero-subtitle">
            2-Layer GraphSAGE Neighborhood Aggregation on Elliptic Bitcoin Graph (203,769 Nodes) &amp; Real-Time UTXO Forensic Auditing
        </p>
    </div>
    """
)

if not os.path.exists("aml_bundle.npz"):
    st.error("`aml_bundle.npz` not found! Run `python build_bundle.py` once in your terminal first.")
    st.stop()

graph = load_elliptic_bundle()
num_nodes = len(graph["tx_ids"])
num_edges = len(graph["edge_src"])

# ==============================================================================
# SIDEBAR TELEMETRY PANEL
# ==============================================================================
with st.sidebar:
    render_html(
        """
        <div style="padding: 8px 0 12px 0;">
            <div style="font-size:13px; font-weight:700; letter-spacing:0.06em; color:#38bdf8; text-transform:uppercase;">
                Graph Telemetry Overview
            </div>
            <div style="font-size:12px; color:#94a3b8; margin-top:2px;">
                Elliptic Temporal Benchmark (t = 1..49)
            </div>
        </div>
        """
    )
    kpi_card("Elliptic Graph Nodes", f"{num_nodes:,}", "165 standardized features / node")
    st.write("")
    kpi_card("Undirected Payment Edges", f"{num_edges:,}", "Bidirectional message passing")
    st.write("")
    kpi_card("Train Split (t ≤ 34)", f"{int(graph['train_mask'].sum()):,}", "Chronological historical window", "safe")
    st.write("")
    kpi_card("Test Split (t > 34)", f"{int(graph['test_mask'].sum()):,}", "Unseen future evaluation window", "warn")
    st.markdown("---")
    render_html(
        """
        <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(56,189,248,0.22); border-radius:10px; padding:12px; font-size:12.5px; color:#cbd5e1;">
            <div style="font-weight:700; color:#f8fafc; margin-bottom:6px;">Active Pipeline Modules</div>
            <div><b>1. GraphSAGE Model:</b> <span class="mono">165 → 64 → 64 → 2</span></div>
            <div style="margin-top:4px;"><b>2. Live UTXO Forensics:</b> Real-time Mempool &amp; Fan-In/Fan-Out Analyzer</div>
        </div>
        """
    )

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Elliptic GraphSAGE Auditor",
        "🌐 Live Bitcoin Network",
        "📈 Evaluation & Curves",
        "🧠 Architecture & Methodology",
    ]
)

# ==============================================================================
# TAB 1: ELLIPTIC DATASET AUDITOR (OFFLINE GRAPHSAGE MODEL)
# ==============================================================================
with tab1:
    st.subheader("Audit Historical Bitcoin Transactions (Elliptic Benchmark Dataset)")
    st.caption(
        "Inspect transactions from the unseen future test split (time_step > 34) and visualize their 2-hop neighborhood risk propagation."
    )

    test_indices = np.where(graph["test_mask"])[0]
    illicit_test = test_indices[graph["y"][test_indices] == 1]
    licit_test = test_indices[graph["y"][test_indices] == 0]
    unlabeled_all = np.where(graph["y"] == -1)[0]

    if "selected_tx_id" not in st.session_state:
        st.session_state.selected_tx_id = int(graph["tx_ids"][illicit_test[0]])

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🚨 Sample Illicit Tx (Test Set)", use_container_width=True):
            pick = np.random.choice(illicit_test)
            st.session_state.selected_tx_id = int(graph["tx_ids"][pick])
    with b2:
        if st.button("✅ Sample Licit Tx (Test Set)", use_container_width=True):
            pick = np.random.choice(licit_test)
            st.session_state.selected_tx_id = int(graph["tx_ids"][pick])
    with b3:
        if st.button("❓ Sample Unlabeled Bridge Tx", use_container_width=True):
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
        split_label = "Future Test" if t_step > 34 else "Historical Train"

        if pred_class == 1:
            render_verdict_banner(
                f"🚨 GRAPHSAGE ALERT: ILLICIT TRANSACTION DETECTED ({illicit_prob:.2f}% Risk)",
                f"2-hop neighborhood aggregation indicates strong money-laundering topology at Time Step {t_step}.",
                illicit_prob,
                "danger",
            )
        else:
            render_verdict_banner(
                f"✅ GRAPHSAGE CLEAR: LICIT TRANSACTION ({licit_prob:.2f}% Normal Confidence)",
                f"Transaction features and payment neighborhood conform to legitimate activity at Time Step {t_step}.",
                illicit_prob,
                "safe",
            )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            kpi_card(
                "Illicit Risk Score",
                f"{illicit_prob:.2f}%",
                "Softmax P(Illicit)",
                "danger" if pred_class == 1 else "safe",
            )
        with m2:
            kpi_card("Licit Confidence", f"{licit_prob:.2f}%", "Softmax P(Licit)")
        with m3:
            kpi_card("Temporal Window", f"Step {t_step} / 49", split_label)
        with m4:
            gt_tone = "danger" if actual_label == 1 else ("safe" if actual_label == 0 else "warn")
            kpi_card("Verified Ground Truth", label_map[actual_label], "Elliptic investigator label", gt_tone)

        neighbor_indices = np.unique(graph["edge_dst"][graph["edge_src"] == idx])
        neighbor_records = []
        for n_idx in neighbor_indices[:15]:
            neighbor_records.append(
                {
                    "txid": int(graph["tx_ids"][n_idx]),
                    "time_step": int(graph["time_step"][n_idx]),
                    "gt": label_map[int(graph["y"][n_idx])],
                    "pred": int(graph["preds"][n_idx]),
                    "risk": round(float(graph["probs"][n_idx, 1]) * 100, 2),
                }
            )

        st.markdown(f"#### Interactive Neighborhood Subgraph ({len(neighbor_indices)} Direct Edges)")
        render_html(build_elliptic_ego_svg(tx_input, pred_class, illicit_prob, neighbor_records))

        if neighbor_records:
            st.markdown("#### Connected Payment Neighbors (Feature Aggregation Table)")
            df_neighbors = pd.DataFrame(
                [
                    {
                        "Neighbor txId": r["txid"],
                        "Time Step": r["time_step"],
                        "Ground Truth": r["gt"],
                        "GraphSAGE Prediction": "🚨 Illicit" if r["pred"] == 1 else "✅ Licit",
                        "Illicit Risk (%)": r["risk"],
                    }
                    for r in neighbor_records
                ]
            )
            st.dataframe(df_neighbors, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: LIVE BITCOIN NETWORK MONITOR (REAL-TIME MEMPOOL API)
# ==============================================================================
with tab2:
    st.subheader("Real-Time Bitcoin Blockchain Monitor (Live Mempool Stream)")
    st.caption(
        "Stream unconfirmed transactions directly from the live Bitcoin network or inspect any real 64-character transaction hash (txid)."
    )

    col_btn1, col_btn2 = st.columns([2, 1])
    with col_btn1:
        if st.button("🔄 Fetch Latest Live Bitcoin Transactions", type="primary", use_container_width=True):
            try:
                with st.spinner("Streaming live transactions from Bitcoin network..."):
                    fetched = fetch_recent_mempool_txs()
                    st.session_state.live_recent_txs = fetched
                    if fetched:
                        st.session_state.live_txid_input = fetched[0]["txid"]
                        st.session_state.live_selectbox_txid = fetched[0]["txid"]
                        st.session_state.last_table_picked_txid = None
            except Exception as e:
                st.warning(f"Could not reach live Bitcoin API: {e}")

    with col_btn2:
        if st.button("🚨 Load High-Consolidation Demo Tx", use_container_width=True):
            whale_txid = "a1075db55d416d3ca199f55b6084e2115b9345e16c5cf302fc80e9d5fbf5d48d"
            st.session_state.live_txid_input = whale_txid
            st.session_state.auto_audit_trigger = True

    recent_list = st.session_state.get("live_recent_txs", [])
    if "live_txid_input" not in st.session_state:
        st.session_state.live_txid_input = recent_list[0]["txid"] if recent_list else ""

    if recent_list:
        st.markdown("#### Live Unconfirmed Mempool Feed (Click Any Row Checkbox to Select)")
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

        table_event = st.dataframe(
            pd.DataFrame(feed_rows),
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row",
            key="live_mempool_table",
        )

        selected_rows = table_event.selection.rows if table_event and table_event.selection else []
        if selected_rows:
            picked_txid = recent_list[selected_rows[0]]["txid"]
            if st.session_state.get("last_table_picked_txid") != picked_txid:
                st.session_state.last_table_picked_txid = picked_txid
                st.session_state.live_txid_input = picked_txid
                st.session_state.live_selectbox_txid = picked_txid

        def sync_from_selectbox():
            st.session_state.live_txid_input = st.session_state.live_selectbox_txid

        txid_options = [item["txid"] for item in recent_list]
        if st.session_state.get("live_selectbox_txid") not in txid_options:
            st.session_state.live_selectbox_txid = txid_options[0]

        st.selectbox(
            "Or select a live transaction from the dropdown:",
            options=txid_options,
            key="live_selectbox_txid",
            on_change=sync_from_selectbox,
        )

    live_txid_input = st.text_input(
        "Target Bitcoin Transaction Hash (64-char txid):",
        key="live_txid_input",
        placeholder="Click 'Fetch Latest Live Bitcoin Transactions' above or paste any real Bitcoin txid...",
    )

    run_audit = st.button("🔍 Audit Live Bitcoin Transaction", use_container_width=True)
    if st.session_state.pop("auto_audit_trigger", False):
        run_audit = True

    if run_audit and live_txid_input.strip():
        try:
            with st.spinner("Inspecting wallet inputs, outputs, and upstream UTXO links..."):
                tx_data = fetch_live_tx_details(live_txid_input)
                report = analyze_live_tx_forensics(tx_data)

            score = report["risk_score"]
            if score >= 50:
                render_verdict_banner(
                    f"🚨 HIGH STRUCTURAL AML RISK DETECTED (Forensic Risk Score: {score}%)",
                    "Abnormal wallet consolidation, fan-out splitting, or high-value velocity flagged.",
                    score,
                    "danger",
                )
            elif score >= 25:
                render_verdict_banner(
                    f"⚠️ MODERATE AML WATCHLIST (Forensic Risk Score: {score}%)",
                    "Elevated structural complexity detected; secondary analyst review recommended.",
                    score,
                    "warn",
                )
            else:
                render_verdict_banner(
                    f"✅ LOW STRUCTURAL RISK (Forensic Risk Score: {score}%)",
                    "Standard peer-to-peer UTXO topology with normal fee dynamics.",
                    score,
                    "safe",
                )

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                tone = "danger" if score >= 50 else ("warn" if score >= 25 else "safe")
                kpi_card("Forensic Risk Score", f"{score}%", "Structural UTXO index", tone)
            with c2:
                kpi_card("Total Volume", f"{report['total_btc']:.5f} BTC", "Total output value")
            with c3:
                kpi_card("Wallet Topology", f"{report['num_inputs']} In → {report['num_outputs']} Out", "UTXO fan-in / fan-out")
            with c4:
                kpi_card("Miner Fee Rate", f"{report['fee_rate']:.1f} sat/vB", f"{report['fee_sats']:,} satoshis")

            status = tx_data.get("status", {})
            if status.get("confirmed"):
                ts = datetime.datetime.fromtimestamp(status.get("block_time", 0), tz=datetime.timezone.utc)
                st.caption(f"Blockchain Status: Confirmed in Block #{status.get('block_height')} ({ts.strftime('%Y-%m-%d %H:%M UTC')})")
            else:
                st.caption("Blockchain Status: Unconfirmed (Live in Bitcoin Mempool)")

            # Dynamic Curved UTXO Money-Flow Diagram
            render_html(build_live_utxo_svg(tx_data, report))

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
                        "Upstream Parent Reference": inp.get("txid", "Coinbase"),
                        "Source Wallet Address": prevout.get("scriptpubkey_address", "Hidden / Script"),
                        "Input Value (BTC)": round(prevout.get("value", 0) / 1e8, 6),
                    }
                )

            if parent_rows:
                st.markdown("#### Connected Upstream Transactions (Live Input Trail)")
                st.dataframe(pd.DataFrame(parent_rows), use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Unable to audit live transaction: {e}")

# ==============================================================================
# TAB 3: EVALUATION METRICS & SAVED CHARTS
# ==============================================================================
with tab3:
    st.subheader("GraphSAGE Evaluation on Future Test Set (Time Steps 35–49)")
    st.caption("Evaluated strictly on unseen future time steps using Class-Weighted Cross-Entropy Loss.")

    y_true = graph["y"][graph["test_mask"]]
    y_pred = graph["preds"][graph["test_mask"]]

    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    k1, k2, k3 = st.columns(3)
    with k1:
        kpi_card("Illicit Precision", f"{prec:.4f}", "True Illicit / Predicted Illicit", "safe")
    with k2:
        kpi_card("Illicit Recall", f"{rec:.4f}", "Laundering cases captured")
    with k3:
        kpi_card("Illicit F1-Score", f"{f1:.4f}", "Harmonic mean (Precision & Recall)", "warn")

    st.markdown("---")
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.markdown("#### Confusion Matrix (Future Test Split)")
        if os.path.exists("confusion_matrix.png"):
            st.image("confusion_matrix.png", use_container_width=True)
    with col_img2:
        st.markdown("#### Training Loss & Validation F1 Curve")
        if os.path.exists("training_curve.png"):
            st.image("training_curve.png", use_container_width=True)

# ==============================================================================
# TAB 4: SYSTEM ARCHITECTURE & METHODOLOGY
# ==============================================================================
with tab4:
    st.subheader("Two-Module GNN-Based Anti-Money Laundering Architecture")
    col_a, col_b = st.columns(2)

    with col_a:
        render_html(
            """
            <div class="arch-card">
                <div style="font-size:16px; font-weight:700; color:#38bdf8; margin-bottom:12px;">
                    Module 1: Supervised GraphSAGE Auditor
                </div>
                <div class="arch-step"><b>1. Graph Construction:</b> 203,769 Bitcoin transactions linked by 468,710 bidirectional payment edges across 49 temporal steps.</div>
                <div class="arch-step"><b>2. Inductive Neighborhood Aggregation:</b> 2-layer GraphSAGE (<code>165 → 64 → 64 → 2</code>) aggregates 93 local features and 72 neighborhood features across 2 hops.</div>
                <div class="arch-step"><b>3. Imbalance Optimization:</b> Trained with Class-Weighted Cross-Entropy Loss on historical steps (t ≤ 34) and validated on future steps (t &gt; 34).</div>
            </div>
            """
        )

    with col_b:
        render_html(
            """
            <div class="arch-card">
                <div style="font-size:16px; font-weight:700; color:#34d399; margin-bottom:12px;">
                    Module 2: Real-Time UTXO Forensic Monitor
                </div>
                <div class="arch-step"><b>1. Live Telemetry Stream:</b> Queries public Bitcoin REST endpoints over IPv4 to inspect unconfirmed mempool transactions in real time.</div>
                <div class="arch-step"><b>2. Structural Topology Scoring:</b> Evaluates fan-out peeling (1 → N splits), fan-in consolidation (N → 1 merges), high-value transfers, and urgent fee spikes.</div>
                <div class="arch-step"><b>3. Cloud Bundle Optimization:</b> Pre-computes GraphSAGE node probabilities into a 4 MB compressed archive (<code>aml_bundle.npz</code>) for fast cloud execution.</div>
            </div>
            """
        )