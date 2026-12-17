"""SentiTube frontend (Streamlit). Talks to the FastAPI backend over HTTP."""
import os
import re

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

BACKEND = os.environ.get("BACKEND_URL", "http://localhost:8000")
COLORS = {
    "positive": "#10B981",  # Emerald
    "neutral": "#64748B",   # Slate
    "negative": "#EF4444",  # Rose/Red
}
BG_TINTS = {
    "positive": "#ECFDF5",
    "neutral": "#F8FAFC",
    "negative": "#FEF2F2",
}

st.set_page_config(
    page_title="SentiTube • AI Comment Intelligence",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
    --bg-primary: #F8FAFC;
    --bg-secondary: #FFFFFF;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #94A3B8;
    --border: #E2E8F0;
    --border-strong: #CBD5E1;
    --accent: #2563EB;
    --accent-dark: #1D4ED8;
    --positive: #10B981;
    --neutral: #64748B;
    --negative: #EF4444;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.05);
    --shadow-md: 0 4px 6px -1px rgba(15, 23, 42, 0.08), 0 2px 4px -1px rgba(15, 23, 42, 0.04);
    --shadow-lg: 0 10px 15px -3px rgba(15, 23, 42, 0.08), 0 4px 6px -2px rgba(15, 23, 42, 0.04);
    --shadow-xl: 0 20px 25px -5px rgba(15, 23, 42, 0.1), 0 10px 10px -5px rgba(15, 23, 42, 0.04);
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background: #F8FAFC !important;
    background-image:
        radial-gradient(circle at 0% 0%, rgba(37, 99, 235, 0.03) 0%, transparent 40%),
        radial-gradient(circle at 100% 0%, rgba(16, 185, 129, 0.03) 0%, transparent 40%) !important;
    background-attachment: fixed !important;
    color: var(--text-primary);
    -webkit-font-smoothing: antialiased;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 4rem;
    max-width: 1280px;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.8) !important;
    backdrop-filter: blur(12px) saturate(180%);
    border-bottom: 1px solid rgba(226, 232, 240, 0.6);
}

/* ============ SIDEBAR (Kept Original - Looks Good) ============ */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0F1E 0%, #111827 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.12);
    box-shadow: 4px 0 24px rgba(10, 15, 30, 0.12);
}
[data-testid="stSidebar"] * { color: #E2E8F0; }
[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.12);
    margin: 1.25rem 0;
}

.sb-brand {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.18) 0%, rgba(16, 185, 129, 0.08) 100%);
    border: 1px solid rgba(96, 165, 250, 0.24);
    border-radius: var(--radius-md);
    padding: 18px;
    margin-bottom: 16px;
    position: relative;
    overflow: hidden;
}
.sb-brand::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(59, 130, 246, 0.15) 0%, transparent 60%);
    pointer-events: none;
}
.sb-brand-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
    margin: 0;
    position: relative;
}
.sb-brand-sub {
    font-size: 0.75rem;
    color: #93C5FD !important;
    font-weight: 600;
    margin-top: 4px;
    position: relative;
}

.sb-status-ok, .sb-status-err {
    border-radius: var(--radius-md);
    padding: 14px 16px;
    position: relative;
    overflow: hidden;
}
.sb-status-ok {
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(52, 211, 153, 0.28);
}
.sb-status-ok::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: #10B981;
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.6);
}
.sb-status-ok .dot {
    color: #34D399 !important;
    font-weight: 700;
    font-size: 0.82rem;
    display: flex;
    align-items: center;
    gap: 6px;
}
.sb-status-ok .sub {
    color: #A7F3D0 !important;
    font-size: 0.75rem;
    margin-top: 4px;
    font-weight: 500;
}

.sb-status-err {
    background: rgba(239, 68, 68, 0.1);
    border: 1px solid rgba(248, 113, 113, 0.28);
}
.sb-status-err::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: #EF4444;
    box-shadow: 0 0 12px rgba(239, 68, 68, 0.6);
}
.sb-status-err .dot { color: #FCA5A5 !important; font-weight: 700; font-size: 0.82rem; }
.sb-status-err .sub { color: #FECACA !important; font-size: 0.75rem; margin-top: 4px; }

.sb-card {
    background: rgba(30, 41, 59, 0.5);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: var(--radius-md);
    padding: 14px 16px;
    margin-bottom: 12px;
}
.sb-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8 !important;
    font-weight: 700;
    margin-bottom: 8px;
}
.sb-value {
    font-size: 0.85rem;
    font-weight: 600;
    color: #F8FAFC !important;
    word-break: break-all;
    font-family: 'JetBrains Mono', monospace;
}

.sb-step {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
    font-size: 0.8rem;
    color: #CBD5E1 !important;
}
.sb-step-num {
    background: linear-gradient(135deg, #2563EB, #1D4ED8);
    color: #FFFFFF !important;
    font-weight: 700;
    font-size: 0.7rem;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.4);
}

.mini-bar-row { margin-bottom: 10px; }
.mini-bar-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 4px;
    color: #E2E8F0;
}
.mini-bar-track {
    height: 6px;
    background: rgba(148, 163, 184, 0.15);
    border-radius: 999px;
    overflow: hidden;
}
.mini-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1);
}

/* ============ HERO ============ */
.hero-card {
    background:
        radial-gradient(circle at 85% 15%, rgba(56, 189, 248, 0.15), transparent 45%),
        radial-gradient(circle at 15% 85%, rgba(16, 185, 129, 0.12), transparent 45%),
        linear-gradient(125deg, #0F172A 0%, #1E293B 50%, #1D4ED8 100%);
    border: 1px solid rgba(147, 197, 253, 0.16);
    border-radius: var(--radius-lg);
    padding: 40px;
    margin-bottom: 2rem;
    color: #FFFFFF;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow-xl);
}
.hero-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(147, 197, 253, 0.6), transparent);
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #E0F2FE;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 6px 16px;
    border-radius: 999px;
    margin-bottom: 16px;
}
.hero-card h1 {
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -0.035em;
    margin: 0;
    color: #FFFFFF;
    line-height: 1.1;
}
.hero-card p {
    font-size: 1.05rem;
    color: #CBD5E1;
    margin: 0.75rem 0 0;
    max-width: 720px;
    line-height: 1.65;
}

/* ============ CARDS / PANELS (UPGRADED) ============ */
.workspace-box {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 28px 32px;
    box-shadow: var(--shadow-sm);
    transition: all 0.2s ease;
}
.workspace-box:hover {
    box-shadow: var(--shadow-md);
    border-color: #CBD5E1;
}
.workspace-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    padding-bottom: 20px;
    margin-bottom: 24px;
    border-bottom: 1px solid var(--border);
}
.chip-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
}
.meta-chip {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E40AF;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 6px 14px;
    border-radius: 999px;
    letter-spacing: 0.02em;
}

/* ============ METRICS ============ */
[data-testid="stMetric"] {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 20px 24px;
    box-shadow: var(--shadow-sm);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    position: relative;
    overflow: hidden;
}
[data-testid="stMetric"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #2563EB, #10B981);
    opacity: 0;
    transition: opacity 0.2s ease;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: #BFDBFE;
    box-shadow: var(--shadow-md);
}
[data-testid="stMetric"]:hover::before { opacity: 1; }
[data-testid="stMetricLabel"] p {
    color: var(--text-secondary);
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.01em;
}
[data-testid="stMetricValue"] {
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.03em;
}

/* ============ TABS (UPGRADED) ============ */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #FFFFFF;
    padding: 8px;
    border-radius: var(--radius-md);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
    margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
    padding: 12px 24px;
    font-weight: 600;
    border-radius: var(--radius-sm);
    color: var(--text-secondary);
    border: none !important;
    transition: all 0.2s ease;
    background: transparent;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--accent);
    background: #F1F5F9;
}
.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
}

/* ============ BUTTONS & INPUTS (UPGRADED) ============ */
.stButton > button, .stDownloadButton > button {
    border-radius: var(--radius-sm);
    font-weight: 600;
    padding: 0.6rem 1.4rem;
    border: 1px solid var(--border-strong);
    background: var(--bg-secondary);
    color: var(--text-primary);
    box-shadow: var(--shadow-sm);
    transition: all 0.2s ease;
    font-size: 0.88rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--accent);
    background: #EFF6FF;
    color: var(--accent-dark);
    transform: translateY(-1px);
    box-shadow: var(--shadow-md);
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
    color: #FFFFFF;
    border: none;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.4);
    color: #FFFFFF;
    transform: translateY(-2px);
}

textarea, input, [data-baseweb="select"] > div {
    border-radius: var(--radius-sm) !important;
    border: 1.5px solid var(--border) !important;
    background-color: var(--bg-secondary) !important;
    box-shadow: var(--shadow-sm);
    transition: all 0.2s ease;
    font-size: 0.95rem;
}
textarea:focus, input:focus, [data-baseweb="select"] > div:focus-within {
    background-color: #FFFFFF !important;
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.1) !important;
}

/* ============ RESULT CARD ============ */
.result-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 32px;
    border-left-width: 6px;
    box-shadow: var(--shadow-lg);
    position: relative;
    overflow: hidden;
}
.result-card::after {
    content: '';
    position: absolute;
    top: 0; right: 0;
    width: 150px;
    height: 150px;
    background: radial-gradient(circle, currentColor 0%, transparent 70%);
    opacity: 0.05;
    pointer-events: none;
}
.result-tag {
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-secondary);
    font-weight: 700;
}
.result-verdict {
    font-size: 2.75rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    margin: 8px 0 16px;
    line-height: 1.1;
}
.result-conf-pill {
    display: inline-block;
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 0.9rem;
    font-weight: 700;
}

/* ============ TEXT HELPERS ============ */
.panel-title {
    font-weight: 700;
    font-size: 1.15rem;
    color: var(--text-primary);
    margin: 0 0 6px;
    letter-spacing: -0.01em;
}
.muted {
    color: var(--text-secondary);
    font-size: 0.9rem;
    margin: 0;
    line-height: 1.6;
}

/* ============ DATAFRAME ============ */
[data-testid="stDataFrame"] {
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border) !important;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
}

/* ============ SCROLLBAR ============ */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: #CBD5E1;
    border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover { background: #94A3B8; }

/* ============ RESPONSIVE ============ */
@media (max-width: 640px) {
    .hero-card h1 { font-size: 2rem; }
    .hero-card, .workspace-box { padding: 20px; }
    .result-verdict { font-size: 2rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- backend helpers ----------
def api(method, path, show_error=True, **kw):
    try:
        r = requests.request(method, f"{BACKEND}{path}", timeout=180, **kw)
    except requests.exceptions.ConnectionError:
        if show_error:
            st.error("Can't reach the backend API. Start the FastAPI server first, then refresh.")
        return None
    if r.status_code >= 400:
        if show_error:
            try:
                msg = r.json().get("detail", r.text)
            except Exception:
                msg = r.text
            st.error(str(msg))
        return None
    return r.json()


def donut(counts: dict, height=310):
    labels = [c for c in ["positive", "neutral", "negative"] if counts.get(c, 0) > 0]
    values = [counts[c] for c in labels]
    total = sum(values)
    fig = go.Figure(
        go.Pie(
            labels=[c.capitalize() for c in labels],
            values=values,
            hole=0.66,
            marker=dict(colors=[COLORS[c] for c in labels], line=dict(color="#FFFFFF", width=2)),
            sort=False,
            textinfo="percent",
            textfont=dict(size=13, family="Plus Jakarta Sans"),
            hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(t=12, b=28, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center", font=dict(size=12)),
        annotations=[
            dict(
                text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#64748B'>Total</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color="#0F172A", family="Plus Jakarta Sans"),
                showarrow=False,
            )
        ],
    )
    return fig


def prob_bars(probs: dict):
    order = ["negative", "neutral", "positive"]
    fig = go.Figure(
        go.Bar(
            x=[probs[c] for c in order],
            y=[c.capitalize() for c in order],
            orientation="h",
            width=0.52,
            marker=dict(color=[COLORS[c] for c in order]),
            text=[f"  {probs[c]:.1%}" for c in order],
            textposition="outside",
            textfont=dict(size=13, color="#0F172A", family="Plus Jakarta Sans"),
            hovertemplate="<b>%{y}</b>: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(t=10, b=10, l=10, r=55),
        xaxis=dict(range=[0, 1.18], visible=False),
        yaxis=dict(tickfont=dict(size=13, color="#334155", family="Plus Jakarta Sans")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------- sidebar ----------
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-brand-title">💬 SentiTube AI</div>
            <div class="sb-brand-sub">Comment Intelligence Studio</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    health = api("GET", "/health", show_error=False)
    sidebar_stats = api("GET", "/data/stats", show_error=False) if health else None

    if health:
        st.markdown(
            f"""
            <div class="sb-status-ok">
                <div class="dot">● API Connected & Ready</div>
                <div class="sub">{health['rows_in_dataset']:,} labeled comments available</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sb-status-err">
                <div class="dot">● Backend Offline</div>
                <div class="sub">Start FastAPI on port 8000 to run inference</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if sidebar_stats and sidebar_stats.get("label_counts"):
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sb-card"><div class="sb-label">Dataset Sentiment Mix</div>', unsafe_allow_html=True)
        lc = sidebar_stats["label_counts"]
        tot = max(sum(lc.values()), 1)
        for cls_name, hex_col in [("positive", "#10B981"), ("neutral", "#94A3B8"), ("negative", "#EF4444")]:
            val = lc.get(cls_name, 0)
            pct = (val / tot) * 100
            st.markdown(
                f"""
                <div class="mini-bar-row">
                    <div class="mini-bar-head">
                        <span>{cls_name.capitalize()}</span>
                        <span>{pct:.1f}%</span>
                    </div>
                    <div class="mini-bar-track">
                        <div class="mini-bar-fill" style="width:{pct:.1f}%;background:{hex_col};"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    st.markdown(
        """
        <div class="sb-card">
            <div class="sb-label">Model & Pipeline</div>
            <div class="sb-value" style="margin-bottom:6px;">Bidirectional LSTM</div>
            <div style="font-size:0.78rem;color:#94A3B8;line-height:1.5;">
                • 3 Classes: Positive, Neutral, Negative<br>
                • Macro-F1 Early Stopping<br>
                • 5x Weighted Human Feedback Loop
            </div>
        </div>
        <div class="sb-card">
            <div class="sb-label">Backend Endpoint</div>
            <div class="sb-value">""" + BACKEND + """</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sb-card">
            <div class="sb-label">How to Use</div>
            <div class="sb-step"><span class="sb-step-num">1</span><span>Test a comment or paste a YouTube URL</span></div>
            <div class="sb-step"><span class="sb-step-num">2</span><span>Save corrections on tricky predictions</span></div>
            <div class="sb-step"><span class="sb-step-num">3</span><span>Retrain in the Model tab to adapt</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- hero ----------
st.markdown(
    """
<div class="hero-card">
  <div class="hero-badge">✦ AI Sentiment Intelligence</div>
  <h1>SentiTube Analytics</h1>
  <p>Decode audience emotion across individual YouTube comments or entire video threads — powered by a custom Bidirectional LSTM trained on real creator engagement data.</p>
</div>
""",
    unsafe_allow_html=True,
)

tab_comment, tab_video, tab_data, tab_model = st.tabs(
    [
        "💬 Analyze Comment",
        "🎬 Analyze Video",
        "📊 Dataset Explorer",
        "🧠 Model & Retraining",
    ]
)

# ---------- tab 1: single comment ----------
LABELS = ["positive", "neutral", "negative"]
SAMPLES = {
    "🔥 Positive": "Bro never fails to put a massive smile on my face, best creator on the internet hands down!",
    "😐 Neutral": "The final round with the last three players starts right around the 18-minute mark.",
    "👎 Negative": "Too much loud screaming and fast cuts, couldn't even watch past the first two minutes.",
}

with tab_comment:
    st.markdown(
        """
        <div class="workspace-box">
            <div class="workspace-header">
                <div>
                    <div class="panel-title">Test a Single Comment</div>
                    <p class="muted">Enter any English YouTube comment below or load a quick sample to inspect sentiment probabilities.</p>
                </div>
                <div class="chip-row">
                    <span class="meta-chip">Real-Time Inference</span>
                    <span class="meta-chip">Active Feedback</span>
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    sc1, sc2, sc3, sc4 = st.columns([1.15, 1.15, 1.15, 1.55])
    if sc1.button("🟢 Positive Sample", use_container_width=True):
        st.session_state["comment_input"] = SAMPLES["🔥 Positive"]
        st.rerun()
    if sc2.button("⚪ Neutral Sample", use_container_width=True):
        st.session_state["comment_input"] = SAMPLES["😐 Neutral"]
        st.rerun()
    if sc3.button("🔴 Negative Sample", use_container_width=True):
        st.session_state["comment_input"] = SAMPLES["👎 Negative"]
        st.rerun()
    if sc4.button("🧹 Clear Input", use_container_width=True):
        st.session_state["comment_input"] = ""
        st.rerun()

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    text = st.text_area(
        "Comment text",
        key="comment_input",
        height=125,
        label_visibility="collapsed",
        placeholder="Paste or type a YouTube comment here (e.g., 'This challenge was incredible, best video in months!')...",
    )

    current_txt = st.session_state.get("comment_input", "")
    char_cnt = len(current_txt)
    word_cnt = len(current_txt.split()) if current_txt.strip() else 0

    act1, act2, _ = st.columns([1.3, 2.2, 2.5])
    with act1:
        run_pred = st.button("⚡ Analyze Sentiment", type="primary", use_container_width=True)
    with act2:
        st.markdown(
            f"<div style='padding-top:10px;font-size:0.82rem;color:#64748B;font-weight:600;'>"
            f"{word_cnt} words · {char_cnt} characters</div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

    if run_pred:
        if not text.strip():
            st.warning("Please type or select a comment first.")
        else:
            res = api("POST", "/predict", json={"text": text})
            if res:
                st.session_state["last"] = {"text": text, "res": res}

    last = st.session_state.get("last")
    if last:
        st.markdown("<br>", unsafe_allow_html=True)
        res = last["res"]
        lbl = res["label"]
        col = COLORS[lbl]
        tint = BG_TINTS[lbl]
        emoji = {"positive": "😊", "neutral": "😐", "negative": "😠"}[lbl]

        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.markdown(
                f"""<div class="result-card" style="border-left-color:{col}">
                <div class="result-tag">Predicted Sentiment</div>
                <div class="result-verdict" style="color:{col}">{emoji} {lbl.capitalize()}</div>
                <div class="result-conf-pill" style="background:{tint};color:{col};">
                    {res['confidence']:.1%} Confidence Score
                </div>
                </div>""",
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(
                """<div class="workspace-box" style="padding:18px 22px;">
                <div class="panel-title">Class Probability Distribution</div>""",
                unsafe_allow_html=True,
            )
            st.plotly_chart(prob_bars(res["probabilities"]), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("🛠️ Wrong prediction? Submit a correction to improve the model", expanded=(res["confidence"] < 0.65)):
            if res["confidence"] < 0.55:
                st.info("Low confidence detected — human feedback on borderline comments improves model accuracy significantly.")
            others = [l for l in LABELS if l != res["label"]]
            c_col1, c_col2 = st.columns([2, 1])
            with c_col1:
                correct = st.radio(
                    "Select the true sentiment label:",
                    LABELS,
                    index=LABELS.index(others[0]),
                    horizontal=True,
                    key="fix_label",
                )
            with c_col2:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Save Correction", use_container_width=True):
                    fb = api(
                        "POST",
                        "/feedback",
                        json={"text": last["text"], "label": correct, "predicted": res["label"]},
                    )
                    if fb:
                        st.success(f"Saved! ({fb['total']} total corrections queued for retraining)")

# ---------- tab 2: video ----------
with tab_video:
    st.markdown(
        """
        <div class="workspace-box">
            <div class="workspace-header">
                <div>
                    <div class="panel-title">Batch Analyze a YouTube Video</div>
                    <p class="muted">Paste a full YouTube URL to fetch comments and generate an audience sentiment breakdown.</p>
                </div>
                <div class="chip-row">
                    <span class="meta-chip">Up to 2,000 Comments</span>
                    <span class="meta-chip">CSV Export</span>
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([3.2, 1])
    url = c1.text_input("YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
    n = c2.number_input("Max Comments", 50, 2000, 300, step=50)

    if st.button("🎬 Analyze Video Comments", type="primary"):
        m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
        if not m:
            st.error("Invalid YouTube link. Please paste a full video URL (e.g., https://www.youtube.com/watch?v=...).")
        else:
            with st.spinner("Fetching comments from YouTube and running BiLSTM inference..."):
                data = api(
                    "POST",
                    "/youtube/analyze",
                    json={"video_id": m.group(1), "max_comments": int(n)},
                )
            if data:
                st.session_state["video"] = data

    st.markdown("</div>", unsafe_allow_html=True)

    data = st.session_state.get("video")
    if data:
        st.markdown("<br>", unsafe_allow_html=True)
        df = pd.DataFrame(data["results"])
        st.markdown(
            f"<div class='panel-title' style='font-size:1.25rem;'>🎬 {data['title']}</div>"
            f"<p class='muted'>Channel: <b>{data['channel']}</b></p><br>",
            unsafe_allow_html=True,
        )
        if df.empty:
            st.warning("No English comments with 3 or more words were found on this video.")
        else:
            counts = df["sentiment"].value_counts().to_dict()
            total = len(df)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Comments Analyzed", f"{total:,}")
            m2.metric("Positive", f"{counts.get('positive', 0) / total:.1%}", f"{counts.get('positive', 0):,} comments")
            m3.metric("Neutral", f"{counts.get('neutral', 0) / total:.1%}", f"{counts.get('neutral', 0):,} comments")
            m4.metric("Negative", f"{counts.get('negative', 0) / total:.1%}", f"{counts.get('negative', 0):,} comments")

            st.markdown("<br>", unsafe_allow_html=True)
            a, b = st.columns([1, 1.7], gap="large")
            with a:
                st.markdown("<div class='workspace-box' style='padding:18px 22px;'><div class='panel-title'>Sentiment Share</div>", unsafe_allow_html=True)
                st.plotly_chart(donut(counts), use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
            with b:
                st.markdown("<div class='workspace-box' style='padding:18px 22px;'>", unsafe_allow_html=True)
                f_col1, f_col2 = st.columns([1.5, 1])
                with f_col1:
                    st.markdown("<div class='panel-title'>Comment Feed</div>", unsafe_allow_html=True)
                with f_col2:
                    pick = st.selectbox("Filter by sentiment", ["all", "positive", "neutral", "negative"], label_visibility="collapsed")
                view = df if pick == "all" else df[df["sentiment"] == pick]
                st.dataframe(
                    view[["author", "comment", "sentiment", "confidence", "likes"]],
                    use_container_width=True,
                    height=310,
                    hide_index=True,
                    column_config={
                        "confidence": st.column_config.ProgressColumn(
                            "Confidence", format="%.0f%%", min_value=0, max_value=1
                        ),
                    },
                )
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.download_button(
                "⬇️ Download Full Report (CSV)",
                df.to_csv(index=False).encode("utf-8-sig"),
                "video_sentiment.csv",
                "text/csv",
            )

# ---------- tab 3: dataset ----------
with tab_data:
    stats = api("GET", "/data/stats")
    if stats:
        d1, d2, d3 = st.columns(3)
        d1.metric("Total Dataset Comments", f"{stats['total']:,}")
        d2.metric("Source Videos", stats["videos"])
        d3.metric("Avg. Comment Length", f"{stats['avg_words']} words")

        st.markdown("<br>", unsafe_allow_html=True)
        a, b = st.columns([1, 1.65], gap="large")
        with a:
            st.markdown("<div class='workspace-box' style='padding:18px 22px;'><div class='panel-title'>Class Balance</div>", unsafe_allow_html=True)
            st.plotly_chart(donut(stats["label_counts"]), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with b:
            st.markdown("<div class='workspace-box' style='padding:18px 22px;'><div class='panel-title'>Sentiment Breakdown by Video</div>", unsafe_allow_html=True)
            pv = pd.DataFrame(stats["per_video"])
            fig = go.Figure()
            for c in ["positive", "neutral", "negative"]:
                fig.add_bar(
                    y=pv["video_title"].str.slice(0, 38),
                    x=pv[c],
                    name=c.capitalize(),
                    orientation="h",
                    marker_color=COLORS[c],
                )
            fig.update_layout(
                barmode="stack",
                height=310,
                margin=dict(t=10, b=25, l=10, r=10),
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='workspace-box'><div class='panel-title'>Random Sample Inspector</div>", unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1.2, 1.5, 1])
        lab = f1.selectbox("Filter Label", ["all", "positive", "neutral", "negative"], key="ds_label")
        rows = f2.slider("Number of Rows", 5, 100, 20)
        with f3:
            st.markdown("<br>", unsafe_allow_html=True)
            fetch_btn = st.button("Load Sample", use_container_width=True)
        if fetch_btn:
            sample = api("GET", "/data/sample", params={"label": lab, "n": rows})
            if sample:
                st.dataframe(pd.DataFrame(sample), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------- tab 4: model ----------
with tab_model:
    try:
        r = requests.get(f"{BACKEND}/model/metrics", timeout=30)
        met = r.json() if r.status_code == 200 else None
    except requests.exceptions.ConnectionError:
        met = None

    if not met:
        st.info("No evaluation metrics found yet. Run `python backend/train.py` to generate them.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{met['accuracy']:.1%}")
        k2.metric("Macro F1 Score", f"{met['macro_f1']:.3f}" if met.get("macro_f1") is not None else "N/A")
        k3.metric("Training Samples", f"{met['train_size']:,}")
        k4.metric("Test Samples", f"{met['test_size']:,}")

        if met.get("train_counts_balanced"):
            st.caption(
                f"Class balancing applied — Raw counts: `{met['train_counts_raw']}` → Balanced: `{met['train_counts_balanced']}`"
            )

        st.markdown("<br>", unsafe_allow_html=True)
        a, b = st.columns([1.25, 1], gap="large")
        with a:
            st.markdown("<div class='workspace-box' style='padding:18px 22px;'><div class='panel-title'>Classification Report</div>", unsafe_allow_html=True)
            rep = pd.DataFrame(met["report"]).T[["precision", "recall", "f1-score", "support"]]
            st.dataframe(
                rep.style.format(
                    {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}
                ),
                use_container_width=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with b:
            st.markdown("<div class='workspace-box' style='padding:18px 22px;'><div class='panel-title'>Confusion Matrix</div>", unsafe_allow_html=True)
            cm = met["confusion_matrix"]
            fig = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=[c.capitalize() for c in met["classes"]],
                    y=[c.capitalize() for c in met["classes"]],
                    colorscale="Blues",
                    text=cm,
                    texttemplate="<b>%{text}</b>",
                    textfont=dict(size=14),
                    showscale=False,
                )
            )
            fig.update_layout(
                height=280,
                margin=dict(t=10, b=10, l=10, r=10),
                xaxis_title="Predicted Label",
                yaxis_title="Actual Label",
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.caption(
            "Note: Ground-truth labels in the base dataset were bootstrapped via VADER, so test metrics reflect agreement with VADER + human corrections."
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="workspace-box">
            <div class="panel-title">🔄 Active Learning & Retraining</div>
            <p class="muted">User corrections saved in the first tab are weighted (5x) and merged into the training pipeline when you trigger retraining.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fbs = api("GET", "/feedback/stats")
    if fbs:
        q1, q2 = st.columns(2)
        q1.metric("Saved Human Corrections", fbs["total"])
        q2.metric("Retraining Pipeline Status", fbs["retrain"]["status"].capitalize())
        if fbs["label_counts"]:
            st.bar_chart(pd.Series(fbs["label_counts"]), color="#2563EB")
        st.caption(f"Status log: {fbs['retrain']['message']}")

    b1, b2, _ = st.columns([1.2, 1, 2])
    if b1.button("🚀 Retrain Model Now", type="primary", use_container_width=True):
        r = api("POST", "/retrain")
        if r:
            st.info(r["message"])
    if b2.button("🔄 Refresh Status", use_container_width=True):
        st.rerun()