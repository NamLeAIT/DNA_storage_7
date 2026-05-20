from __future__ import annotations

import streamlit as st


def apply_style() -> None:
    st.markdown(
        """
<style>
:root {
    --bg: #f8fafc;
    --card: rgba(255,255,255,0.90);
    --text: #0f172a;
    --muted: #64748b;
    --border: rgba(90,125,156,0.20);
    --primary: #2563eb;
    --primary-soft: #dbeafe;
    --success-soft: #dcfce7;
    --warning-soft: #fef3c7;
    --error-soft: #fee2e2;
}

html, body, [class*="css"] {
    font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #f8fafc 0%, #eef5ff 100%);
}

.block-container {
    padding-top: 1.0rem;
    padding-bottom: 2.4rem;
    max-width: 1280px;
}

h1 { font-size: 32px !important; font-weight: 820 !important; letter-spacing: -0.03em; color: var(--text); }
h2 { font-size: 23px !important; font-weight: 780 !important; letter-spacing: -0.02em; color: var(--text); }
h3 { font-size: 18px !important; font-weight: 720 !important; margin-top: 0.35rem !important; color: var(--text); }
h4 { font-size: 15.5px !important; font-weight: 700 !important; color: var(--text); }
p, label, div, span { font-size: 15px; }
small, .small-note { color: var(--muted); font-size: 13px; line-height: 1.45; }

/* Main Streamlit bordered containers: soft cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(180deg, rgba(255,255,255,0.96), rgba(248,251,255,0.96));
    border: 1px solid var(--border) !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.045);
}

/* Metrics */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.86);
    border: 1px solid rgba(90,125,156,0.16);
    border-radius: 14px;
    padding: 0.48rem 0.65rem;
}
div[data-testid="stMetricLabel"] p { font-size: 12.5px !important; color: var(--muted) !important; }
div[data-testid="stMetricValue"] { font-size: 22px !important; font-weight: 780 !important; color: var(--text) !important; }

/* Buttons */
.stButton button, .stDownloadButton button {
    border-radius: 12px !important;
    font-weight: 680 !important;
    border: 1px solid rgba(37,99,235,0.20) !important;
}

/* Inputs */
div[data-baseweb="input"] input,
div[data-baseweb="select"] div,
textarea {
    border-radius: 11px !important;
}

/* Hero */
.hero-card {
    padding: 1.05rem 1.15rem;
    border-radius: 20px;
    border: 1px solid rgba(37,99,235,0.16);
    background: radial-gradient(circle at 12% 10%, rgba(37,99,235,0.12), transparent 34%),
                linear-gradient(135deg, rgba(255,255,255,0.96), rgba(239,246,255,0.88));
    box-shadow: 0 12px 34px rgba(15, 23, 42, 0.045);
    margin-bottom: 0.85rem;
}
.hero-title {
    font-size: 30px;
    font-weight: 850;
    letter-spacing: -0.035em;
    color: var(--text);
    margin-bottom: 0.22rem;
}
.hero-subtitle {
    color: var(--muted);
    font-size: 14.5px;
    line-height: 1.45;
}

/* Stepper */
.pipeline-steps {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.5rem;
    margin: 0.8rem 0 1.0rem 0;
}
.pipeline-step {
    border: 1px solid rgba(90,125,156,0.18);
    border-radius: 14px;
    background: rgba(255,255,255,0.80);
    padding: 0.55rem 0.55rem;
    min-height: 58px;
}
.pipeline-step.done {
    background: linear-gradient(180deg, rgba(220,252,231,0.92), rgba(240,253,244,0.92));
    border-color: rgba(34,197,94,0.25);
}
.pipeline-step.current {
    background: linear-gradient(180deg, rgba(219,234,254,0.98), rgba(239,246,255,0.98));
    border-color: rgba(37,99,235,0.35);
}
.step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 20px;
    height: 20px;
    border-radius: 999px;
    background: rgba(37,99,235,0.10);
    color: var(--primary);
    font-size: 12px;
    font-weight: 800;
    margin-right: 0.35rem;
}
.step-name { font-weight: 720; color: var(--text); font-size: 13px; }
.step-state { color: var(--muted); font-size: 11.8px; margin-top: 0.18rem; }

/* Section headers */
.step-heading {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin: 0.12rem 0 0.9rem 0;
}
.step-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 10px;
    background: var(--primary-soft);
    color: var(--primary);
    font-weight: 850;
    font-size: 15px;
}
.step-title {
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--text);
}

.pipeline-box {
    padding: 0.75rem 0.9rem;
    border-radius: 15px;
    border: 1px solid rgba(90,125,156,0.18);
    background: rgba(255,255,255,0.76);
    color: var(--muted);
}

/* DNA/code previews */
code, pre, textarea {
    font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace !important;
}

/* Tables */
div[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}

@media (max-width: 900px) {
    .pipeline-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-title { font-size: 26px; }
}
</style>
""",
        unsafe_allow_html=True,
    )
