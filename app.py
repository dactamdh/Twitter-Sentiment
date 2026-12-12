# -*- coding: utf-8 -*-
"""
Hệ thống hỗ trợ phân loại tweet (THU088)
Giao diện tinh gọn 2 tab: Phân loại 1 tweet & Phân loại hàng loạt (CSV).
Hỗ trợ Twitter-RoBERTa (ngữ cảnh thực tế), BiLSTM và Logistic Regression.
"""
import html
import inspect
import json
import os
import re
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from preprocess import clean_text

try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

warnings.filterwarnings("ignore", message=".*does not support masking.*")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

BASE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(BASE, "models")
RS = os.path.join(BASE, "results")

st.set_page_config(
    page_title="Hệ thống hỗ trợ phân loại tweet",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- Tương thích tham số độ rộng giữa các bản Streamlit ----------
def _width_kw(fn):
    params = inspect.signature(fn).parameters
    if "width" in params:
        try:
            if params["width"].default in ("stretch", "content"):
                return {"width": "stretch"}
        except Exception:
            pass
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


DF_KW = _width_kw(st.dataframe)
BTN_KW = _width_kw(st.button)
DL_KW = _width_kw(st.download_button)
PLOTLY_KW = _width_kw(st.plotly_chart)


# ---------- CSS giao diện: Sidebar tối nổi bật + Banner full-width sát mép ----------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-canvas: #F1F5F9;
    --bg-card: #FFFFFF;
    --ink-primary: #0F172A;
    --ink-secondary: #475569;
    --ink-muted: #64748B;
    --border-subtle: #E2E8F0;
    --accent: #2563EB;
    --accent-soft: #EFF6FF;
    --danger: #DC2626;
    --danger-bg: #FEF2F2;
    --danger-border: #FECACA;
    --safe: #059669;
    --safe-bg: #ECFDF5;
    --safe-border: #A7F3D0;
    --warn: #D97706;
    --warn-bg: #FFFBEB;
    --warn-border: #FDE68A;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background-color: var(--bg-canvas);
    color: var(--ink-primary);
}

/* Xóa khung ẩn chứa <style> để không tạo khoảng hở phía trên banner */
div[data-testid="stElementContainer"]:has(style),
div.element-container:has(style),
div[data-testid="stDecoration"],
div[data-testid="stAppDeployButton"],
.stDeployButton {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    overflow: visible !important;
    pointer-events: none !important;
}
header[data-testid="stHeader"] button {
    pointer-events: auto !important;
    color: #E2E8F0 !important;
}
div[data-testid="stToolbar"] {
    top: 0.7rem !important;
    right: 0.9rem !important;
}
div[data-testid="stStatusWidget"] {
    top: 0.65rem !important;
    right: 3.2rem !important;
}
div[data-testid="stStatusWidget"] * {
    color: #E2E8F0 !important;
}

section[data-testid="stMain"] {
    overflow-x: hidden !important;
}
section[data-testid="stMain"] .block-container,
div[data-testid="stMainBlockContainer"] {
    padding-top: 0 !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 100% !important;
}

/* ===== SIDEBAR NỔI BẬT (DEEP NAVY GRADIENT) ===== */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1120 0%, #111C38 55%, #172554 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.16);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.1rem !important;
}
section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stRadio p {
    color: #E2E8F0 !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(148, 163, 184, 0.32) !important;
    border-radius: 10px !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
    color: #F8FAFC !important;
    fill: #F8FAFC !important;
}
div[data-baseweb="popover"] li,
div[data-baseweb="popover"] span {
    color: #0F172A !important;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 13px 14px;
    border-radius: 13px;
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.35) 0%, rgba(14, 165, 233, 0.22) 100%);
    border: 1px solid rgba(96, 165, 250, 0.35);
    margin-bottom: 18px;
}
.sb-brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #3B82F6 0%, #06B6D4 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.45);
}
.sb-brand-title {
    font-size: 14.5px;
    font-weight: 800;
    color: #FFFFFF !important;
    line-height: 1.2;
}
.sb-brand-sub {
    font-size: 11.5px;
    color: #93C5FD !important;
}

.sb-section-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #93C5FD !important;
    margin: 16px 0 7px 0;
}

.sb-thr-card {
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(96, 165, 250, 0.28);
    border-radius: 13px;
    padding: 14px 15px;
    margin: 12px 0 14px 0;
}
.sb-thr-label {
    font-size: 11px;
    font-weight: 700;
    color: #93C5FD !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.sb-thr-value {
    font-size: 30px;
    font-weight: 800;
    color: #FFFFFF !important;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    margin: 4px 0 6px 0;
}
.sb-thr-note {
    font-size: 12px;
    color: #CBD5E1 !important;
    line-height: 1.45;
}

.sb-note-box {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.38);
    border-radius: 11px;
    padding: 10px 12px;
    font-size: 12px;
    color: #FDE68A !important;
    line-height: 1.45;
    margin-top: 10px;
}

/* ===== HERO BANNER FULL-BLEED CHẠM SIDEBAR & MÉP MÀN HÌNH ===== */
.hero-banner {
    background: linear-gradient(120deg, #0B1120 0%, #1E3A8A 58%, #0284C7 100%);
    margin: 0 -2.2rem 18px -2.2rem !important;
    width: calc(100% + 4.4rem) !important;
    border-radius: 0 !important;
    padding: 18px 4.5rem 18px 2.2rem !important;
    color: #FFFFFF;
    box-shadow: 0 6px 20px -10px rgba(15, 23, 42, 0.45);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}
.hero-title {
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    color: #FFFFFF;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    color: #F8FAFC;
    white-space: nowrap;
}

/* ===== TABS PILL: TÔ ĐẦY Ô, BO GÓC, KHÔNG CẮT CHỮ ===== */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px !important;
    background: #FFFFFF !important;
    padding: 6px !important;
    border-radius: 12px !important;
    border: 1px solid var(--border-subtle) !important;
    margin-bottom: 16px !important;
    width: fit-content !important;
}
.stTabs [data-baseweb="tab-border"],
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}
.stTabs button[data-baseweb="tab"] {
    height: auto !important;
    min-height: 40px !important;
    padding: 9px 22px !important;
    margin: 0 !important;
    border-radius: 9px !important;
    border: none !important;
    background: transparent !important;
    color: var(--ink-secondary) !important;
    box-sizing: border-box !important;
    white-space: nowrap !important;
    overflow: visible !important;
    transition: background 0.15s ease, color 0.15s ease !important;
}
.stTabs button[data-baseweb="tab"]:hover {
    background: #F1F5F9 !important;
    color: var(--ink-primary) !important;
}
.stTabs button[data-baseweb="tab"] p,
.stTabs button[data-baseweb="tab"] div[data-testid="stMarkdownContainer"] {
    margin: 0 !important;
    padding: 0 !important;
    font-weight: 700 !important;
    font-size: 13.5px !important;
    color: inherit !important;
    line-height: 1.3 !important;
}
.stTabs button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px -3px rgba(37, 99, 235, 0.55) !important;
}
.stTabs button[data-baseweb="tab"][aria-selected="true"] p,
.stTabs button[data-baseweb="tab"][aria-selected="true"] span {
    color: #FFFFFF !important;
}

/* ===== NÚT BẤM ===== */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1.3rem;
    box-shadow: 0 4px 12px -4px rgba(37, 99, 235, 0.55);
}
.stButton > button[kind="primary"]:hover {
    filter: brightness(1.06);
}
.stButton > button[kind="secondary"] {
    background: #FFFFFF;
    color: #334155;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.55rem 1.1rem;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #DC2626;
    color: #DC2626;
    background: #FEF2F2;
}

/* ===== CARDS & KPI ===== */
.ui-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 2px 10px -4px rgba(15, 23, 42, 0.06);
}
.ui-card-title {
    font-size: 14.5px;
    font-weight: 700;
    color: var(--ink-primary);
    margin: 0 0 4px 0;
}
.ui-card-sub {
    font-size: 12.5px;
    color: var(--ink-muted);
    margin: 0 0 10px 0;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid var(--border-subtle);
    border-radius: 13px;
    padding: 15px 17px;
    box-shadow: 0 2px 8px -4px rgba(15, 23, 42, 0.05);
    height: 100%;
}
.kpi-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-muted);
    margin-bottom: 5px;
}
.kpi-value {
    font-size: 25px;
    font-weight: 800;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    margin-bottom: 6px;
}
.kpi-sub {
    font-size: 12px;
    color: var(--ink-secondary);
}
.kpi-pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
}
.pill-red { background: var(--danger-bg); color: var(--danger); border: 1px solid var(--danger-border); }
.pill-green { background: var(--safe-bg); color: var(--safe); border: 1px solid var(--safe-border); }
.pill-blue { background: var(--accent-soft); color: var(--accent); border: 1px solid #BFDBFE; }
.pill-amber { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-border); }

/* ===== BANNER KẾT LUẬN ===== */
.verdict-box {
    border-radius: 14px;
    padding: 18px 22px;
    margin: 14px 0 14px 0;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
}
.verdict-danger {
    background: linear-gradient(135deg, #FEF2F2 0%, #FFF5F5 100%);
    border: 1px solid #FCA5A5;
    border-left: 6px solid #DC2626;
}
.verdict-safe {
    background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
    border: 1px solid #86EFAC;
    border-left: 6px solid #059669;
}
.verdict-kicker {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 3px;
}
.verdict-heading {
    font-size: 21px;
    font-weight: 800;
    margin: 0 0 4px 0;
}
.verdict-desc {
    font-size: 13px;
    color: #334155;
    margin: 0;
}
.verdict-score-wrap {
    text-align: right;
    min-width: 160px;
}
.verdict-score {
    font-size: 32px;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    line-height: 1.05;
}
.prob-bar-track {
    position: relative;
    width: 100%;
    height: 10px;
    background: #E2E8F0;
    border-radius: 999px;
    margin-top: 10px;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 999px;
}
.prob-bar-thr {
    position: absolute;
    top: -5px;
    width: 3px;
    height: 20px;
    background: #0F172A;
    border-radius: 2px;
}

/* ===== TOKEN CHIPS ===== */
.token-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 12px 14px;
    background: #F8FAFC;
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    line-height: 1.85;
}
.token-chip {
    display: inline-flex;
    align-items: center;
    padding: 3px 9px;
    border-radius: 7px;
    font-size: 13.5px;
    font-weight: 600;
    color: #0F172A;
}

textarea {
    border-radius: 12px !important;
    border-color: #CBD5E1 !important;
    font-size: 14.5px !important;
    background-color: #FFFFFF !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------- Nạp mô hình & dữ liệu ----------
@st.cache_resource
def load_lr():
    return joblib.load(os.path.join(MD, "lr_pipeline.joblib"))


@st.cache_resource
def load_bilstm():
    path = os.path.join(MD, "bilstm.keras")
    if not os.path.exists(path):
        return None, "không tìm thấy models/bilstm.keras"
    try:
        from tensorflow import keras
        return keras.models.load_model(path), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


@st.cache_resource
def load_roberta():
    """Tải lazy mô hình Transformer tiền huấn luyện trên nhãn người (hiểu ngữ cảnh, mỉa mai)."""
    try:
        import torch
        from transformers import pipeline as hf_pipeline
        pipe = hf_pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            top_k=None,
            truncation=True,
            max_length=128,
            device=0 if torch.cuda.is_available() else -1,
        )
        return pipe, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


@st.cache_data
def read_csv(name):
    p = os.path.join(RS, name)
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def read_json(name):
    p = os.path.join(RS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


lr = load_lr()
bilstm, bilstm_err = load_bilstm()
THR = read_json("thresholds.json")
tfidf, clf = lr.named_steps["tfidf"], lr.named_steps["clf"]
FEATS, COEF = tfidf.get_feature_names_out(), clf.coef_[0]


def predict(texts, model_key):
    texts = [str(t) for t in texts]
    if model_key == "roberta":
        rb, rb_err = load_roberta()
        if rb is None:
            raise RuntimeError(
                f"Chưa thể nạp Twitter-RoBERTa ({rb_err}). "
                "Hãy cài: pip install transformers torch"
            )
        out = rb(texts, batch_size=32)
        return np.array(
            [next(d["score"] for d in o if d["label"].lower() == "negative") for o in out],
            dtype=float,
        )
    if model_key == "bilstm" and bilstm is not None:
        import tensorflow as tf
        clean = np.array([clean_text(t) for t in texts], dtype=object)
        return bilstm.predict(tf.constant(clean.astype(str))[:, None], batch_size=1024, verbose=0).ravel()
    return lr.predict_proba(texts)[:, 1]


def contributions(text):
    x = tfidf.transform([text])
    df = pd.DataFrame({"từ": FEATS[x.indices], "đóng góp": x.data * COEF[x.indices]})
    return df.sort_values("đóng góp", key=np.abs, ascending=False)


def highlight_tokens_html(text):
    contrib_df = contributions(text)
    contrib = dict(zip(contrib_df["từ"], contrib_df["đóng góp"])) if len(contrib_df) else {}
    max_abs = max([abs(v) for v in contrib.values()] + [1e-9])
    tokens = clean_text(text).split()
    if not tokens:
        return "<div class='token-wrap'><span style='color:#64748B'>Không có từ hợp lệ sau khi làm sạch.</span></div>"
    chips = []
    for w in tokens:
        v = sum(contrib.get(k, 0.0) for k in re.findall(r"\w\w+", w))
        ratio = min(abs(v) / max_abs, 1.0)
        if abs(v) < 1e-6:
            bg, border = "#FFFFFF", "#E2E8F0"
        elif v > 0:
            bg = f"rgba(220, 38, 38, {0.10 + ratio * 0.38:.2f})"
            border = f"rgba(220, 38, 38, {0.25 + ratio * 0.45:.2f})"
        else:
            bg = f"rgba(5, 150, 105, {0.10 + ratio * 0.35:.2f})"
            border = f"rgba(5, 150, 105, {0.25 + ratio * 0.45:.2f})"
        chips.append(
            f"<span class='token-chip' title='Đóng góp LR: {v:+.3f}' style='background:{bg};border:1px solid {border}'>"
            f"{html.escape(w)}</span>"
        )
    return f"<div class='token-wrap'>{''.join(chips)}</div>"


def kpi_html(label, value, sub="", pill_text="", pill_cls="pill-blue"):
    pill = f"<span class='kpi-pill {pill_cls}'>{html.escape(pill_text)}</span>" if pill_text else ""
    sub_html = f"<div class='kpi-sub'>{pill} {html.escape(sub)}</div>" if (pill or sub) else ""
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(str(value))}</div>"
        f"{sub_html}"
        f"</div>"
    )


def style_plotly(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=48, t=38, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A", size=12),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1")
    return fig


def _clear_tweet():
    st.session_state["tweet_input"] = ""


# ---------- SIDEBAR CẤU HÌNH ----------
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-brand-icon">🛡️</div>
            <div>
                <div class="sb-brand-title">Tweet Classifier</div>
                <div class="sb-brand-sub">Đồ án THU088 · USSH</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div class='sb-section-label'>1. Chọn mô hình</div>", unsafe_allow_html=True)
    model_opts = {
        "Twitter-RoBERTa (Ngữ cảnh thực tế · Gold F1 0.80)": "roberta",
    }
    if bilstm is not None:
        model_opts["BiLSTM (Train trên dataset · Test F1 0.91)"] = "bilstm"
    model_opts["Logistic Regression (Nhẹ, giải thích từ · Test F1 0.87)"] = "lr"

    model_label = st.selectbox("Mô hình", list(model_opts), label_visibility="collapsed")
    model_key = model_opts[model_label]
    model_short = {"roberta": "Twitter-RoBERTa", "bilstm": "BiLSTM", "lr": "Logistic Regression"}[model_key]

    if bilstm_err:
        st.warning(f"Không nạp được BiLSTM ({bilstm_err}).")

    st.markdown("<div class='sb-section-label'>2. Chế độ ngưỡng gắn cờ</div>", unsafe_allow_html=True)
    MODES = {
        "Cân bằng (F1 tốt nhất)": ("best_f1", "Cân bằng giữa tỷ lệ phát hiện và lượng cảnh báo sai."),
        "Không bỏ sót (Recall cao)": ("recall90", "Ưu tiên bắt tối đa tweet tiêu cực, chấp nhận lọc tay nhiều hơn."),
        "Tiết kiệm nhân sự (Precision cao)": ("precision90", "Chỉ gắn cờ các tweet chắc chắn tiêu cực để giảm tải kiểm duyệt."),
    }
    mode_name = st.radio("Kịch bản", list(MODES), label_visibility="collapsed")
    mode_key, mode_desc = MODES[mode_name]

    ROBERTA_THRS = {"best_f1": 0.50, "recall90": 0.35, "precision90": 0.75}
    if model_key == "roberta":
        thr = ROBERTA_THRS[mode_key]
    else:
        thr = float(THR.get(model_key, {}).get(mode_key, 0.5))

    st.markdown(
        f"""
        <div class="sb-thr-card">
            <div class="sb-thr-label">Ngưỡng gắn cờ đang áp dụng</div>
            <div class="sb-thr-value">{thr:.3f}</div>
            <div class="sb-thr-note">{html.escape(mode_desc)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_key in ("bilstm", "lr"):
        st.markdown(
            """
            <div class="sb-note-box">
                💡 <b>Lưu ý:</b> BiLSTM & LR học từ nhãn tự động TextBlob của bộ dữ liệu Twitter gốc,
                nên có thể nhận sai câu mỉa mai hoặc câu dùng từ tích cực ngược ngữ cảnh.
                Chuyển sang <b>Twitter-RoBERTa</b> để phân loại câu đời thực chính xác hơn.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------- HERO BANNER FULL-BLEED ----------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🛡️ Hệ thống hỗ trợ phân loại tweet</div>
        <div class="hero-badges">
            <span class="hero-pill">🤖 {model_short}</span>
            <span class="hero-pill">🎯 Ngưỡng: {thr:.3f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["🔎 Phân loại 1 tweet", "📥 Phân loại hàng loạt (CSV)"])


# ==============================================================================
# TAB 1: PHÂN LOẠI 1 TWEET
# ==============================================================================
with tab1:
    if "tweet_input" not in st.session_state:
        st.session_state["tweet_input"] = ""

    text = st.text_area(
        "Nhập hoặc dán nội dung tweet cần phân loại (tiếng Anh)",
        key="tweet_input",
        height=115,
        placeholder="Ví dụ: Tried my best all day just for everything to fall apart anyway. Exhausted.",
    )

    b1, b2, b3 = st.columns([1.2, 0.9, 3.9])
    b1.button("🔍 Phân tích ngay", type="primary", **BTN_KW)
    b2.button("🗑️ Xóa nội dung", type="secondary", on_click=_clear_tweet, **BTN_KW)
    b3.caption("Kết quả tự động cập nhật khi bạn đổi mô hình hoặc ngưỡng ở thanh bên.")

    if text.strip():
        try:
            with st.spinner(f"Đang phân tích bằng {model_short}..."):
                p_active = float(predict([text], model_key)[0])
        except Exception as e:
            st.error(str(e))
            st.stop()

        flagged = p_active >= thr
        v_cls = "verdict-danger" if flagged else "verdict-safe"
        v_color = "#DC2626" if flagged else "#059669"
        v_kicker = "CẢNH BÁO · VƯỢT NGƯỠNG GẮN CỜ" if flagged else "AN TOÀN · DƯỚI NGƯỠNG GẮN CỜ"
        v_title = "🚩 Tiêu cực / Phản cảm" if flagged else "✅ Không tiêu cực"
        margin = p_active - thr
        v_desc = (
            f"Mô hình {model_short} đánh giá xác suất tiêu cực cao hơn ngưỡng {thr:.3f} ({margin:+.1%})."
            if flagged
            else f"Mô hình {model_short} đánh giá xác suất tiêu cực thấp hơn ngưỡng {thr:.3f} ({margin:+.1%})."
        )
        pct_width = max(1.0, min(100.0, p_active * 100.0))
        thr_pos = max(1.0, min(99.0, thr * 100.0))

        st.markdown(
            f"""
            <div class="verdict-box {v_cls}">
                <div style="flex: 1; min-width: 260px;">
                    <div class="verdict-kicker" style="color:{v_color};">{v_kicker}</div>
                    <div class="verdict-heading" style="color:{v_color};">{v_title}</div>
                    <p class="verdict-desc">{html.escape(v_desc)}</p>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill" style="width:{pct_width:.1f}%;background:{v_color};"></div>
                        <div class="prob-bar-thr" style="left:{thr_pos:.1f}%;" title="Ngưỡng {thr:.3f}"></div>
                    </div>
                </div>
                <div class="verdict-score-wrap">
                    <div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;">Xác suất tiêu cực</div>
                    <div class="verdict-score" style="color:{v_color};">{p_active:.1%}</div>
                    <div style="font-size:12px;color:#475569;margin-top:2px;">Ngưỡng: <b>{thr:.3f}</b></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns([1.05, 1.15], gap="medium")
        with col_left:
            st.markdown(
                "<div class='ui-card'>"
                "<div class='ui-card-title'>Phân rã từ khóa (trọng số Logistic Regression)</div>"
                "<div class='ui-card-sub'>Đỏ: đẩy về <b>Tiêu cực</b> · Xanh lá: kéo về <b>Không tiêu cực</b>. Rê chuột lên từng từ để xem điểm.</div>"
                f"{highlight_tokens_html(text)}"
                "</div>",
                unsafe_allow_html=True,
            )

        with col_right:
            with st.container(border=True):
                st.markdown("<div class='ui-card-title'>Top từ ảnh hưởng mạnh nhất (hệ số LR)</div>", unsafe_allow_html=True)
                top = contributions(text).head(8)
                if len(top):
                    plot_top = top.iloc[::-1].copy()
                    plot_top["Hướng"] = np.where(plot_top["đóng góp"] > 0, "Đẩy về tiêu cực", "Kéo về không tiêu cực")
                    if HAS_PLOTLY:
                        max_val = float(plot_top["đóng góp"].abs().max()) * 1.28 + 0.1
                        fig = px.bar(
                            plot_top,
                            x="đóng góp",
                            y="từ",
                            orientation="h",
                            color="Hướng",
                            color_discrete_map={"Đẩy về tiêu cực": "#DC2626", "Kéo về không tiêu cực": "#059669"},
                            text=plot_top["đóng góp"].map(lambda v: f"{v:+.2f}"),
                        )
                        fig.update_traces(textposition="outside", cliponaxis=False)
                        fig.update_layout(
                            showlegend=True,
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=""),
                            xaxis=dict(
                                title="Mức đóng góp",
                                range=[-max_val if (plot_top["đóng góp"] < 0).any() else -0.1, max_val],
                            ),
                            yaxis_title="",
                        )
                        st.plotly_chart(style_plotly(fig, height=max(240, 34 * len(plot_top) + 60)), **PLOTLY_KW)
                    else:
                        fig, ax = plt.subplots(figsize=(6, 0.38 * len(plot_top) + 1.0))
                        ax.barh(
                            plot_top["từ"],
                            plot_top["đóng góp"],
                            color=["#DC2626" if v > 0 else "#059669" for v in plot_top["đóng góp"]],
                        )
                        ax.axvline(0, color="#64748B", lw=0.8)
                        ax.spines[["top", "right"]].set_visible(False)
                        st.pyplot(fig)
                        plt.close(fig)
                else:
                    st.info("Không tìm thấy từ nào nằm trong từ điển TF-IDF của mô hình.")


# ==============================================================================
# TAB 2: PHÂN LOẠI HÀNG LOẠT (CSV)
# ==============================================================================
with tab2:
    up_col1, up_col2 = st.columns([2.2, 1], gap="medium")
    with up_col1:
        up = st.file_uploader("Tải lên tệp CSV chứa danh sách tweet", type="csv")
    with up_col2:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        use_demo = st.toggle("Dùng tệp mẫu (205 tweet)", value=up is None)

    df = pd.read_csv(up) if up is not None else (read_csv("demo_tweets.csv") if use_demo else None)
    if df is not None and len(df):
        ctrl1, ctrl2 = st.columns([1.4, 2])
        default_idx = list(df.columns).index("text") if "text" in df.columns else 0
        col = ctrl1.selectbox("Cột chứa văn bản tweet", list(df.columns), index=default_idx)
        risk_filter = ctrl2.radio(
            "Lọc danh sách hiển thị",
            ["Bị gắn cờ (≥ ngưỡng)", "Rủi ro cao (≥ 85%)", "Tất cả tweet"],
            horizontal=True,
        )

        df = df[df[col].notna()].copy()
        try:
            with st.spinner(f"Đang phân loại {len(df):,} tweet bằng {model_short}..."):
                df["xac_suat_tieu_cuc"] = predict(df[col], model_key)
        except Exception as e:
            st.error(str(e))
            st.stop()

        df["gan_co"] = df["xac_suat_tieu_cuc"] >= thr
        df["muc_do"] = np.select(
            [df["xac_suat_tieu_cuc"] >= 0.85, df["gan_co"]],
            ["🔴 Rủi ro cao", "🟠 Tiêu cực"],
            default="🟢 An toàn",
        )

        n = len(df)
        k = int(df["gan_co"].sum())
        high_risk = int((df["xac_suat_tieu_cuc"] >= 0.85).sum())

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(kpi_html("Tổng số tweet", f"{n:,}", "Đầu vào hợp lệ", "CSV", "pill-blue"), unsafe_allow_html=True)
        with m2:
            st.markdown(kpi_html("Tweet tiêu cực / gắn cờ", f"{k:,}", f"Ngưỡng ≥ {thr:.3f}", f"{k/n:.1%}" if n else "0%", "pill-red"), unsafe_allow_html=True)
        with m3:
            st.markdown(kpi_html("Mức rủi ro cao (≥ 85%)", f"{high_risk:,}", "Ưu tiên kiểm duyệt trước", f"{high_risk/n:.1%}" if n else "0%", "pill-amber"), unsafe_allow_html=True)

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        left, right = st.columns([1.05, 1.25], gap="medium")
        with left:
            with st.container(border=True):
                st.markdown("<div class='ui-card-title'>Phân bố xác suất tiêu cực</div>", unsafe_allow_html=True)
                if HAS_PLOTLY:
                    fig = px.histogram(
                        df,
                        x="xac_suat_tieu_cuc",
                        nbins=24,
                        color="gan_co",
                        color_discrete_map={True: "#DC2626", False: "#94A3B8"},
                        labels={"xac_suat_tieu_cuc": "Xác suất tiêu cực", "gan_co": "Bị gắn cờ"},
                    )
                    fig.add_vline(x=thr, line_dash="dash", line_color="#0F172A", line_width=2, annotation_text=f"Ngưỡng {thr:.2f}")
                    fig.update_layout(yaxis_title="Số tweet", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
                    st.plotly_chart(style_plotly(fig, height=300), **PLOTLY_KW)
                else:
                    fig, ax = plt.subplots(figsize=(5.5, 3.1))
                    ax.hist(df["xac_suat_tieu_cuc"], bins=20, color="#60A5FA", edgecolor="white")
                    ax.axvline(thr, color="#DC2626", ls="--", lw=1.8, label=f"Ngưỡng {thr:.2f}")
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)

        with right:
            with st.container(border=True):
                st.markdown("<div class='ui-card-title'>Từ khóa nổi bật trong nhóm tiêu cực</div>", unsafe_allow_html=True)
                if k > 0:
                    try:
                        from wordcloud import WordCloud
                        wc_text = " ".join(df.loc[df["gan_co"], col].map(clean_text))
                        wc = WordCloud(
                            width=760,
                            height=320,
                            background_color="#FFFFFF",
                            colormap="Reds",
                            max_words=60,
                            collocations=False,
                        ).generate(wc_text)
                        fig, ax = plt.subplots(figsize=(7.2, 3.05))
                        ax.imshow(wc, interpolation="bilinear")
                        ax.axis("off")
                        st.pyplot(fig)
                        plt.close(fig)
                    except Exception:
                        st.info("Không thể tạo Word Cloud trên tập từ hiện tại.")
                else:
                    st.success("Không có tweet nào vượt ngưỡng gắn cờ.")

        if risk_filter == "Bị gắn cờ (≥ ngưỡng)":
            view_df = df[df["gan_co"]]
        elif risk_filter == "Rủi ro cao (≥ 85%)":
            view_df = df[df["xac_suat_tieu_cuc"] >= 0.85]
        else:
            view_df = df

        view_df = view_df.sort_values("xac_suat_tieu_cuc", ascending=False)[[col, "xac_suat_tieu_cuc", "muc_do"]].copy()
        view_df["xac_suat_pct"] = (view_df["xac_suat_tieu_cuc"] * 100.0).round(1)
        view_display = view_df[[col, "xac_suat_pct", "muc_do"]]

        h_left, h_right = st.columns([2.5, 1])
        h_left.markdown(f"<div class='ui-card-title'>Kết quả phân loại chi tiết ({len(view_display):,} dòng)</div>", unsafe_allow_html=True)
        h_right.download_button(
            "⬇️ Tải kết quả (.CSV)",
            df.to_csv(index=False).encode("utf-8-sig"),
            "ket_qua_phan_loai.csv",
            "text/csv",
            **DL_KW,
        )

        st.dataframe(
            view_display,
            hide_index=True,
            column_config={
                col: st.column_config.TextColumn("Nội dung tweet", width="large"),
                "xac_suat_pct": st.column_config.ProgressColumn(
                    "Xác suất tiêu cực",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "muc_do": st.column_config.TextColumn("Phân loại", width="small"),
            },
            **DF_KW,
        )
    else:
        st.info("Hãy tải tệp CSV hoặc bật chế độ tệp mẫu để bắt đầu phân loại.")