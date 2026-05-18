"""
EcoSort AI — TerraCycle Vision
Main Streamlit Application
"""

import io
import time
import random
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from datetime import datetime

from config import APP_CONFIG, WASTE_CATEGORIES
from analytics import (
    generate_daily_series, generate_zone_snapshot, session_log_entry,
    compute_kpis, chart_waste_trend, chart_category_donut,
    chart_zone_heatmap, chart_contamination_scatter, chart_co2_savings,
)

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="EcoSort AI — TerraCycle Vision",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ═══ FONT IMPORTS ═══ */
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

/* ═══ GLOBAL ═══ */
html, body, [data-testid="stAppViewContainer"] {
    background: #060D06 !important;
    color: #C8D6B9;
    font-family: 'Syne', sans-serif;
}
[data-testid="stSidebar"] {
    background: #0A120A !important;
    border-right: 1px solid #1A2E1A;
}
[data-testid="stHeader"] { background: transparent !important; }

/* ═══ TYPOGRAPHY ═══ */
h1, h2, h3, h4 { font-family: 'Syne', sans-serif !important; color: #7FE08A !important; }
.mono { font-family: 'Space Mono', monospace; font-size: 0.82rem; }

/* ═══ HERO BANNER ═══ */
.hero-banner {
    background: linear-gradient(135deg, #071807 0%, #0D2B0D 40%, #07200F 100%);
    border: 1px solid #1E3D1E;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%; left: -20%;
    width: 60%; height: 200%;
    background: radial-gradient(ellipse, rgba(127,224,138,0.07) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #7FE08A;
    letter-spacing: -0.02em;
    line-height: 1.1;
    margin: 0;
}
.hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #5A7A5A;
    margin-top: 0.4rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.hero-badge {
    display: inline-block;
    background: rgba(127,224,138,0.1);
    border: 1px solid #2A4D2A;
    border-radius: 20px;
    padding: 3px 12px;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #7FE08A;
    margin-top: 0.8rem;
    letter-spacing: 0.1em;
}

/* ═══ KPI CARDS ═══ */
.kpi-card {
    background: #0A180A;
    border: 1px solid #1A3020;
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.kpi-card:hover { border-color: #3A6B3A; }
.kpi-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #7FE08A, transparent);
}
.kpi-value {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #7FE08A;
    line-height: 1;
}
.kpi-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #5A7A5A;
    margin-top: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.kpi-delta {
    font-size: 0.72rem;
    color: #3CB954;
    margin-top: 0.2rem;
}

/* ═══ RESULT CARD ═══ */
.result-card {
    background: linear-gradient(145deg, #091509, #0D2010);
    border: 1px solid #1E4028;
    border-radius: 14px;
    padding: 1.8rem;
    margin: 1rem 0;
}
.result-category {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    color: #7FE08A;
    margin-bottom: 0.2rem;
}
.result-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #5A7A5A;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.result-pill {
    display: inline-block;
    border-radius: 20px;
    padding: 4px 14px;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    margin: 0.3rem 0.2rem 0 0;
}
.pill-recycle {
    background: rgba(16,185,129,0.15);
    border: 1px solid #10B981;
    color: #10B981;
}
.pill-general {
    background: rgba(239,68,68,0.15);
    border: 1px solid #EF4444;
    color: #EF4444;
}
.disposal-box {
    background: #050E05;
    border-left: 3px solid #7FE08A;
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    margin-top: 1rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: #9AB89A;
    line-height: 1.6;
}

/* ═══ CONFIDENCE BAR ═══ */
.conf-bar-wrap { margin: 1rem 0 0.4rem; }
.conf-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    color: #5A7A5A;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 4px;
}
.conf-bar-bg {
    background: #0D1A0D;
    border-radius: 4px;
    height: 8px;
    overflow: hidden;
    border: 1px solid #1A2D1A;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #2A6B35, #7FE08A);
    transition: width 0.6s ease;
}

/* ═══ TOP-5 TABLE ═══ */
.top5-row {
    display: flex;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #0F1E0F;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: #9AB89A;
}
.top5-label { flex: 1; }
.top5-cat {
    padding: 2px 8px;
    border-radius: 10px;
    font-size: 0.65rem;
    margin: 0 8px;
}
.top5-conf { color: #7FE08A; font-weight: 700; width: 52px; text-align: right; }

/* ═══ SESSION LOG ═══ */
.log-entry {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 7px 10px;
    border-bottom: 1px solid #0D1A0D;
    font-family: 'Space Mono', monospace;
    font-size: 0.70rem;
    color: #7A9A7A;
}
.log-entry:hover { background: #0D180D; }

/* ═══ SECTION DIVIDER ═══ */
.section-header {
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    color: #3A6B3A;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    padding: 1.2rem 0 0.5rem;
    border-top: 1px solid #0F1E0F;
    margin-top: 1rem;
}

/* ═══ STREAMLIT OVERRIDES ═══ */
.stButton>button {
    background: linear-gradient(135deg, #1A4020, #2A6035) !important;
    border: 1px solid #3A7045 !important;
    color: #7FE08A !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.78rem !important;
    border-radius: 8px !important;
    letter-spacing: 0.05em;
    transition: all 0.2s !important;
}
.stButton>button:hover {
    border-color: #7FE08A !important;
    box-shadow: 0 0 20px rgba(127,224,138,0.15) !important;
}
[data-testid="stFileUploader"] {
    border: 1px dashed #2A4D2A !important;
    border-radius: 10px !important;
    background: #060D06 !important;
}
.stMetric { background: transparent !important; }
.stProgress > div > div { background: #7FE08A !important; }
.stSelectbox select, .stSelectbox div { color: #C8D6B9 !important; }
.stTabs [data-baseweb="tab"] { font-family: 'Space Mono', monospace !important; font-size: 0.75rem !important; }
.stTabs [aria-selected="true"] { color: #7FE08A !important; }

/* ═══ SIDEBAR ═══ */
.sidebar-logo {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 800;
    color: #7FE08A;
    padding: 0.5rem 0 1rem;
    border-bottom: 1px solid #1A2E1A;
    margin-bottom: 1rem;
}
.sidebar-stat {
    font-family: 'Space Mono', monospace;
    font-size: 0.70rem;
    color: #5A7A5A;
    padding: 4px 0;
}
.sidebar-stat span { color: #7FE08A; float: right; }

/* ═══ SCROLLBAR ═══ */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: #060D06; }
::-webkit-scrollbar-thumb { background: #1A3020; border-radius: 2px; }
</style>
""", unsafe_allow_html=True)


# ── State Init ────────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "session_log": [],
        "total_classified": 0,
        "recyclable_count": 0,
        "co2_total": 0.0,
        "last_result": None,
        "demo_mode": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Pre-load analytics data ───────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_analytics():
    daily_df = generate_daily_series(days=30)
    zone_df  = generate_zone_snapshot()
    kpis     = compute_kpis(daily_df)
    return daily_df, zone_df, kpis

daily_df, zone_df, kpis = load_analytics()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div class='sidebar-logo'>
        ♻ EcoSort AI<br>
        <span style='font-size:0.6rem;color:#3A6B3A;letter-spacing:0.12em;font-family:Space Mono,monospace'>
        TERRACYCLE VISION v2.1
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Navigation**")
    page = st.radio("", ["🔬 Classify Waste", "📊 City Dashboard", "🗺️ Zone Intelligence", "📋 Session Log"],
                    label_visibility="collapsed")
    st.markdown("---")

    # Session stats
    st.markdown("**This Session**")
    st.markdown(f"""
    <div class='sidebar-stat'>Items Classified <span>{st.session_state.total_classified}</span></div>
    <div class='sidebar-stat'>Recyclable Items <span>{st.session_state.recyclable_count}</span></div>
    <div class='sidebar-stat'>CO₂ Offset (kg) <span>{st.session_state.co2_total:.2f}</span></div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Model info
    st.markdown("**Model**")
    st.markdown("""
    <div class='sidebar-stat'>Architecture <span>EfficientNetV2B0</span></div>
    <div class='sidebar-stat'>Backbone <span>ImageNet</span></div>
    <div class='sidebar-stat'>Categories <span>8</span></div>
    <div class='sidebar-stat'>Input <span>224×224</span></div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    demo_mode = st.toggle("⚡ Demo Mode (fast mock)", value=st.session_state.demo_mode)
    st.session_state.demo_mode = demo_mode
    st.caption("Demo mode returns mock predictions without loading the full TF model.")


# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class='hero-banner'>
    <div class='hero-title'>♻ EcoSort AI — TerraCycle Vision</div>
    <div class='hero-sub'>Intelligent Waste Stream Classification & Urban Resource Optimization</div>
    <div class='hero-badge'>🌍 Smart City Alpha &nbsp;|&nbsp; Live System &nbsp;|&nbsp; EfficientNetV2B0</div>
</div>
""", unsafe_allow_html=True)

# KPI row
k1, k2, k3, k4 = st.columns(4)
for col, label, value, delta in [
    (k1, "Today's Total (t)", f"{kpis['total_today_tonnes']}", "↑ 3.2% vs avg"),
    (k2, "Diversion Rate",    f"{kpis['diversion_rate']}%",   "↑ 1.4 pts"),
    (k3, "CO₂ Saved /Week",  f"{kpis['co2_saved_tonnes_week']}t", "≈ 420 trees"),
    (k4, "Active Zones",      f"{kpis['active_zones']}",      "All sensors online"),
]:
    col.markdown(f"""
    <div class='kpi-card'>
        <div class='kpi-value'>{value}</div>
        <div class='kpi-label'>{label}</div>
        <div class='kpi-delta'>{delta}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CLASSIFY WASTE
# ══════════════════════════════════════════════════════════════════════════════

def _mock_predict(pil_image):
    """Return a random realistic result for demo/testing."""
    cat = random.choice(list(WASTE_CATEGORIES.keys()))
    info = WASTE_CATEGORIES[cat]
    conf = random.uniform(0.55, 0.97)
    return {
        "waste_category": cat,
        "confidence": conf,
        "recyclable": info["recyclable"],
        "imagenet_label": random.choice(info["examples"]),
        "imagenet_conf": conf,
        "top5": [
            {"imagenet_label": random.choice(info["examples"]),
             "confidence": conf - i*0.08,
             "waste_category": random.choice(list(WASTE_CATEGORIES.keys()))}
            for i in range(5)
        ],
        "disposal_tip": info["disposal"],
        "co2_saved": info["co2_saved_kg"],
        "category_info": info,
    }


def _render_confidence_bar(conf: float, label: str = "Model Confidence"):
    width = int(conf * 100)
    color = "#10B981" if conf > 0.7 else "#F59E0B" if conf > 0.45 else "#EF4444"
    st.markdown(f"""
    <div class='conf-bar-wrap'>
        <div class='conf-label'>{label} — {conf:.1%}</div>
        <div class='conf-bar-bg'>
            <div class='conf-bar-fill' style='width:{width}%;background:linear-gradient(90deg,#1A4028,{color})'></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _render_result(result: dict):
    cat  = result["waste_category"]
    info = result["category_info"]
    pill_cls = "pill-recycle" if result["recyclable"] else "pill-general"
    pill_txt = "✓ RECYCLABLE" if result["recyclable"] else "✗ NON-RECYCLABLE"
    co2_txt  = f"+{info['co2_saved_kg']} kg CO₂ offset" if info["co2_saved_kg"] else ""

    st.markdown(f"""
    <div class='result-card'>
        <div class='result-label'>DETECTED WASTE CATEGORY</div>
        <div class='result-category'>{info['icon']} {cat}</div>
        <span class='result-pill {pill_cls}'>{pill_txt}</span>
        {'<span class="result-pill pill-recycle">' + co2_txt + '</span>' if co2_txt else ''}
        <div class='disposal-box'>
            💡 <b>Disposal Guide:</b><br>{info['disposal']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    _render_confidence_bar(result["confidence"])

    # Top-5 predictions
    st.markdown("<div class='section-header'>Top-5 ImageNet Predictions</div>", unsafe_allow_html=True)
    for item in result["top5"]:
        cat_color = WASTE_CATEGORIES.get(item["waste_category"], {}).get("bin_color", "#374151")
        bar_w = int(item["confidence"] * 100)
        st.markdown(f"""
        <div class='top5-row'>
            <span class='top5-label'>{item['imagenet_label']}</span>
            <span class='top5-cat' style='background:{cat_color}22;border:1px solid {cat_color};color:{cat_color}'>
                {item['waste_category']}
            </span>
            <span class='top5-conf'>{item['confidence']:.1%}</span>
        </div>
        """, unsafe_allow_html=True)


if page == "🔬 Classify Waste":
    c_left, c_right = st.columns([1.1, 1], gap="large")

    with c_left:
        st.markdown("#### Upload Waste Image")
        uploaded = st.file_uploader(
            "Drag & drop or click to browse",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
        )

        # Example images row
        st.markdown("<div class='section-header'>Quick Test — Sample Images</div>", unsafe_allow_html=True)
        demo_cols = st.columns(4)
        demo_labels = ["🥤 Plastic", "📰 Paper", "🍌 Organic", "🔌 E-Waste"]
        for dc, dl in zip(demo_cols, demo_labels):
            dc.button(dl, use_container_width=True, key=f"demo_{dl}")

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption="Uploaded Image", use_container_width=True)

            if st.button("🔍  Analyse Waste Stream", use_container_width=True):
                with st.spinner("Running TerraCycle Vision pipeline…"):
                    if st.session_state.demo_mode:
                        time.sleep(0.8)
                        result = _mock_predict(img)
                    else:
                        try:
                            from classifier import predict
                            result = predict(img)
                        except Exception as e:
                            st.error(f"Model error: {e}. Switch to Demo Mode in the sidebar.")
                            result = None

                if result:
                    st.session_state.last_result = result
                    st.session_state.total_classified += 1
                    if result["recyclable"]:
                        st.session_state.recyclable_count += 1
                    st.session_state.co2_total += result["co2_saved"]
                    st.session_state.session_log.insert(0, session_log_entry(result))
                    st.balloons()

    with c_right:
        if st.session_state.last_result:
            _render_result(st.session_state.last_result)
        else:
            st.markdown("""
            <div style='
                border: 1px dashed #1A3020;
                border-radius: 14px;
                padding: 3rem 2rem;
                text-align: center;
                color: #2A4D2A;
                font-family: Space Mono, monospace;
                font-size: 0.78rem;
                margin-top: 2rem;
            '>
                <div style='font-size:2.5rem;margin-bottom:1rem'>♻️</div>
                Upload an image and click <strong style='color:#3A6B3A'>Analyse Waste Stream</strong><br>
                to receive AI-driven classification,<br>
                recycling guidance, and CO₂ impact data.
            </div>
            """, unsafe_allow_html=True)

        # Waste category legend
        st.markdown("<div class='section-header'>Waste Category Reference</div>", unsafe_allow_html=True)
        cols = st.columns(2)
        for i, (cat, info) in enumerate(WASTE_CATEGORIES.items()):
            with cols[i % 2]:
                recyclable_txt = "Recyclable" if info["recyclable"] else "Non-recyclable"
                st.markdown(f"""
                <div style='
                    display:flex; align-items:center; gap:8px;
                    padding:5px 8px; border-radius:6px; margin-bottom:4px;
                    border:1px solid {info["bin_color"]}33;
                    background:{info["bin_color"]}0D;
                    font-family:Space Mono,monospace; font-size:0.68rem;
                '>
                    <span style='font-size:1rem'>{info['icon']}</span>
                    <span style='flex:1;color:#C8D6B9'>{cat}</span>
                    <span style='color:{info["bin_color"]};font-size:0.62rem'>{recyclable_txt}</span>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: CITY DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 City Dashboard":
    st.markdown("#### 📊 City-Wide Waste Analytics Dashboard")
    st.caption(f"Smart City Alpha — Last 30 days &nbsp;|&nbsp; Updated: {datetime.now().strftime('%d %b %Y, %H:%M')}")

    tab1, tab2, tab3 = st.tabs(["📈 Volume Trends", "🍩 Stream Mix", "🌱 CO₂ Impact"])

    with tab1:
        st.plotly_chart(chart_waste_trend(daily_df), use_container_width=True)
        st.info("Stacked area shows daily waste tonnage per stream over 30 days. "
                "Weekends show natural dips in commercial/industrial output.")

    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(chart_category_donut(daily_df), use_container_width=True)
        with col_b:
            today = daily_df[daily_df["date"] == daily_df["date"].max()]
            total = today["volume_tonnes"].sum()
            for _, row in today.sort_values("volume_tonnes", ascending=False).iterrows():
                cat  = row["category"]
                pct  = row["volume_tonnes"] / total
                info = WASTE_CATEGORIES[cat]
                st.markdown(f"""
                <div style='display:flex;align-items:center;gap:10px;
                            padding:6px 0;border-bottom:1px solid #0F1E0F;
                            font-family:Space Mono,monospace;font-size:0.72rem'>
                    <span style='font-size:1.1rem'>{info['icon']}</span>
                    <span style='flex:1;color:#C8D6B9'>{cat}</span>
                    <span style='color:{info["bin_color"]};font-weight:700'>{row['volume_tonnes']:.1f} t</span>
                    <span style='color:#3A6B3A;width:42px;text-align:right'>{pct:.1%}</span>
                </div>
                """, unsafe_allow_html=True)

    with tab3:
        st.plotly_chart(chart_co2_savings(daily_df), use_container_width=True)
        total_co2 = sum(
            daily_df[daily_df["category"] == cat]["volume_tonnes"].sum()
            * WASTE_CATEGORIES[cat]["co2_saved_kg"]
            for cat in WASTE_CATEGORIES if WASTE_CATEGORIES[cat]["recyclable"]
        )
        st.markdown(f"""
        <div class='result-card' style='text-align:center;padding:1.2rem'>
            <div class='result-label'>TOTAL CO₂ SAVINGS — 30 DAYS</div>
            <div class='result-category' style='font-size:2.4rem'>{total_co2/1000:.1f}t</div>
            <div style='color:#5A7A5A;font-family:Space Mono,monospace;font-size:0.72rem'>
                Equivalent to planting ≈ {int(total_co2/21)} trees &nbsp;|&nbsp; 
                Offsetting ≈ {int(total_co2/120)} car trips around the city
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ZONE INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🗺️ Zone Intelligence":
    st.markdown("#### 🗺️ Zone Intelligence — Recycling Compliance & Contamination")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_zone_heatmap(zone_df), use_container_width=True)
    with col2:
        st.plotly_chart(chart_contamination_scatter(zone_df), use_container_width=True)

    st.markdown("<div class='section-header'>Zone Performance Detail</div>", unsafe_allow_html=True)
    display_df = zone_df.copy()
    display_df["recycling_rate"] = (display_df["recycling_rate"] * 100).round(1).astype(str) + "%"
    display_df["contamination_rate"] = (display_df["contamination_rate"] * 100).round(1).astype(str) + "%"
    display_df["volume_tonnes"] = display_df["volume_tonnes"].round(1)
    display_df.columns = ["Zone", "Recycling Rate", "Contamination Rate", "Volume (t)"]
    st.dataframe(display_df.set_index("Zone"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SESSION LOG
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📋 Session Log":
    st.markdown("#### 📋 Classification Session Log")

    if not st.session_state.session_log:
        st.info("No items classified yet. Go to **Classify Waste** and analyse an image.")
    else:
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Items Classified", st.session_state.total_classified)
        col_b.metric("Recyclable", f"{st.session_state.recyclable_count} / {st.session_state.total_classified}")
        col_c.metric("CO₂ Offset", f"{st.session_state.co2_total:.2f} kg")

        st.markdown("<div class='section-header'>Log Entries (newest first)</div>", unsafe_allow_html=True)
        for entry in st.session_state.session_log:
            cat   = entry["category"]
            color = WASTE_CATEGORIES[cat]["bin_color"]
            icon  = WASTE_CATEGORIES[cat]["icon"]
            st.markdown(f"""
            <div class='log-entry'>
                <span style='color:#3A6B3A'>{entry['time']}</span>
                <span style='font-size:1rem'>{icon}</span>
                <span style='color:{color};flex:1'>{cat}</span>
                <span style='color:#5A7A5A'>{entry['label']}</span>
                <span style='color:#7FE08A;width:55px;text-align:right'>{entry['confidence']}</span>
                <span>{entry['recyclable']}</span>
                <span style='color:#3CB954;width:65px;text-align:right'>{entry['co2_saved_kg']} kg</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")
        if st.button("🗑  Clear Session Log"):
            st.session_state.session_log = []
            st.session_state.total_classified = 0
            st.session_state.recyclable_count = 0
            st.session_state.co2_total = 0.0
            st.session_state.last_result = None
            st.rerun()

        # Export
        log_df = pd.DataFrame(st.session_state.session_log)
        csv = log_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇  Export Log as CSV", csv, "ecosort_session.csv", "text/csv")


# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown("""
<div style='
    margin-top: 3rem;
    padding: 1.2rem 0;
    border-top: 1px solid #0F1E0F;
    text-align: center;
    font-family: Space Mono, monospace;
    font-size: 0.62rem;
    color: #2A4D2A;
    letter-spacing: 0.08em;
'>
    EcoSort AI — TerraCycle Vision &nbsp;|&nbsp; v2.1.0 &nbsp;|&nbsp;
    Powered by EfficientNetV2 &amp; Streamlit &nbsp;|&nbsp;
    Building Sustainable Smart Cities ♻
</div>
""", unsafe_allow_html=True)
