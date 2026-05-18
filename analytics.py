"""
EcoSort AI — TerraCycle Vision
Analytics: City-level waste stream simulation, KPIs, and Plotly visualizations
"""

import random
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from config import CITY_ZONES, WASTE_CATEGORIES, WASTE_STREAM_WEIGHTS

# ── Colour Palette ────────────────────────────────────────────────────────────

CATEGORY_COLORS = {k: v["bin_color"] for k, v in WASTE_CATEGORIES.items()}


def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """Convert a 6-digit hex color to an rgba() string Plotly accepts."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#C8D6B9", family="monospace"),
    title_font=dict(color="#7FE08A", size=15, family="monospace"),
    margin=dict(t=50, b=30, l=30, r=30),
)


# ── Data Generation ───────────────────────────────────────────────────────────

def generate_daily_series(days: int = 30, seed: int = 42) -> pd.DataFrame:
    """Simulate 30-day waste volume (tonnes) per category per day."""
    rng = np.random.default_rng(seed)
    dates = [datetime.today() - timedelta(days=i) for i in range(days - 1, -1, -1)]
    rows = []
    for date in dates:
        weekday_factor = 0.8 if date.weekday() >= 5 else 1.0
        for cat, weight in WASTE_STREAM_WEIGHTS.items():
            volume = weight * 1200 * weekday_factor * (1 + rng.normal(0, 0.12))
            rows.append({"date": date, "category": cat, "volume_tonnes": max(volume, 0)})
    return pd.DataFrame(rows)


def generate_zone_snapshot(seed: int = 7) -> pd.DataFrame:
    """Simulate per-zone recycling compliance this week."""
    rng = np.random.default_rng(seed)
    rows = []
    for zone in CITY_ZONES:
        recycling_rate = rng.uniform(0.45, 0.92)
        contamination  = rng.uniform(0.03, 0.18)
        volume         = rng.uniform(80, 350)
        rows.append({
            "zone": zone,
            "recycling_rate": recycling_rate,
            "contamination_rate": contamination,
            "volume_tonnes": volume,
        })
    return pd.DataFrame(rows)


def session_log_entry(result: dict) -> dict:
    """Convert a classifier result to a session log row."""
    return {
        "time": datetime.now().strftime("%H:%M:%S"),
        "category": result["waste_category"],
        "confidence": f"{result['confidence']:.1%}",
        "recyclable": "✅" if result["recyclable"] else "❌",
        "co2_saved_kg": result["co2_saved"],
        "label": result["imagenet_label"],
    }


# ── KPI Cards ─────────────────────────────────────────────────────────────────

def compute_kpis(daily_df: pd.DataFrame) -> dict:
    today = daily_df[daily_df["date"] == daily_df["date"].max()]
    total_today = today["volume_tonnes"].sum()
    recyclable_cats = [k for k, v in WASTE_CATEGORIES.items() if v["recyclable"]]
    recyclable_today = today[today["category"].isin(recyclable_cats)]["volume_tonnes"].sum()
    diversion_rate = recyclable_today / total_today if total_today > 0 else 0

    weekly = daily_df[daily_df["date"] >= daily_df["date"].max() - timedelta(days=7)]
    co2_saved = sum(
        weekly[weekly["category"] == cat]["volume_tonnes"].sum() * WASTE_CATEGORIES[cat]["co2_saved_kg"] * 1000
        for cat in recyclable_cats
    )
    return {
        "total_today_tonnes": round(total_today, 1),
        "diversion_rate": round(diversion_rate * 100, 1),
        "co2_saved_tonnes_week": round(co2_saved / 1000, 1),
        "active_zones": len(CITY_ZONES),
    }


# ── Charts ────────────────────────────────────────────────────────────────────

def chart_waste_trend(daily_df: pd.DataFrame) -> go.Figure:
    """Stacked area chart — 30-day waste stream trends."""
    pivot = daily_df.pivot_table(index="date", columns="category",
                                 values="volume_tonnes", aggfunc="sum").fillna(0)
    fig = go.Figure()
    for cat in WASTE_CATEGORIES:
        if cat in pivot.columns:
            fig.add_trace(go.Scatter(
                x=pivot.index, y=pivot[cat],
                name=cat,
                mode="lines",
                stackgroup="one",
                fillcolor=hex_to_rgba(CATEGORY_COLORS[cat], 0.8),
                line=dict(color=CATEGORY_COLORS[cat], width=1),
            ))
    fig.update_layout(
        **DARK_LAYOUT,
        title="30-Day Waste Stream Volume (tonnes/day)",
        xaxis=dict(showgrid=False, title=""),
        yaxis=dict(showgrid=True, gridcolor="#1E2D1A", title="Tonnes"),
        legend=dict(orientation="h", y=-0.2, font=dict(size=10)),
        hovermode="x unified",
    )
    return fig


def chart_category_donut(daily_df: pd.DataFrame) -> go.Figure:
    """Donut chart — today's category breakdown."""
    today = daily_df[daily_df["date"] == daily_df["date"].max()]
    fig = go.Figure(go.Pie(
        labels=today["category"],
        values=today["volume_tonnes"].round(1),
        hole=0.55,
        marker=dict(colors=[CATEGORY_COLORS[c] for c in today["category"]],
                    line=dict(color="#0A120A", width=2)),
        textfont=dict(size=11, color="#C8D6B9"),
        hovertemplate="%{label}: %{value}t<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(
        **DARK_LAYOUT,
        title="Today's Waste Distribution",
        showlegend=True,
        legend=dict(orientation="v", x=1.0, y=0.5, font=dict(size=10)),
        annotations=[dict(text="Waste<br>Mix", x=0.5, y=0.5,
                          font=dict(size=12, color="#7FE08A"), showarrow=False)],
    )
    return fig


def chart_zone_heatmap(zone_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar — recycling rate per zone."""
    zone_df_sorted = zone_df.sort_values("recycling_rate")
    colors = [
        "#EF4444" if r < 0.55 else "#F59E0B" if r < 0.70 else "#10B981"
        for r in zone_df_sorted["recycling_rate"]
    ]
    fig = go.Figure(go.Bar(
        x=zone_df_sorted["recycling_rate"] * 100,
        y=zone_df_sorted["zone"],
        orientation="h",
        marker_color=colors,
        text=[f"{r:.1%}" for r in zone_df_sorted["recycling_rate"]],
        textposition="outside",
        textfont=dict(color="#C8D6B9", size=11),
        hovertemplate="%{y}: %{x:.1f}% recycling<extra></extra>",
    ))
    fig.add_vline(x=70, line_dash="dash", line_color="#7FE08A",
                  annotation_text="Target 70%", annotation_font_color="#7FE08A")
    fig.update_layout(
        **DARK_LAYOUT,
        title="Recycling Compliance by City Zone",
        xaxis=dict(range=[0, 105], showgrid=True, gridcolor="#1E2D1A",
                   title="Recycling Rate (%)"),
        yaxis=dict(showgrid=False),
    )
    return fig


def chart_contamination_scatter(zone_df: pd.DataFrame) -> go.Figure:
    """Scatter — volume vs contamination rate coloured by recycling performance."""
    fig = px.scatter(
        zone_df,
        x="volume_tonnes",
        y="contamination_rate",
        size="volume_tonnes",
        color="recycling_rate",
        color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
        hover_name="zone",
        labels={
            "volume_tonnes": "Volume (tonnes)",
            "contamination_rate": "Contamination Rate",
            "recycling_rate": "Recycling Rate",
        },
        size_max=30,
    )
    fig.update_layout(
        **DARK_LAYOUT,
        title="Zone Volume vs. Contamination Rate",
        xaxis=dict(showgrid=True, gridcolor="#1E2D1A"),
        yaxis=dict(showgrid=True, gridcolor="#1E2D1A",
                   tickformat=".0%"),
    )
    fig.update_coloraxes(colorbar_title="Recycling<br>Rate",
                         colorbar_tickformat=".0%")
    return fig


def chart_co2_savings(daily_df: pd.DataFrame) -> go.Figure:
    """Bar chart — estimated CO₂ savings per category this week."""
    weekly = daily_df[daily_df["date"] >= daily_df["date"].max() - timedelta(days=7)]
    savings = []
    for cat, info in WASTE_CATEGORIES.items():
        if info["recyclable"]:
            vol = weekly[weekly["category"] == cat]["volume_tonnes"].sum()
            savings.append({"category": cat, "co2_saved_tonnes": vol * info["co2_saved_kg"]})
    df_sav = pd.DataFrame(savings).sort_values("co2_saved_tonnes", ascending=True)

    fig = go.Figure(go.Bar(
        x=df_sav["co2_saved_tonnes"],
        y=df_sav["category"],
        orientation="h",
        marker_color=[CATEGORY_COLORS[c] for c in df_sav["category"]],
        text=[f"{v:.1f}t" for v in df_sav["co2_saved_tonnes"]],
        textposition="outside",
        textfont=dict(color="#C8D6B9"),
    ))
    fig.update_layout(
        **DARK_LAYOUT,
        title="Estimated CO₂ Saved This Week (tonnes)",
        xaxis=dict(showgrid=True, gridcolor="#1E2D1A", title="CO₂ Saved (t)"),
        yaxis=dict(showgrid=False),
    )
    return fig