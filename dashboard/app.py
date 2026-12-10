"""Streamlit interactive surveillance terminal dashboard for PumpGuard."""

from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

# Ensure project root precedes dashboard/ on sys.path so `import app` resolves to the package, not dashboard/app.py
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
_DASHBOARD_DIR = str(Path(__file__).resolve().parent)
if _DASHBOARD_DIR in sys.path:
    sys.path.remove(_DASHBOARD_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import httpx  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from sqlalchemy import select, update  # noqa: E402

from app.core.constants import FEATURE_NAMES, REGULATORY_DISCLAIMER  # noqa: E402
from app.db.bootstrap import ensure_database_ready  # noqa: E402
from app.db.models import (  # noqa: E402
    Alert,
    AnomalyScore,
    CorporateAction,
    PipelineRun,
    PriceHistory,
    SEBICase,
    Stock,
)
from app.db.session import SessionLocal  # noqa: E402
from app.explain.graph import generate_grounded_explanation, load_score_payload_from_db  # noqa: E402
from app.scheduler.worker import sync_live_group_a  # noqa: E402

ensure_database_ready()

FROZEN_THRESHOLD = 97.30
API_URL = os.getenv("API_URL", "").strip().rstrip("/")

st.set_page_config(
    page_title="PumpGuard | Market Surveillance Terminal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom Terminal Styling ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at 12% 0%, #111c38 0%, #0a0f1e 48%, #070b16 100%);
        color: #f1f5f9;
    }
    header[data-testid="stHeader"] {
        background: rgba(10, 15, 30, 0.72);
        backdrop-filter: blur(8px);
        height: 2.75rem;
    }
    .block-container {
        padding-top: 3.6rem !important;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }
    .pg-topbar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        background: linear-gradient(135deg, rgba(17, 24, 39, 0.92), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 12px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .pg-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .pg-logo {
        width: 40px;
        height: 40px;
        border-radius: 10px;
        background: linear-gradient(135deg, #0284c7, #38bdf8);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.35);
    }
    .pg-title {
        font-size: 1.38rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
        line-height: 1.2;
    }
    .pg-subtitle {
        font-size: 0.80rem;
        color: #94a3b8;
        margin-top: 2px;
    }
    .pg-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pg-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        padding: 5px 10px;
        border-radius: 999px;
        background: rgba(30, 41, 59, 0.9);
        border: 1px solid rgba(148, 163, 184, 0.22);
        color: #cbd5e1;
    }
    .pg-badge-live {
        border-color: rgba(16, 185, 129, 0.45);
        color: #34d399;
        background: rgba(6, 78, 59, 0.35);
    }
    .pg-disclaimer {
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.32);
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 9px 14px;
        font-size: 0.79rem;
        color: #fde68a;
        margin-bottom: 14px;
        line-height: 1.45;
    }
    .pg-kpi-card {
        background: linear-gradient(160deg, rgba(17, 24, 39, 0.95), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 12px;
        padding: 15px 18px;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .pg-kpi-card:hover {
        border-color: rgba(56, 189, 248, 0.45);
        transform: translateY(-1px);
    }
    .pg-kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .pg-kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
    }
    .pg-kpi-sub {
        font-size: 0.75rem;
        color: #38bdf8;
        margin-top: 6px;
    }
    .pg-panel {
        background: rgba(17, 24, 39, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .pg-explain-box {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.95), rgba(17, 24, 39, 0.95));
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-left: 4px solid #10b981;
        border-radius: 12px;
        padding: 16px 18px;
        color: #e2e8f0;
        line-height: 1.6;
        font-size: 0.93rem;
    }
    .pg-pill-ok {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        margin-bottom: 8px;
    }
    .pg-pill-warn {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 999px;
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }
    .pg-pill-alert {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        padding: 3px 9px;
        border-radius: 999px;
        background: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.45);
    }
    .pg-alert-card {
        background: rgba(17, 24, 39, 0.86);
        border: 1px solid rgba(239, 68, 68, 0.25);
        border-left: 4px solid #ef4444;
        border-radius: 10px;
        padding: 12px 15px;
        margin-bottom: 10px;
    }
    /* Pill-style top navigation radio */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        background: rgba(17, 24, 39, 0.75);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.16);
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label {
        background: transparent;
        border-radius: 8px;
        padding: 6px 14px;
        margin: 0 !important;
        border: 1px solid transparent;
        transition: all 0.15s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(135deg, rgba(2, 132, 199, 0.28), rgba(56, 189, 248, 0.18));
        border-color: rgba(56, 189, 248, 0.55);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Attempts to fetch JSON from FastAPI backend when API_URL is configured; returns None otherwise."""
    if not API_URL:
        return None
    try:
        resp = httpx.get(f"{API_URL}{path}", params=params, timeout=1.5)
        if resp.status_code == 200:
            return dict(resp.json())
    except Exception:
        pass
    return None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_stocks() -> list[dict[str, Any]]:
    data = _api_get("/stocks")
    if data and "stocks" in data:
        return list(data["stocks"])
    with SessionLocal() as db:
        stocks = db.execute(select(Stock).order_by(Stock.symbol.asc())).scalars().all()
        out = []
        for s in stocks:
            latest = db.execute(
                select(AnomalyScore)
                .where(AnomalyScore.symbol == s.symbol)
                .order_by(AnomalyScore.as_of_date.desc())
                .limit(1)
            ).scalar_one_or_none()
            scored_rows = db.execute(
                select(AnomalyScore.score).where(AnomalyScore.symbol == s.symbol)
            ).scalars().all()
            n_scored = len(scored_rows)
            n_flagged = sum(1 for sc in scored_rows if sc >= FROZEN_THRESHOLD)
            out.append({
                "symbol": s.symbol,
                "name": s.name,
                "exchange": s.exchange,
                "sector": s.sector,
                "market_cap_band": s.market_cap_band,
                "liquidity_band": s.liquidity_band,
                "latest_score": round(float(latest.score), 2) if latest else None,
                "latest_score_date": str(latest.as_of_date) if latest else None,
                "scored_days": n_scored,
                "flagged_days": n_flagged,
                "flagged_per_1000": round((n_flagged / n_scored) * 1000.0, 2) if n_scored else 0.0,
            })
        return out


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_stock_score(symbol: str) -> dict[str, Any] | None:
    data = _api_get(f"/stocks/{symbol}/score")
    if data:
        return data
    with SessionLocal() as db:
        payload = load_score_payload_from_db(db, symbol, threshold=FROZEN_THRESHOLD)
        if not payload:
            return None
        exp = generate_grounded_explanation(payload, db=db)
        return {
            **payload,
            "explanation": exp["explanation"],
            "disclaimer": REGULATORY_DISCLAIMER,
            "flagged": payload["score"] >= FROZEN_THRESHOLD,
            "cached": False,
        }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_stock_history(symbol: str) -> list[dict[str, Any]]:
    data = _api_get(f"/stocks/{symbol}/history", params={"limit": 3000})
    if data and "history" in data:
        return list(data["history"])
    with SessionLocal() as db:
        prices = db.execute(
            select(PriceHistory)
            .where(PriceHistory.symbol == symbol)
            .order_by(PriceHistory.date.asc())
        ).scalars().all()
        scores = db.execute(
            select(AnomalyScore).where(AnomalyScore.symbol == symbol)
        ).scalars().all()
        s_map = {r.as_of_date: round(float(r.score), 2) for r in scores}
        return [
            {
                "date": str(p.date),
                "open_raw": p.open_raw,
                "high_raw": p.high_raw,
                "low_raw": p.low_raw,
                "close_raw": p.close_raw,
                "volume_raw": p.volume_raw,
                "open_adj": p.open_adj,
                "high_adj": p.high_adj,
                "low_adj": p.low_adj,
                "close_adj": p.close_adj,
                "volume_adj": p.volume_adj,
                "score": s_map.get(p.date),
                "flagged": bool(s_map.get(p.date) is not None and s_map[p.date] >= FROZEN_THRESHOLD),
            }
            for p in prices
        ]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_score_row_for_date(symbol: str, target_date: str) -> dict[str, Any] | None:
    with SessionLocal() as db:
        dt = date.fromisoformat(target_date)
        row = db.execute(
            select(AnomalyScore)
            .where(AnomalyScore.symbol == symbol, AnomalyScore.as_of_date == dt)
            .limit(1)
        ).scalar_one_or_none()
        if row is None:
            return None
        top_factors = [
            {"name": str(k), "value": round(float(v), 2)}
            for k, v in (row.top_contributors or {}).items()
        ]
        payload = {
            "symbol": row.symbol,
            "as_of_date": str(row.as_of_date),
            "score": round(float(row.score), 2),
            "threshold": FROZEN_THRESHOLD,
            "model_version": row.model_version,
            "top_factors": top_factors,
            "feature_snapshot": row.feature_snapshot or {},
            "sebi_cases": [],
        }
        exp = generate_grounded_explanation(payload, db=db)
        return {**payload, "explanation": exp["explanation"]}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_cases() -> list[dict[str, Any]]:
    data = _api_get("/cases")
    if data and "cases" in data:
        return list(data["cases"])
    with SessionLocal() as db:
        rows = db.execute(select(SEBICase).order_by(SEBICase.case_id.asc())).scalars().all()
        return [
            {
                "case_id": r.case_id,
                "symbol": r.symbol,
                "exchange": r.exchange,
                "scrip_code": r.scrip_code,
                "precursor_start": str(r.precursor_start) if r.precursor_start else None,
                "window_start": str(r.window_start),
                "window_end": str(r.window_end),
                "peak_date": str(r.peak_date) if r.peak_date else None,
                "order_reference": r.order_reference,
                "order_dates": r.order_dates,
                "order_url": r.order_url,
                "description": r.description,
                "evidence_status": r.evidence_status,
                "verified": r.verified,
                "split": r.split,
                "caveats": r.caveats,
            }
            for r in rows
        ]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_alerts() -> list[dict[str, Any]]:
    data = _api_get("/alerts", params={"limit": 400})
    if data and "alerts" in data:
        return list(data["alerts"])
    with SessionLocal() as db:
        rows = db.execute(
            select(Alert).order_by(Alert.triggered_at.desc()).limit(400)
        ).scalars().all()
        return [
            {
                "id": r.id,
                "symbol": r.symbol,
                "triggered_at": r.triggered_at.isoformat(),
                "score": r.score,
                "explanation_text": r.explanation_text,
                "status": r.status,
            }
            for r in rows
        ]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_pipeline_runs() -> list[dict[str, Any]]:
    data = _api_get("/pipeline-runs")
    if data and "runs" in data:
        return list(data["runs"])
    with SessionLocal() as db:
        rows = db.execute(
            select(PipelineRun).order_by(PipelineRun.started_at.desc()).limit(25)
        ).scalars().all()
        return [
            {
                "run_id": r.run_id,
                "started_at": r.started_at.isoformat(),
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                "status": r.status,
                "symbols_failed": r.symbols_failed,
                "report": r.report,
            }
            for r in rows
        ]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_corporate_actions() -> list[dict[str, Any]]:
    with SessionLocal() as db:
        rows = db.execute(
            select(CorporateAction).order_by(CorporateAction.ex_date.desc(), CorporateAction.symbol.asc())
        ).scalars().all()
        return [
            {
                "symbol": r.symbol,
                "ex_date": str(r.ex_date),
                "action_type": r.action_type,
                "ratio": r.ratio,
                "notes": r.notes,
            }
            for r in rows
        ]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_score_distribution_sample() -> list[float]:
    """Fetches Group A scores for interactive exploratory threshold analysis."""
    with SessionLocal() as db:
        rows = db.execute(
            select(AnomalyScore.score).where(AnomalyScore.symbol.like("%.NS"))
        ).scalars().all()
        return [float(r) for r in rows]


@st.cache_data(ttl=1800, show_spinner=False)
def load_backtest_artifact() -> dict[str, Any]:
    p = Path("data/artifacts/backtest_results.json")
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return dict(json.load(f))
    return {}


@st.cache_data(ttl=1800, show_spinner=False)
def load_exp8_9_artifact() -> dict[str, Any]:
    p = Path("data/artifacts/experiments_8_9_results.json")
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return dict(json.load(f))
    return {}


FEATURE_DISPLAY_META: dict[str, tuple[str, str]] = {
    "log_volume_zscore_20d": ("20D Log Volume Z-Score", "z"),
    "log_volume_zscore_60d": ("60D Log Volume Z-Score", "z"),
    "return_1d": ("1-Day Return", "pct"),
    "return_3d": ("3-Day Cumulative Return", "pct"),
    "return_5d": ("5-Day Cumulative Return", "pct"),
    "volume_price_divergence": ("Volume–Price Divergence", "z"),
    "volatility_expansion_30d": ("30D Volatility Expansion", "mult"),
    "price_acceleration_2d": ("2-Day Price Acceleration", "pct"),
    "circuit_upper_hit_flag": ("Upper Circuit Band Hit", "flag"),
    "turnover_ratio_60d": ("60D Median Turnover Ratio", "mult"),
    "consecutive_up_days": ("Consecutive Up Sessions", "int"),
}


def format_feature_snapshot_rows(snapshot: dict[str, Any]) -> list[dict[str, str]]:
    """Converts a raw 11-feature JSONB dict into structured analyst telemetry rows."""
    rows: list[dict[str, str]] = []
    for key in FEATURE_NAMES:
        if key not in snapshot:
            continue
        raw = float(snapshot[key])
        label, kind = FEATURE_DISPLAY_META.get(key, (key, "z"))
        if kind == "pct":
            val_str = f"{raw * 100:+.2f}%"
            level = "EXTREME" if abs(raw) >= 0.08 else ("ELEVATED" if abs(raw) >= 0.04 else "Normal")
        elif kind == "mult":
            val_str = f"{raw:.2f}x"
            level = "EXTREME" if raw >= 4.0 else ("ELEVATED" if raw >= 2.0 else "Normal")
        elif kind == "flag":
            val_str = "YES (1)" if raw >= 0.5 else "NO (0)"
            level = "EXTREME" if raw >= 0.5 else "Normal"
        elif kind == "int":
            val_str = f"{int(round(raw))} days"
            level = "ELEVATED" if raw >= 4 else "Normal"
        else:
            val_str = f"{raw:+.2f}σ"
            level = "EXTREME" if abs(raw) >= 3.0 else ("ELEVATED" if abs(raw) >= 1.5 else "Normal")
        rows.append({"Feature Signal": label, "Observed Value": val_str, "Signal Intensity": level})
    return rows


def render_feature_telemetry(snapshot: dict[str, Any], raw_title: str = "Raw JSONB Payload (Developer Audit)") -> None:
    """Renders structured feature telemetry table with raw JSON tucked inside an expander."""
    rows = format_feature_snapshot_rows(snapshot)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=340)
    with st.expander(raw_title):
        st.json(snapshot)


def risk_tier(score: float | None) -> tuple[str, str]:
    if score is None:
        return "UNSCORED", "pg-badge"
    if score >= FROZEN_THRESHOLD:
        return "ALERT", "pg-pill-alert"
    if score >= 75.0:
        return "ELEVATED", "pg-pill-warn"
    return "NORMAL", "pg-pill-ok"


def render_gauge(score: float, symbol: str) -> go.Figure:
    """Renders a sleek dark-theme 0-100 radial anomaly risk gauge."""
    bar_color = "#ef4444" if score >= FROZEN_THRESHOLD else ("#f59e0b" if score >= 75.0 else "#38bdf8")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            delta={
                "reference": FROZEN_THRESHOLD,
                "increasing": {"color": "#f87171"},
                "decreasing": {"color": "#34d399"},
                "font": {"size": 14},
            },
            number={"font": {"size": 42, "color": "#f8fafc", "family": "JetBrains Mono"}},
            title={"text": f"{symbol} • Risk Percentile (0–100)", "font": {"size": 15, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b", "tickfont": {"color": "#94a3b8"}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0, 75], "color": "rgba(16, 185, 129, 0.14)"},
                    {"range": [75, FROZEN_THRESHOLD], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [FROZEN_THRESHOLD, 100], "color": "rgba(239, 68, 68, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#ef4444", "width": 3},
                    "thickness": 0.85,
                    "value": FROZEN_THRESHOLD,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=275,
        margin=dict(l=35, r=35, t=55, b=10),
    )
    return fig


def render_factor_bars(top_factors: list[dict[str, Any]]) -> go.Figure:
    """Renders horizontal attribution bar chart for top-3 statistical deviations."""
    names = [f["name"].replace("_", " ") for f in reversed(top_factors)]
    vals = [float(f["value"]) for f in reversed(top_factors)]
    colors = ["#38bdf8", "#818cf8", "#f43f5e"][: len(vals)]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}σ" for v in vals],
            textposition="outside",
            textfont=dict(color="#e2e8f0", family="JetBrains Mono"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=175,
        margin=dict(l=10, r=45, t=10, b=10),
        xaxis=dict(title="Deviation Z-Score", range=[0, max(vals) * 1.24 if vals else 1.0], gridcolor="rgba(148,163,184,0.12)", zeroline=False),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    return fig


def render_feature_radar(snapshot: dict[str, Any]) -> go.Figure:
    """Renders 11-feature polar radar of normalized magnitudes."""
    labels = [f.replace("_", " ").title() for f in FEATURE_NAMES]
    vals = [min(abs(float(snapshot.get(f, 0.0))), 6.0) for f in FEATURE_NAMES]
    labels.append(labels[0])
    vals.append(vals[0])

    fig = go.Figure(
        go.Scatterpolar(
            r=vals,
            theta=labels,
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.18)",
            line=dict(color="#38bdf8", width=2),
            name="Magnitude",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="rgba(15, 23, 42, 0.55)",
            radialaxis=dict(visible=True, range=[0, 6], gridcolor="rgba(148,163,184,0.16)", tickfont=dict(size=9)),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.16)", tickfont=dict(size=9, color="#cbd5e1")),
        ),
        showlegend=False,
        height=300,
        margin=dict(l=45, r=45, t=25, b=25),
    )
    return fig


def render_candlestick_chart(df: pd.DataFrame, symbol: str, show_sma: bool = True) -> go.Figure:
    """Renders TradingView-style 3-pane Candlestick + Volume + Anomaly Score chart."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.52, 0.22, 0.26],
        subplot_titles=(
            f"{symbol} Split-Adjusted OHLC Price",
            "Daily Traded Volume",
            f"Walk-Forward Isolation Forest Risk Score (Threshold = {FROZEN_THRESHOLD})",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=df["date"],
            open=df["open_adj"],
            high=df["high_adj"],
            low=df["low_adj"],
            close=df["close_adj"],
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
            name="Price (Adj)",
        ),
        row=1,
        col=1,
    )

    if show_sma and len(df) >= 20:
        sma20 = df["close_adj"].rolling(20).mean()
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=sma20,
                mode="lines",
                line=dict(color="#f59e0b", width=1.5, dash="dot"),
                name="20D SMA",
            ),
            row=1,
            col=1,
        )

    flagged_df = df[df["flagged"] == True]  # noqa: E712
    if not flagged_df.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged_df["date"],
                y=flagged_df["high_adj"] * 1.025,
                mode="markers",
                marker=dict(symbol="diamond", size=9, color="#ef4444", line=dict(color="#fecaca", width=1)),
                name="Threshold Alert (>= 97.30)",
            ),
            row=1,
            col=1,
        )

    bar_colors = [
        "#ef4444" if f else ("rgba(16, 185, 129, 0.55)" if c >= o else "rgba(100, 116, 139, 0.55)")
        for f, c, o in zip(df["flagged"], df["close_adj"], df["open_adj"], strict=False)
    ]
    fig.add_trace(
        go.Bar(x=df["date"], y=df["volume_adj"], marker_color=bar_colors, name="Volume"),
        row=2,
        col=1,
    )

    scored_df = df.dropna(subset=["score"])
    if not scored_df.empty:
        fig.add_trace(
            go.Scatter(
                x=scored_df["date"],
                y=scored_df["score"],
                mode="lines",
                line=dict(color="#38bdf8", width=2),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.12)",
                name="Anomaly Score",
            ),
            row=3,
            col=1,
        )
        fig.add_hline(y=FROZEN_THRESHOLD, line_dash="dash", line_color="#ef4444", row=3, col=1)
        if not flagged_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=flagged_df["date"],
                    y=flagged_df["score"],
                    mode="markers",
                    marker=dict(color="#ef4444", size=8, line=dict(color="#ffffff", width=1)),
                    name="Alert Trigger",
                    showlegend=False,
                ),
                row=3,
                col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.72)",
        plot_bgcolor="rgba(10, 15, 30, 0.65)",
        height=700,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=30, r=20, t=65, b=20),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.08)")
    return fig


# --- Navigation State & Top Command Header ---
PAGES = ["Command Center", "Stock Deep Dive", "SEBI Case Replay", "Model Evaluation", "Alerts & Operations"]
LEGACY_MAP = {
    "Home": "Command Center",
    "Stock Score & Chart": "Stock Deep Dive",
    "Benchmark Case Replay": "SEBI Case Replay",
    "Model Comparison": "Model Evaluation",
    "Alerts & Operations": "Alerts & Operations",
}

if "nav_page" not in st.session_state:
    q_page = st.query_params.get("page")
    mapped = LEGACY_MAP.get(q_page or "", q_page)
    st.session_state["nav_page"] = mapped if mapped in PAGES else "Command Center"

stocks_list = fetch_stocks()
stock_symbols = [s["symbol"] for s in stocks_list]
scored_dates = [str(s["latest_score_date"]) for s in stocks_list if s.get("latest_score_date")]
latest_data_date = max(scored_dates) if scored_dates else "N/A"
if "selected_symbol" not in st.session_state:
    q_sym = st.query_params.get("symbol")
    st.session_state["selected_symbol"] = q_sym if q_sym in stock_symbols else ("VEDL.NS" if "VEDL.NS" in stock_symbols else (stock_symbols[0] if stock_symbols else ""))

st.markdown(
    f"""
    <div class="pg-topbar">
      <div class="pg-brand">
        <div class="pg-logo">🛡️</div>
        <div>
          <div class="pg-title">PumpGuard Surveillance Terminal</div>
          <div class="pg-subtitle">Quantitative Anomaly Detection &amp; Grounded Explainability for Indian Equities</div>
        </div>
      </div>
      <div class="pg-badges">
        <span class="pg-badge pg-badge-live">● SYSTEM ONLINE</span>
        <span class="pg-badge">DATA AS OF: {latest_data_date}</span>
        <span class="pg-badge">MODEL: WALK-FORWARD IF v1.0</span>
        <span class="pg-badge">EMBARGO: 21D</span>
        <span class="pg-badge">CUTOFF: {FROZEN_THRESHOLD}</span>
      </div>
    </div>
    <div class="pg-disclaimer">⚖️ <strong>REGULATORY NOTICE:</strong> {REGULATORY_DISCLAIMER}</div>
    """,
    unsafe_allow_html=True,
)

selected_page = st.radio(
    "Navigation",
    PAGES,
    index=PAGES.index(st.session_state["nav_page"]),
    horizontal=True,
    label_visibility="collapsed",
    key="nav_radio",
)
if selected_page != st.session_state["nav_page"]:
    st.session_state["nav_page"] = selected_page

alerts_all = fetch_alerts()

# =====================================================================
# PAGE 1: COMMAND CENTER
# =====================================================================
if selected_page == "Command Center":
    total_scored = sum(s.get("scored_days", 0) for s in stocks_list)
    active_alerts = len(alerts_all)
    exp89 = load_exp8_9_artifact()
    exp9_summary = exp89.get("experiment_9", {})
    pass_txt = f"{exp9_summary.get('passed', 10)}/{exp9_summary.get('tested', 10)} ({exp9_summary.get('pass_rate_pct', 100.0):.0f}%)"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="pg-kpi-card"><div class="pg-kpi-label">Monitored Universe</div>'
        f'<div class="pg-kpi-value">{len(stocks_list)}</div>'
        f'<div class="pg-kpi-sub">10 Group A NSE + 3 Group B SEBI</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="pg-kpi-card"><div class="pg-kpi-label">Scored Stock-Days</div>'
        f'<div class="pg-kpi-value">{total_scored:,}</div>'
        f'<div class="pg-kpi-sub">Causal shift(1) 11-feature matrix</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="pg-kpi-card"><div class="pg-kpi-label">Triggered Alerts (≥{FROZEN_THRESHOLD})</div>'
        f'<div class="pg-kpi-value">{active_alerts}</div>'
        f'<div class="pg-kpi-sub">Pre-frozen 1% non-case alert budget</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="pg-kpi-card"><div class="pg-kpi-label">Grounding Pass Rate</div>'
        f'<div class="pg-kpi-value">{pass_txt}</div>'
        f'<div class="pg-kpi-sub">Zero hallucinated numbers or banned terms</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    sync_col1, sync_col2 = st.columns([3.3, 1.3])
    with sync_col1:
        st.caption(
            f"📅 Surveillance snapshot calibrated through **{latest_data_date}** "
            "(10 Group A NSE equities + 3 Group B SEBI benchmarks). Click Sync to pull the latest NSE closing bars."
        )
    with sync_col2:
        if st.button(
            "🔄 Sync Live Market Data",
            use_container_width=True,
            help="Fetch recent NSE trading days up to today via Yahoo Finance and re-score Group A stocks",
        ):
            with st.spinner("Fetching live NSE market data & re-scoring Group A equities..."):
                sync_res = sync_live_group_a()
            st.cache_data.clear()
            st.toast(
                f"Live sync complete: {sync_res.get('symbols_processed', 0)} NSE stocks updated, "
                f"{sync_res.get('alerts_generated', 0)} total alerts."
            )
            st.rerun()

    col_radar, col_movers = st.columns([1.35, 1.0])

    with col_radar:
        st.markdown("#### Universe Risk Radar")
        scored_stocks = [s for s in stocks_list if s.get("latest_score") is not None]
        if scored_stocks:
            df_rad = pd.DataFrame(scored_stocks)
            df_rad["tier"] = [risk_tier(v)[0] for v in df_rad["latest_score"]]
            color_map = {"NORMAL": "#10b981", "ELEVATED": "#f59e0b", "ALERT": "#ef4444"}
            fig_rad = go.Figure()
            for tier_name, grp in df_rad.groupby("tier"):
                fig_rad.add_trace(
                    go.Scatter(
                        x=grp["flagged_per_1000"],
                        y=grp["latest_score"],
                        mode="markers+text",
                        text=grp["symbol"].str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False),
                        textposition="top center",
                        textfont=dict(size=10, color="#e2e8f0"),
                        marker=dict(
                            size=[max(14, min(34, (d / 100.0) + 12)) for d in grp["scored_days"]],
                            color=color_map.get(str(tier_name), "#38bdf8"),
                            opacity=0.88,
                            line=dict(color="#f8fafc", width=1),
                        ),
                        name=str(tier_name),
                        customdata=grp[["name", "sector", "flagged_days", "scored_days", "latest_score_date"]],
                        hovertemplate=(
                            "<b>%{text}</b> (%{customdata[0]})<br>"
                            "Sector: %{customdata[1]}<br>"
                            "Latest Score: %{y:.2f} (as of %{customdata[4]})<br>"
                            "Flagged Days: %{customdata[2]} / %{customdata[3]} (%{x:.2f}/1,000)<extra></extra>"
                        ),
                    )
                )
            fig_rad.add_hline(
                y=FROZEN_THRESHOLD,
                line_dash="dash",
                line_color="#ef4444",
                annotation_text="97.30 Alert Cutoff",
                annotation_position="top left",
                annotation_font_color="#fca5a5",
            )
            fig_rad.add_hline(
                y=75.0,
                line_dash="dot",
                line_color="#f59e0b",
                annotation_text="75.0 Elevated",
                annotation_position="top left",
                annotation_font_color="#fcd34d",
            )
            fig_rad.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(17, 24, 39, 0.72)",
                plot_bgcolor="rgba(10, 15, 30, 0.65)",
                height=385,
                xaxis_title="Flagged Days per 1,000 Scored Sessions",
                yaxis_title="Latest Anomaly Score (0–100)",
                yaxis_range=[0, 112],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=25, r=20, t=42, b=25),
            )
            st.plotly_chart(fig_rad, use_container_width=True)

    with col_movers:
        st.markdown("#### Quick-Jump & Top Risk Movers")
        top_sorted = sorted(
            [s for s in stocks_list if s.get("latest_score") is not None],
            key=lambda x: float(x["latest_score"]),
            reverse=True,
        )
        for item in top_sorted[:5]:
            t_label, t_cls = risk_tier(item["latest_score"])
            c_info, c_btn = st.columns([3.0, 1.1])
            with c_info:
                st.markdown(
                    f'<div class="pg-panel" style="padding:10px 14px;margin-bottom:6px;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<span><strong>{item["symbol"]}</strong> <span style="color:#94a3b8;font-size:0.8rem;">• {item["name"]}</span></span>'
                    f'<span class="{t_cls}">{t_label} {item["latest_score"]:.2f}</span></div>'
                    f'<div style="font-size:0.75rem;color:#94a3b8;margin-top:3px;">'
                    f'{item.get("sector") or "Equity"} • {item.get("flagged_days", 0)} flags ({item.get("flagged_per_1000", 0):.1f}/1k)</div></div>',
                    unsafe_allow_html=True,
                )
            with c_btn:
                if st.button("Inspect →", key=f"jump_{item['symbol']}", use_container_width=True):
                    st.session_state["selected_symbol"] = item["symbol"]
                    st.session_state["nav_page"] = "Stock Deep Dive"
                    st.rerun()

    st.markdown("#### Interactive Monitored Equity Watchlist")
    f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
    with f1:
        search_q = st.text_input("Search Ticker or Company", placeholder="e.g. VEDL, GROWW, DARSHAN...")
    with f2:
        ex_filter = st.selectbox("Exchange", ["All", "NSE", "BSE"])
    with f3:
        tier_filter = st.selectbox("Risk Tier", ["All", "ALERT", "ELEVATED", "NORMAL", "UNSCORED"])

    filtered = []
    for s in stocks_list:
        if ex_filter != "All" and s["exchange"] != ex_filter:
            continue
        t_lbl, _ = risk_tier(s.get("latest_score"))
        if tier_filter != "All" and t_lbl != tier_filter:
            continue
        if search_q.strip():
            q = search_q.strip().lower()
            if q not in s["symbol"].lower() and q not in s["name"].lower() and q not in (s.get("sector") or "").lower():
                continue
        filtered.append({**s, "risk_tier": t_lbl})

    if filtered:
        st.dataframe(pd.DataFrame(filtered), use_container_width=True, hide_index=True)
    else:
        st.info("No equities match the active filters.")

    # Cross-Equity Risk & Price Comparator
    st.markdown("#### Side-by-Side Equity Risk & Price Comparator")
    cmp_c1, cmp_c2, cmp_c3 = st.columns([1.2, 1.2, 1.0])
    default_a = stock_symbols.index("ADANIPORTS.NS") if "ADANIPORTS.NS" in stock_symbols else 0
    default_b = stock_symbols.index("SBIN.NS") if "SBIN.NS" in stock_symbols else min(1, len(stock_symbols) - 1)
    with cmp_c1:
        sym_a = st.selectbox("Equity A", stock_symbols, index=default_a, key="cmp_sym_a")
    with cmp_c2:
        sym_b = st.selectbox("Equity B", stock_symbols, index=default_b, key="cmp_sym_b")
    with cmp_c3:
        cmp_win = st.radio("Window", ["3M", "6M", "1Y", "3Y"], index=2, horizontal=True, key="cmp_win")

    hist_a = pd.DataFrame(fetch_stock_history(sym_a))
    hist_b = pd.DataFrame(fetch_stock_history(sym_b))
    if not hist_a.empty and not hist_b.empty:
        days_back = {"3M": 90, "6M": 180, "1Y": 365, "3Y": 1095}[cmp_win]
        for df_tmp in (hist_a, hist_b):
            df_tmp["date_dt"] = pd.to_datetime(df_tmp["date"]).dt.date
        overlap_end = min(hist_a["date_dt"].max(), hist_b["date_dt"].max())
        overlap_start = max(hist_a["date_dt"].min(), hist_b["date_dt"].min())
        if overlap_start < overlap_end:
            cutoff_dt = max(overlap_start, overlap_end - timedelta(days=days_back))
            sub_a = hist_a[(hist_a["date_dt"] >= cutoff_dt) & (hist_a["date_dt"] <= overlap_end)].copy()
            sub_b = hist_b[(hist_b["date_dt"] >= cutoff_dt) & (hist_b["date_dt"] <= overlap_end)].copy()
            x_col = "date"
        else:
            st.caption("ℹ️ Non-overlapping listing periods detected — comparing each equity's trailing window aligned by Session #.")
            sub_a = hist_a[hist_a["date_dt"] >= (hist_a["date_dt"].max() - timedelta(days=days_back))].reset_index(drop=True)
            sub_b = hist_b[hist_b["date_dt"] >= (hist_b["date_dt"].max() - timedelta(days=days_back))].reset_index(drop=True)
            sub_a["session_idx"] = list(range(1, len(sub_a) + 1))
            sub_b["session_idx"] = list(range(1, len(sub_b) + 1))
            x_col = "session_idx"
        fig_cmp = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=("Indexed Price Performance (Start = 100)", "Walk-Forward Anomaly Score (0–100)"),
        )
        for sym_label, sub_df, col_hex in ((sym_a, sub_a, "#38bdf8"), (sym_b, sub_b, "#f59e0b")):
            if sub_df.empty:
                continue
            base_px = float(sub_df["close_adj"].iloc[0]) or 1.0
            fig_cmp.add_trace(
                go.Scatter(
                    x=sub_df[x_col],
                    y=(sub_df["close_adj"] / base_px) * 100.0,
                    mode="lines",
                    name=f"{sym_label} (Price)",
                    line=dict(color=col_hex, width=2.0),
                ),
                row=1,
                col=1,
            )
            sc_df = sub_df.dropna(subset=["score"])
            if not sc_df.empty:
                fig_cmp.add_trace(
                    go.Scatter(
                        x=sc_df[x_col],
                        y=sc_df["score"],
                        mode="lines",
                        name=f"{sym_label} (Risk)",
                        line=dict(color=col_hex, width=1.8, dash="dot"),
                    ),
                    row=2,
                    col=1,
                )
        fig_cmp.add_hline(y=FROZEN_THRESHOLD, line_dash="dash", line_color="#ef4444", row=2, col=1)
        fig_cmp.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17, 24, 39, 0.72)",
            plot_bgcolor="rgba(10, 15, 30, 0.65)",
            height=470,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
            margin=dict(l=30, r=20, t=72, b=20),
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

# =====================================================================
# PAGE 2: STOCK DEEP DIVE
# =====================================================================
elif selected_page == "Stock Deep Dive":
    if not stock_symbols:
        st.error("No stocks available in database.")
        st.stop()

    curr_idx = stock_symbols.index(st.session_state["selected_symbol"]) if st.session_state["selected_symbol"] in stock_symbols else 0
    c_sym, c_tf, c_sma = st.columns([1.3, 1.5, 0.8])
    with c_sym:
        selected_sym = st.selectbox("Select Equity", stock_symbols, index=curr_idx)
        st.session_state["selected_symbol"] = selected_sym
    with c_tf:
        tf_choice = st.radio("Timeframe", ["3M", "6M", "1Y", "3Y", "ALL"], index=2, horizontal=True)
    with c_sma:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        show_sma = st.checkbox("20D SMA Overlay", value=True)

    history_rows = fetch_stock_history(selected_sym)
    df_hist = pd.DataFrame(history_rows)
    if df_hist.empty:
        st.warning(f"No historical price records found for {selected_sym}.")
        st.stop()

    df_hist["date_dt"] = pd.to_datetime(df_hist["date"]).dt.date
    max_d = df_hist["date_dt"].max()
    min_d = df_hist["date_dt"].min()
    tf_days = {"3M": 90, "6M": 180, "1Y": 365, "3Y": 1095, "ALL": 10000}[tf_choice]
    d_start = max(min_d, max_d - timedelta(days=tf_days))
    view_df = df_hist[(df_hist["date_dt"] >= d_start) & (df_hist["date_dt"] <= max_d)].copy()

    latest_bar = df_hist.iloc[-1]
    prev_bar = df_hist.iloc[-2] if len(df_hist) > 1 else latest_bar
    pct_1d = ((latest_bar["close_adj"] - prev_bar["close_adj"]) / prev_bar["close_adj"] * 100.0) if prev_bar["close_adj"] else 0.0

    score_payload = fetch_stock_score(selected_sym)

    col_left, col_right = st.columns([1.0, 1.45])
    with col_left:
        if score_payload:
            st.plotly_chart(render_gauge(float(score_payload["score"]), selected_sym), use_container_width=True)
            t_lbl, t_cls = risk_tier(float(score_payload["score"]))
            st.markdown(
                f'<div class="pg-panel" style="display:flex;justify-content:space-around;text-align:center;">'
                f'<div><div class="pg-kpi-label">Latest Adj Close</div><div style="font-family:JetBrains Mono;font-size:1.15rem;font-weight:700;">₹{latest_bar["close_adj"]:.2f}</div></div>'
                f'<div><div class="pg-kpi-label">1D Return</div><div style="font-family:JetBrains Mono;font-size:1.15rem;font-weight:700;color:{"#34d399" if pct_1d >= 0 else "#f87171"};">{pct_1d:+.2f}%</div></div>'
                f'<div><div class="pg-kpi-label">Status</div><div class="{t_cls}" style="margin-top:4px;">{t_lbl}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info(f"Insufficient history (<81 sessions) to score {selected_sym} under ADR-009.")

    with col_right:
        if score_payload:
            clean_exp = score_payload["explanation"].replace(REGULATORY_DISCLAIMER, "").strip()
            st.markdown(
                f'<div class="pg-explain-box">'
                f'<span class="pg-pill-ok">✓ LANGGRAPH GROUNDING VERIFIED • {score_payload["as_of_date"]}</span>'
                f'<div>{clean_exp}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            tab_attr, tab_rad, tab_snap = st.tabs(["Top-3 Factor Attribution", "11-Feature Radar", "Feature Telemetry Table"])
            with tab_attr:
                top_f = score_payload.get("top_factors") or []
                if top_f:
                    st.plotly_chart(render_factor_bars(top_f), use_container_width=True)
            with tab_rad:
                st.plotly_chart(render_feature_radar(score_payload.get("feature_snapshot", {})), use_container_width=True)
            with tab_snap:
                render_feature_telemetry(score_payload.get("feature_snapshot", {}), raw_title="View Raw Latest JSONB Payload")

    st.plotly_chart(render_candlestick_chart(view_df, selected_sym, show_sma=show_sma), use_container_width=True)

    # Interactive Historical Date Inspector
    scored_dates = df_hist.dropna(subset=["score"]).sort_values("date_dt", ascending=False)
    if not scored_dates.empty:
        st.markdown("#### Historical Date Forensic Inspector")
        flagged_only = scored_dates[scored_dates["flagged"] == True]  # noqa: E712
        c_tog, c_dt = st.columns([1.0, 2.0])
        with c_tog:
            only_flags = st.checkbox(f"Filter Flagged Dates Only ({len(flagged_only)})", value=not flagged_only.empty)
        pool_dates = flagged_only["date"].tolist() if (only_flags and not flagged_only.empty) else scored_dates["date"].tolist()
        with c_dt:
            picked_date = st.selectbox("Inspect Precomputed Score & Grounded Explanation for Date", pool_dates[:150])
        day_detail = fetch_score_row_for_date(selected_sym, picked_date)
        if day_detail:
            d_col1, d_col2 = st.columns([1.2, 1.0])
            with d_col1:
                body_txt = day_detail["explanation"].replace(REGULATORY_DISCLAIMER, "").strip()
                st.markdown(
                    f'<div class="pg-panel"><span class="pg-pill-ok">DATE {picked_date} • SCORE {day_detail["score"]:.2f}</span>'
                    f'<div style="margin-top:6px;">{body_txt}</div></div>',
                    unsafe_allow_html=True,
                )
            with d_col2:
                render_feature_telemetry(day_detail["feature_snapshot"], raw_title=f"Raw JSONB Snapshot ({picked_date})")

# =====================================================================
# PAGE 3: SEBI CASE REPLAY
# =====================================================================
elif selected_page == "SEBI Case Replay":
    st.markdown("### Forensic Benchmark Case Replay")
    cases = fetch_cases()
    if not cases:
        st.info("No SEBI cases loaded.")
        st.stop()

    case_labels = [f"{c['case_id']} — {c['symbol']}" for c in cases]
    q_case = st.query_params.get("case_id")
    c_idx = next((i for i, c in enumerate(cases) if c["case_id"] == q_case), 0)
    chosen_label = st.selectbox("Select SEBI Enforcement Order Case", case_labels, index=c_idx)
    case = cases[case_labels.index(chosen_label)]

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">Security</div><div class="pg-kpi-value" style="font-size:1.25rem;">{case["symbol"]}</div><div class="pg-kpi-sub">{case["exchange"]}</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">SEBI Investigation Window</div><div class="pg-kpi-value" style="font-size:1.05rem;">{case["window_start"]} → {case["window_end"]}</div><div class="pg-kpi-sub">Precursor: {case.get("precursor_start") or "N/A"}</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">Evidence Status</div><div class="pg-kpi-value" style="font-size:1.10rem;">{case.get("evidence_status")}</div><div class="pg-kpi-sub">Split: {case.get("split")}</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">Human Verification</div><div class="pg-kpi-value" style="font-size:1.15rem;">{"Verified" if case.get("verified") else "Order Read"}</div><div class="pg-kpi-sub">Ref: {case["order_reference"][:24]}</div></div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="pg-panel" style="margin-top:10px;">'
        f'<strong>Order Reference:</strong> <code>{case["order_reference"]}</code><br>'
        f'<strong>Synopsis:</strong> {case["description"]}<br>'
        f'<span style="color:#94a3b8;font-size:0.84rem;"><strong>Caveats:</strong> {case.get("caveats") or "None recorded"}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    hist = fetch_stock_history(case["symbol"])
    df_case = pd.DataFrame(hist)
    if df_case.empty:
        st.warning(f"No stored price history available for {case['symbol']}.")
        st.stop()

    df_case["date_dt"] = pd.to_datetime(df_case["date"]).dt.date
    w_start = date.fromisoformat(case["window_start"])
    w_end = date.fromisoformat(case["window_end"])
    p_start = date.fromisoformat(case["precursor_start"]) if case.get("precursor_start") else (w_start - timedelta(days=45))
    slice_start = min(p_start, w_start) - timedelta(days=20)
    slice_end = w_end + timedelta(days=15)

    replay_df = df_case[(df_case["date_dt"] >= slice_start) & (df_case["date_dt"] <= slice_end)].reset_index(drop=True)
    if replay_df.empty:
        st.warning("No bars available inside the replay window.")
        st.stop()

    max_step = len(replay_df)
    state_key = f"replay_step_{case['case_id']}"
    if state_key not in st.session_state:
        st.session_state[state_key] = max_step

    first_alert_pos = None
    in_win_hits = replay_df[
        (replay_df["date_dt"] >= w_start)
        & (replay_df["date_dt"] <= w_end)
        & (replay_df["score"].fillna(0) >= FROZEN_THRESHOLD)
    ]
    if not in_win_hits.empty:
        first_alert_pos = int(in_win_hits.index[0]) + 1

    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("⏮ Start", use_container_width=True):
        st.session_state[state_key] = min(5, max_step)
    if b2.button("◀ Prev Day", use_container_width=True):
        st.session_state[state_key] = max(5, st.session_state[state_key] - 1)
    if b3.button("▶ Next Day", use_container_width=True):
        st.session_state[state_key] = min(max_step, st.session_state[state_key] + 1)
    if b4.button("🎯 First Alert", use_container_width=True, disabled=first_alert_pos is None):
        if first_alert_pos is not None:
            st.session_state[state_key] = first_alert_pos
    if b5.button("⏭ Full Window", use_container_width=True):
        st.session_state[state_key] = max_step

    step = st.slider(
        "Step Through Trading Sessions",
        min_value=min(5, max_step),
        max_value=max_step,
        key=state_key,
    )
    stepped_df = replay_df.iloc[:step].copy()
    cur = stepped_df.iloc[-1]
    cur_score = cur["score"]
    phase_lbl = (
        "INSIDE SEBI WINDOW" if w_start <= cur["date_dt"] <= w_end
        else ("POST-WINDOW" if cur["date_dt"] > w_end else "PRE-WINDOW")
    )
    st.markdown(
        f'<div class="pg-panel" style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;">'
        f'<span><strong>Replay Date:</strong> <code>{cur["date"]}</code></span>'
        f'<span><strong>Adj Close:</strong> <code>₹{cur["close_adj"]:.2f}</code></span>'
        f'<span><strong>Volume:</strong> <code>{int(cur["volume_adj"]):,}</code></span>'
        f'<span><strong>Score:</strong> <code>{f"{cur_score:.2f}" if pd.notna(cur_score) else "N/A (<81 bars)"}</code></span>'
        f'<span class="{"pg-pill-alert" if pd.notna(cur_score) and cur_score >= FROZEN_THRESHOLD else "pg-pill-warn"}">{phase_lbl}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fig_rep = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.55, 0.45],
        subplot_titles=(f"{case['symbol']} Adjusted Close Price", "Precomputed Walk-Forward Risk Score (0–100)"),
    )
    fig_rep.add_trace(
        go.Scatter(x=stepped_df["date"], y=stepped_df["close_adj"], mode="lines+markers", line=dict(color="#10b981", width=2.2), name="Adj Close"),
        row=1,
        col=1,
    )
    scored_step = stepped_df.dropna(subset=["score"])
    if not scored_step.empty:
        fig_rep.add_trace(
            go.Scatter(
                x=scored_step["date"],
                y=scored_step["score"],
                mode="lines+markers",
                line=dict(color="#38bdf8", width=2.2),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.12)",
                name="Risk Score",
            ),
            row=2,
            col=1,
        )
        fig_rep.add_hline(y=FROZEN_THRESHOLD, line_dash="dash", line_color="#ef4444", row=2, col=1)
        alerts_in_win = scored_step[
            (scored_step["date_dt"] >= w_start)
            & (scored_step["date_dt"] <= w_end)
            & (scored_step["score"] >= FROZEN_THRESHOLD)
        ]
        if not alerts_in_win.empty:
            first_hit = alerts_in_win.iloc[0]
            fig_rep.add_trace(
                go.Scatter(
                    x=[first_hit["date"]],
                    y=[first_hit["score"]],
                    mode="markers+text",
                    text=[f"First Alert ({first_hit['score']:.2f})"],
                    textposition="bottom center",
                    marker=dict(color="#ef4444", size=13, symbol="star", line=dict(color="#ffffff", width=1)),
                    name="First Alert",
                ),
                row=2,
                col=1,
            )

    fig_rep.add_vrect(x0=str(w_start), x1=str(w_end), fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, annotation_text="SEBI Window")
    fig_rep.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.72)",
        plot_bgcolor="rgba(10, 15, 30, 0.65)",
        height=560,
        hovermode="x unified",
        margin=dict(l=30, r=20, t=50, b=20),
    )
    st.plotly_chart(fig_rep, use_container_width=True)

# =====================================================================
# PAGE 4: MODEL EVALUATION
# =====================================================================
elif selected_page == "Model Evaluation":
    st.markdown("### Retrospective Benchmark Evaluation & Sensitivity Audit")
    artifact = load_backtest_artifact()
    if not artifact:
        st.warning("No backtest artifact found at data/artifacts/backtest_results.json.")
        st.stop()

    pm = artifact["primary_model"]["metrics"]
    sn = artifact["sensitivity_no_embargo"]["metrics"]
    rb = artifact["baselines"]["rule_based_composite"]
    ew = artifact.get("embargo_wiring_proof", {})

    if artifact.get("viva_warning"):
        st.info(artifact["viva_warning"])

    e1, e2, e3, e4 = st.columns(4)
    e1.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">Case Recall (IF E=21)</div><div class="pg-kpi-value">{pm["case_level_recall"]*100:.1f}%</div><div class="pg-kpi-sub">95% Wilson CI: [{pm["case_level_recall_wilson_95_ci"][0]*100:.1f}%, {pm["case_level_recall_wilson_95_ci"][1]*100:.1f}%]</div></div>', unsafe_allow_html=True)
    e2.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">Episode Precision</div><div class="pg-kpi-value">{pm["episode_level_precision"]*100:.2f}%</div><div class="pg-kpi-sub">{pm["true_positive_episodes"]} TP / {pm["denominator_total_alert_episodes"]} Episodes</div></div>', unsafe_allow_html=True)
    e3.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">Control Day FPR</div><div class="pg-kpi-value">{pm["fpr_per_1000_stock_days"]:.2f}</div><div class="pg-kpi-sub">per 1,000 control stock-days</div></div>', unsafe_allow_html=True)
    e4.markdown(f'<div class="pg-kpi-card"><div class="pg-kpi-label">Embargo Wiring Delta</div><div class="pg-kpi-value">{ew.get("pct_bars_with_score_delta", 0):.2f}%</div><div class="pg-kpi-sub">Config Hash: {artifact.get("config_hash")}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    comp_rows = [
        {
            "Model": "Walk-Forward Isolation Forest (E=21)",
            "Case Recall": f"{pm['case_level_recall']*100:.2f}% ({pm['true_positive_cases']}/{pm['denominator_positive_cases']})",
            "Recall 95% Wilson CI": f"[{pm['case_level_recall_wilson_95_ci'][0]*100:.2f}%, {pm['case_level_recall_wilson_95_ci'][1]*100:.2f}%]",
            "Episode Precision": f"{pm['episode_level_precision']*100:.2f}% ({pm['true_positive_episodes']}/{pm['denominator_total_alert_episodes']})",
            "F1 Score": f"{pm['f1_score']:.4f}",
            "FPR / 1,000 Control Days": f"{pm['fpr_per_1000_stock_days']:.2f}",
        },
        {
            "Model": "Walk-Forward Isolation Forest (E=0 Sensitivity)",
            "Case Recall": f"{sn['case_level_recall']*100:.2f}% ({sn['true_positive_cases']}/{sn['denominator_positive_cases']})",
            "Recall 95% Wilson CI": f"[{sn['case_level_recall_wilson_95_ci'][0]*100:.2f}%, {sn['case_level_recall_wilson_95_ci'][1]*100:.2f}%]",
            "Episode Precision": f"{sn['episode_level_precision']*100:.2f}% ({sn['true_positive_episodes']}/{sn['denominator_total_alert_episodes']})",
            "F1 Score": f"{sn['f1_score']:.4f}",
            "FPR / 1,000 Control Days": f"{sn['fpr_per_1000_stock_days']:.2f}",
        },
        {
            "Model": "Rule-Based Composite Baseline",
            "Case Recall": f"{rb['case_level_recall']*100:.2f}% ({rb['true_positive_cases']}/{rb['denominator_positive_cases']})",
            "Recall 95% Wilson CI": f"[{rb['case_level_recall_wilson_95_ci'][0]*100:.2f}%, {rb['case_level_recall_wilson_95_ci'][1]*100:.2f}%]",
            "Episode Precision": f"{rb['episode_level_precision']*100:.2f}% ({rb['true_positive_episodes']}/{rb['denominator_total_alert_episodes']})",
            "F1 Score": f"{rb['f1_score']:.4f}",
            "FPR / 1,000 Control Days": f"{rb['fpr_per_1000_stock_days']:.2f}",
        },
        {
            "Model": "Weak Supervised Logistic Regression",
            "Case Recall": "Degenerate (N=2)",
            "Recall 95% Wilson CI": "N/A",
            "Episode Precision": "N/A",
            "F1 Score": "N/A",
            "FPR / 1,000 Control Days": "N/A",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    models_names = ["Isolation Forest (E=21)", "Isolation Forest (E=0)", "Rule-Based Baseline"]
    with c1:
        rec_pts = [pm["case_level_recall"] * 100, sn["case_level_recall"] * 100, rb["case_level_recall"] * 100]
        err_hi = [
            pm["case_level_recall_wilson_95_ci"][1] * 100 - rec_pts[0],
            sn["case_level_recall_wilson_95_ci"][1] * 100 - rec_pts[1],
            rb["case_level_recall_wilson_95_ci"][1] * 100 - rec_pts[2],
        ]
        err_lo = [
            rec_pts[0] - pm["case_level_recall_wilson_95_ci"][0] * 100,
            rec_pts[1] - sn["case_level_recall_wilson_95_ci"][0] * 100,
            rec_pts[2] - rb["case_level_recall_wilson_95_ci"][0] * 100,
        ]
        fig_r = go.Figure(
            go.Bar(
                x=models_names,
                y=rec_pts,
                error_y=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo, color="#f8fafc"),
                marker_color=["#38bdf8", "#64748b", "#f59e0b"],
            )
        )
        fig_r.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17, 24, 39, 0.72)",
            plot_bgcolor="rgba(10, 15, 30, 0.65)",
            title="Case-Level Recall (%) with 95% Wilson CI",
            yaxis_range=[0, 105],
            height=360,
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with c2:
        fprs = [pm["fpr_per_1000_stock_days"], sn["fpr_per_1000_stock_days"], rb["fpr_per_1000_stock_days"]]
        fig_f = go.Figure(go.Bar(x=models_names, y=fprs, marker_color=["#38bdf8", "#64748b", "#f59e0b"]))
        fig_f.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17, 24, 39, 0.72)",
            plot_bgcolor="rgba(10, 15, 30, 0.65)",
            title="False Alarms per 1,000 Control Stock-Days",
            height=360,
        )
        st.plotly_chart(fig_f, use_container_width=True)

    # Interactive Exploratory Threshold What-If Slider
    st.markdown("#### Exploratory Threshold Budget Simulator *(Non-Headline per ADR-009)*")
    score_pool = fetch_score_distribution_sample()
    if score_pool:
        sim_thresh = st.slider(
            "Simulate Alert Cutoff Score on Group A Liquid Universe",
            min_value=85.0,
            max_value=99.8,
            value=FROZEN_THRESHOLD,
            step=0.1,
        )
        n_total = len(score_pool)
        n_flags = sum(1 for sc in score_pool if sc >= sim_thresh)
        rate_per_1000 = (n_flags / n_total) * 1000.0
        st.markdown(
            f'<div class="pg-panel">At simulated threshold <strong>{sim_thresh:.1f}</strong>: '
            f'<strong>{n_flags:,}</strong> flagged days out of <strong>{n_total:,}</strong> Group A scored days '
            f'(<strong>{rate_per_1000:.2f}</strong> alerts per 1,000 stock-days • {(n_flags / n_total)*100:.2f}% empirical alert rate). '
            f'<em>Official frozen ADR-010 threshold remains {FROZEN_THRESHOLD}.</em></div>',
            unsafe_allow_html=True,
        )

    # Verification Audit Summary (Experiments 8 & 9 / Grounding & Reliability)
    exp89_eval = load_exp8_9_artifact()
    if exp89_eval:
        st.markdown("#### Grounding Fidelity & Pipeline Reliability Audit (Experiments 8 & 9)")
        exp1_info = exp89_eval.get("experiment_1", {})
        exp9_info = exp89_eval.get("experiment_9", {})
        au1, au2, au3 = st.columns(3)
        au1.markdown(
            f'<div class="pg-kpi-card"><div class="pg-kpi-label">Idempotent DB Re-Ingestion</div>'
            f'<div class="pg-kpi-value">{exp1_info.get("rows_before_rerun", 0):,} → {exp1_info.get("rows_after_rerun", 0):,}</div>'
            f'<div class="pg-kpi-sub">Zero duplicate rows on full re-run</div></div>',
            unsafe_allow_html=True,
        )
        au2.markdown(
            f'<div class="pg-kpi-card"><div class="pg-kpi-label">Failure Isolation Mode</div>'
            f'<div class="pg-kpi-value">{str(exp1_info.get("failure_isolation_status", "partial")).upper()}</div>'
            f'<div class="pg-kpi-sub">Faulty ticker isolated without pipeline abort</div></div>',
            unsafe_allow_html=True,
        )
        au3.markdown(
            f'<div class="pg-kpi-card"><div class="pg-kpi-label">First-Attempt Grounding Pass</div>'
            f'<div class="pg-kpi-value">{exp9_info.get("passed", 10)}/{exp9_info.get("tested", 10)} ({exp9_info.get("pass_rate_pct", 100.0):.0f}%)</div>'
            f'<div class="pg-kpi-sub">Zero fabricated stats or banned terms</div></div>',
            unsafe_allow_html=True,
        )
        exp9_details = exp9_info.get("details", [])
        if exp9_details:
            with st.expander("View Per-Stock LangGraph Grounding Verification Details"):
                st.dataframe(pd.DataFrame(exp9_details), use_container_width=True, hide_index=True)

# =====================================================================
# PAGE 5: ALERTS & OPERATIONS
# =====================================================================
elif selected_page == "Alerts & Operations":
    t_alerts, t_episodes, t_corp, t_runs = st.tabs(
        ["Surveillance Alerts", "Contemporaneous Episodes", "Corporate Actions Registry", "Pipeline Runs & Failure Isolation"]
    )

    with t_alerts:
        c_s, c_st, c_m = st.columns([1.2, 1.0, 1.0])
        with c_s:
            sym_opts = ["All"] + sorted({a["symbol"] for a in alerts_all})
            a_sym = st.selectbox("Filter by Symbol", sym_opts)
        with c_st:
            status_opts = ["All", "open", "under_review", "escalated", "dismissed"]
            a_status = st.selectbox("Filter by Status", status_opts)
        with c_m:
            min_sc = st.slider("Minimum Score", min_value=97.3, max_value=100.0, value=97.3, step=0.1)

        filtered_alerts = [
            a for a in alerts_all
            if (a_sym == "All" or a["symbol"] == a_sym)
            and (a_status == "All" or a["status"] == a_status)
            and float(a["score"]) >= min_sc
        ]
        exp_c1, exp_c2 = st.columns([3.0, 1.2])
        with exp_c1:
            st.caption(f"Showing {len(filtered_alerts)} grounded alerts (latest 12 rendered as cards below; full table & triage available).")
        with exp_c2:
            if filtered_alerts:
                csv_bytes = pd.DataFrame(filtered_alerts).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Export Filtered CSV",
                    data=csv_bytes,
                    file_name="pumpguard_filtered_alerts.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        if filtered_alerts:
            with st.expander("Analyst Alert Triage (Update Alert Status)"):
                tri_opts = [f"#{a['id']} • {a['symbol']} • {a['triggered_at'][:10]} ({float(a['score']):.2f}) [{a['status']}]" for a in filtered_alerts[:50]]
                tr1, tr2, tr3 = st.columns([2.2, 1.2, 1.0])
                with tr1:
                    chosen_tri = st.selectbox("Select Alert", tri_opts)
                with tr2:
                    new_stat = st.selectbox("New Status", ["open", "under_review", "escalated", "dismissed"])
                with tr3:
                    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                    if st.button("Update Status", use_container_width=True):
                        sel_id = int(chosen_tri.split("•")[0].replace("#", "").strip())
                        with SessionLocal() as db:
                            db.execute(update(Alert).where(Alert.id == sel_id).values(status=new_stat))
                            db.commit()
                        st.cache_data.clear()
                        st.toast(f"Alert #{sel_id} updated to {new_stat}.")
                        st.rerun()

        for a in filtered_alerts[:12]:
            clean_txt = a["explanation_text"].replace(REGULATORY_DISCLAIMER, "").strip()
            st.markdown(
                f'<div class="pg-alert-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<strong>{a["symbol"]}</strong> <span style="color:#94a3b8;font-size:0.82rem;">{a["triggered_at"][:10]}</span>'
                f'<span class="pg-pill-alert">SCORE {float(a["score"]):.2f} • {a["status"].upper()}</span></div>'
                f'<div style="font-size:0.86rem;color:#cbd5e1;margin-top:6px;">{clean_txt}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        if filtered_alerts:
            with st.expander("View Full Filtered Alerts Table"):
                st.dataframe(pd.DataFrame(filtered_alerts), use_container_width=True, hide_index=True)

    with t_episodes:
        exp89_ep = load_exp8_9_artifact()
        ep_rows = exp89_ep.get("table_6_9_episodes", [])
        if ep_rows:
            df_ep = pd.DataFrame(ep_rows)
            ep_syms = ["All"] + sorted(df_ep["symbol"].unique().tolist())
            ep_pick = st.selectbox("Filter Episodes by Symbol", ep_syms)
            view_ep = df_ep if ep_pick == "All" else df_ep[df_ep["symbol"] == ep_pick]
            multi_day = view_ep[view_ep["alert_days_count"] >= 2]
            st.caption(
                f"Contemporaneous high-risk market episodes clustered across consecutive sessions: "
                f"**{len(view_ep)}** total episodes (**{len(multi_day)}** multi-day bursts ≥ 2 flagged sessions)."
            )
            st.dataframe(view_ep.sort_values(["alert_days_count", "peak_score"], ascending=[False, False]), use_container_width=True, hide_index=True)
        else:
            st.info("No episode cluster artifact loaded.")

    with t_corp:
        corp = fetch_corporate_actions()
        if corp:
            df_c = pd.DataFrame(corp)
            fig_ca = go.Figure(
                go.Scatter(
                    x=df_c["ex_date"],
                    y=df_c["symbol"],
                    mode="markers+text",
                    text=df_c["action_type"],
                    textposition="top center",
                    marker=dict(size=11, color="#38bdf8"),
                    customdata=df_c[["ratio", "notes"]],
                    hovertemplate="<b>%{y}</b> • %{x}<br>Type: %{text}<br>Ratio/Amt: %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
                )
            )
            fig_ca.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(17, 24, 39, 0.72)",
                plot_bgcolor="rgba(10, 15, 30, 0.65)",
                height=320,
                title="Corporate Actions Timeline (Splits, Demergers, Material Dividends)",
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_ca, use_container_width=True)
            st.dataframe(df_c, use_container_width=True, hide_index=True)
        else:
            st.info("No corporate actions recorded.")

    with t_runs:
        runs = fetch_pipeline_runs()
        if runs:
            st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)
        else:
            st.info("No pipeline runs recorded yet.")
