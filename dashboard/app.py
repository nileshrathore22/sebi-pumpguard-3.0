"""Streamlit interactive dashboard entrypoint for PumpGuard."""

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
from sqlalchemy import select  # noqa: E402

from app.core.constants import REGULATORY_DISCLAIMER  # noqa: E402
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

FROZEN_THRESHOLD = 97.30
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="PumpGuard | Anomaly Risk Surveillance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Attempts to fetch JSON from FastAPI backend; returns None if unreachable."""
    try:
        resp = httpx.get(f"{API_URL}{path}", params=params, timeout=3.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


@st.cache_data(ttl=60)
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
            out.append({
                "symbol": s.symbol,
                "name": s.name,
                "exchange": s.exchange,
                "sector": s.sector,
                "market_cap_band": s.market_cap_band,
                "liquidity_band": s.liquidity_band,
                "latest_score": round(float(latest.score), 2) if latest else None,
                "latest_score_date": str(latest.as_of_date) if latest else None,
            })
        return out


@st.cache_data(ttl=60)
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


@st.cache_data(ttl=60)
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


@st.cache_data(ttl=60)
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


@st.cache_data(ttl=60)
def fetch_alerts() -> list[dict[str, Any]]:
    data = _api_get("/alerts", params={"limit": 200})
    if data and "alerts" in data:
        return list(data["alerts"])
    with SessionLocal() as db:
        rows = db.execute(
            select(Alert).order_by(Alert.triggered_at.desc()).limit(200)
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


@st.cache_data(ttl=60)
def fetch_pipeline_runs() -> list[dict[str, Any]]:
    data = _api_get("/pipeline-runs")
    if data and "runs" in data:
        return list(data["runs"])
    with SessionLocal() as db:
        rows = db.execute(
            select(PipelineRun).order_by(PipelineRun.started_at.desc()).limit(20)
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


@st.cache_data(ttl=60)
def fetch_corporate_actions() -> list[dict[str, Any]]:
    with SessionLocal() as db:
        rows = db.execute(
            select(CorporateAction).order_by(CorporateAction.symbol.asc(), CorporateAction.ex_date.desc())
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


def load_backtest_artifact() -> dict[str, Any]:
    p = Path("data/artifacts/backtest_results.json")
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def render_gauge(score: float, symbol: str) -> go.Figure:
    """Renders a 0-100 anomaly risk gauge."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            delta={"reference": FROZEN_THRESHOLD, "increasing": {"color": "#dc2626"}, "decreasing": {"color": "#16a34a"}},
            title={"text": f"{symbol} — Anomaly Risk Score (0–100)", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#1e3a8a"},
                "steps": [
                    {"range": [0, 75], "color": "#dcfce7"},
                    {"range": [75, FROZEN_THRESHOLD], "color": "#fef9c3"},
                    {"range": [FROZEN_THRESHOLD, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 4},
                    "thickness": 0.85,
                    "value": FROZEN_THRESHOLD,
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=40, r=40, t=55, b=15))
    return fig


def render_candlestick_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    """Renders interactive Candlestick + Volume + Anomaly Score chart with flagged days highlighted."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.50, 0.25, 0.25],
        subplot_titles=(
            f"{symbol} Adjusted Price (OHLC)",
            "Traded Volume",
            f"Walk-Forward Anomaly Score (Frozen Threshold = {FROZEN_THRESHOLD})",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=df["date"],
            open=df["open_adj"],
            high=df["high_adj"],
            low=df["low_adj"],
            close=df["close_adj"],
            name="Price (Adj)",
        ),
        row=1,
        col=1,
    )

    flagged_df = df[df["flagged"] == True]  # noqa: E712
    if not flagged_df.empty:
        fig.add_trace(
            go.Scatter(
                x=flagged_df["date"],
                y=flagged_df["high_adj"] * 1.02,
                mode="markers",
                marker=dict(symbol="triangle-down", size=11, color="#dc2626"),
                name="Flagged Day (Score >= Threshold)",
            ),
            row=1,
            col=1,
        )

    bar_colors = ["#dc2626" if f else "#3b82f6" for f in df["flagged"]]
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
                line=dict(color="#1d4ed8", width=2),
                name="Anomaly Score",
            ),
            row=3,
            col=1,
        )
        fig.add_hline(y=FROZEN_THRESHOLD, line_dash="dash", line_color="#dc2626", row=3, col=1)
        if not flagged_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=flagged_df["date"],
                    y=flagged_df["score"],
                    mode="markers",
                    marker=dict(color="#dc2626", size=9),
                    name="Threshold Crossing",
                    showlegend=False,
                ),
                row=3,
                col=1,
            )

    fig.update_layout(
        height=680,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=30, r=20, t=60, b=20),
    )
    return fig


# --- Sidebar Navigation ---
pages = ["Home", "Stock Score & Chart", "Benchmark Case Replay", "Model Comparison", "Alerts & Operations"]
query_page = st.query_params.get("page")
default_idx = pages.index(query_page) if query_page in pages else 0

st.sidebar.title("🛡️ PumpGuard")
st.sidebar.caption("Quantitative Equity Anomaly Surveillance")
selected_page = st.sidebar.radio("Navigation", pages, index=default_idx)

_REPORT_PDF = Path("report_assets/Nilesh_Rathore_Major_Project_Completed.pdf")
if _REPORT_PDF.exists():
    st.sidebar.divider()
    st.sidebar.download_button(
        label="📄 Download Completed Report (PDF)",
        data=_REPORT_PDF.read_bytes(),
        file_name="Nilesh_Rathore_Major_Project_Completed.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

stocks_list = fetch_stocks()
stock_symbols = [s["symbol"] for s in stocks_list]

# Mandatory Regulatory Disclaimer Banner on EVERY page (FR-12)
st.title("🛡️ PumpGuard: Quantitative Anomaly Surveillance")
st.warning(f"⚖️ {REGULATORY_DISCLAIMER}")

if selected_page == "Home":
    st.subheader("Overview & Monitored Universe")
    col_intro, col_guide = st.columns([1.3, 1.0])
    with col_intro:
        st.markdown(
            """
            **PumpGuard** is a backend-first quantitative anomaly-detection system for Indian equities (NSE/BSE).
            It computes **11 strictly trailing features** (`shift(1)`), fits a **walk-forward Isolation Forest**
            every 21 trading sessions with a constant 21-day embargo, normalizes outputs to a **0–100 trailing percentile score**,
            and generates **deterministic, grounding-checked explanations** over precomputed database records.
            """
        )
    with col_guide:
        st.info(
            f"**How to read the 0–100 Score:**\n"
            f"- **0 – 75:** Normal trailing price-volume behavior\n"
            f"- **75 – {FROZEN_THRESHOLD}:** Elevated statistical divergence\n"
            f"- **≥ {FROZEN_THRESHOLD}:** Alert threshold crossed (top 1% non-case alert budget)"
        )

    st.markdown("### Monitored Equity Universe")
    if stocks_list:
        df_stocks = pd.DataFrame(stocks_list)
        st.dataframe(df_stocks, use_container_width=True, hide_index=True)
    else:
        st.info("No stocks registered yet. Run the ingestion pipeline first.")

    st.markdown("### Latest Triggered Alerts")
    alerts = fetch_alerts()
    if alerts:
        df_alerts = pd.DataFrame(alerts[:10])[["symbol", "triggered_at", "score", "status", "explanation_text"]]
        st.dataframe(df_alerts, use_container_width=True, hide_index=True)
    else:
        st.info("No alerts recorded yet.")

elif selected_page == "Stock Score & Chart":
    if not stock_symbols:
        st.error("No stocks available in database.")
        st.stop()

    q_sym = st.query_params.get("symbol")
    sym_idx = stock_symbols.index(q_sym) if q_sym in stock_symbols else 0

    col_sel1, col_sel2 = st.columns([1.2, 1.8])
    with col_sel1:
        selected_sym = st.selectbox("Select Stock", stock_symbols, index=sym_idx)
    history_rows = fetch_stock_history(selected_sym)
    df_hist = pd.DataFrame(history_rows)

    if df_hist.empty:
        st.warning(f"No historical price records found for {selected_sym}.")
        st.stop()

    df_hist["date_dt"] = pd.to_datetime(df_hist["date"]).dt.date
    min_d, max_d = df_hist["date_dt"].min(), df_hist["date_dt"].max()
    default_start = max(min_d, max_d - timedelta(days=365))
    with col_sel2:
        date_range = st.date_input("Date Range", value=(default_start, max_d), min_value=min_d, max_value=max_d)

    if isinstance(date_range, tuple) and len(date_range) == 2:
        d_start, d_end = date_range
    else:
        d_start, d_end = default_start, max_d

    score_payload = fetch_stock_score(selected_sym)
    col_gauge, col_exp = st.columns([1.0, 1.3])
    with col_gauge:
        if score_payload:
            st.plotly_chart(render_gauge(float(score_payload["score"]), selected_sym), use_container_width=True)
        else:
            st.info(f"Insufficient history (<81 sessions) to score {selected_sym} under ADR-009.")

    with col_exp:
        if score_payload:
            st.subheader(f"Latest Grounded Assessment ({score_payload['as_of_date']})")
            st.success(score_payload["explanation"])
            top_factors = score_payload.get("top_factors") or []
            if top_factors:
                st.markdown("**Top 3 Contributing Statistical Factors (Deviation Z-Score):**")
                st.dataframe(pd.DataFrame(top_factors), use_container_width=True, hide_index=True)
            with st.expander("Inspect Raw Precomputed JSONB Feature Snapshot"):
                st.json(score_payload.get("feature_snapshot", {}))

    view_df = df_hist[(df_hist["date_dt"] >= d_start) & (df_hist["date_dt"] <= d_end)].copy()
    st.plotly_chart(render_candlestick_chart(view_df, selected_sym), use_container_width=True)

elif selected_page == "Benchmark Case Replay":
    st.subheader("Retrospective SEBI Benchmark Case Replay")
    cases = fetch_cases()
    if not cases:
        st.info("No SEBI cases loaded in database.")
        st.stop()

    case_labels = [f"{c['case_id']} ({c['symbol']})" for c in cases]
    q_case = st.query_params.get("case_id")
    c_idx = next((i for i, c in enumerate(cases) if c["case_id"] == q_case), 0)
    chosen_label = st.selectbox("Select SEBI Enforcement Case", case_labels, index=c_idx)
    case = cases[case_labels.index(chosen_label)]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Symbol", case["symbol"])
    c2.metric("Window", f"{case['window_start']} to {case['window_end']}")
    c3.metric("Evidence Status", str(case.get("evidence_status")))
    c4.metric("Verified Flag", "Verified" if case.get("verified") else "Order Read / Unverified")

    st.info(
        f"**Order Reference:** `{case['order_reference']}`  \n"
        f"**Description:** {case['description']}  \n"
        f"**Caveats:** {case.get('caveats') or 'None recorded'}"
    )

    hist = fetch_stock_history(case["symbol"])
    df_case = pd.DataFrame(hist)
    if df_case.empty:
        st.warning(f"No price history stored for {case['symbol']}.")
        st.stop()

    df_case["date_dt"] = pd.to_datetime(df_case["date"]).dt.date
    w_start = date.fromisoformat(case["window_start"])
    w_end = date.fromisoformat(case["window_end"])
    p_start = date.fromisoformat(case["precursor_start"]) if case.get("precursor_start") else (w_start - timedelta(days=45))
    slice_start = min(p_start, w_start) - timedelta(days=20)
    slice_end = w_end + timedelta(days=15)

    replay_df = df_case[(df_case["date_dt"] >= slice_start) & (df_case["date_dt"] <= slice_end)].reset_index(drop=True)
    if replay_df.empty:
        st.warning("No bars available inside the replay slice.")
        st.stop()

    max_step = len(replay_df)
    step = st.slider("Replay Trading Day (Day-by-Day Window Stepping)", min_value=5, max_value=max_step, value=max_step)
    stepped_df = replay_df.iloc[:step].copy()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.55, 0.45],
        subplot_titles=(f"{case['symbol']} Close Price & Volume", "Precomputed Walk-Forward Anomaly Score (0–100)"),
    )
    fig.add_trace(
        go.Scatter(x=stepped_df["date"], y=stepped_df["close_adj"], mode="lines+markers", name="Adjusted Close"),
        row=1,
        col=1,
    )
    scored_step = stepped_df.dropna(subset=["score"])
    if not scored_step.empty:
        fig.add_trace(
            go.Scatter(x=scored_step["date"], y=scored_step["score"], mode="lines+markers", name="Risk Score", line=dict(color="#1d4ed8")),
            row=2,
            col=1,
        )
        fig.add_hline(y=FROZEN_THRESHOLD, line_dash="dash", line_color="#dc2626", row=2, col=1)
        alerts_in_win = scored_step[
            (scored_step["date_dt"] >= w_start)
            & (scored_step["date_dt"] <= w_end)
            & (scored_step["score"] >= FROZEN_THRESHOLD)
        ]
        if not alerts_in_win.empty:
            first_hit = alerts_in_win.iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=[first_hit["date"]],
                    y=[first_hit["score"]],
                    mode="markers+text",
                    text=[f"First Alert ({first_hit['score']:.2f})"],
                    textposition="bottom center",
                    marker=dict(color="#dc2626", size=12, symbol="star"),
                    name="First Threshold Crossing",
                ),
                row=2,
                col=1,
            )

    fig.add_vrect(x0=str(w_start), x1=str(w_end), fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, annotation_text="SEBI Window")
    fig.update_layout(height=580, margin=dict(l=30, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)

elif selected_page == "Model Comparison":
    st.subheader("Retrospective Evaluation & Baseline Comparison")
    artifact = load_backtest_artifact()
    if not artifact:
        st.warning("No backtest artifact found at data/artifacts/backtest_results.json.")
        st.stop()

    if artifact.get("viva_warning"):
        st.info(artifact["viva_warning"])

    pm = artifact["primary_model"]["metrics"]
    sn = artifact["sensitivity_no_embargo"]["metrics"]
    rb = artifact["baselines"]["rule_based_composite"]

    comp_rows = [
        {
            "Model": "Walk-Forward Isolation Forest (E=21)",
            "Case Recall": f"{pm['case_level_recall']*100:.2f}% ({pm['true_positive_cases']}/{pm['denominator_positive_cases']})",
            "Recall 95% Wilson CI": f"[{pm['case_level_recall_wilson_95_ci'][0]*100:.2f}%, {pm['case_level_recall_wilson_95_ci'][1]*100:.2f}%]",
            "Episode Precision": f"{pm['episode_level_precision']*100:.2f}% ({pm['true_positive_episodes']}/{pm['denominator_total_alert_episodes']})",
            "F1 Score": f"{pm['f1_score']:.4f}",
            "FPR / 1,000 Stock-Days": f"{pm['fpr_per_1000_stock_days']:.2f}",
        },
        {
            "Model": "Walk-Forward Isolation Forest (E=0 Sensitivity)",
            "Case Recall": f"{sn['case_level_recall']*100:.2f}% ({sn['true_positive_cases']}/{sn['denominator_positive_cases']})",
            "Recall 95% Wilson CI": f"[{sn['case_level_recall_wilson_95_ci'][0]*100:.2f}%, {sn['case_level_recall_wilson_95_ci'][1]*100:.2f}%]",
            "Episode Precision": f"{sn['episode_level_precision']*100:.2f}% ({sn['true_positive_episodes']}/{sn['denominator_total_alert_episodes']})",
            "F1 Score": f"{sn['f1_score']:.4f}",
            "FPR / 1,000 Stock-Days": f"{sn['fpr_per_1000_stock_days']:.2f}",
        },
        {
            "Model": "Rule-Based Composite Baseline",
            "Case Recall": f"{rb['case_level_recall']*100:.2f}% ({rb['true_positive_cases']}/{rb['denominator_positive_cases']})",
            "Recall 95% Wilson CI": f"[{rb['case_level_recall_wilson_95_ci'][0]*100:.2f}%, {rb['case_level_recall_wilson_95_ci'][1]*100:.2f}%]",
            "Episode Precision": f"{rb['episode_level_precision']*100:.2f}% ({rb['true_positive_episodes']}/{rb['denominator_total_alert_episodes']})",
            "F1 Score": f"{rb['f1_score']:.4f}",
            "FPR / 1,000 Stock-Days": f"{rb['fpr_per_1000_stock_days']:.2f}",
        },
        {
            "Model": "Weak Supervised Logistic Regression",
            "Case Recall": "Degenerate (N=2)",
            "Recall 95% Wilson CI": "N/A",
            "Episode Precision": "N/A",
            "F1 Score": "N/A",
            "FPR / 1,000 Stock-Days": "N/A",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        models_names = ["Isolation Forest (E=21)", "Isolation Forest (E=0)", "Rule-Based Baseline"]
        recalls = [pm["case_level_recall"] * 100, sn["case_level_recall"] * 100, rb["case_level_recall"] * 100]
        fig_r = go.Figure(go.Bar(x=models_names, y=recalls, marker_color=["#2563eb", "#64748b", "#f97316"]))
        fig_r.update_layout(title="Case-Level Recall (%)", yaxis_range=[0, 100], height=350)
        st.plotly_chart(fig_r, use_container_width=True)
    with col_c2:
        fprs = [pm["fpr_per_1000_stock_days"], sn["fpr_per_1000_stock_days"], rb["fpr_per_1000_stock_days"]]
        fig_f = go.Figure(go.Bar(x=models_names, y=fprs, marker_color=["#2563eb", "#64748b", "#f97316"]))
        fig_f.update_layout(title="False Alarms per 1,000 Control Stock-Days", height=350)
        st.plotly_chart(fig_f, use_container_width=True)

    st.caption(f"Config Hash: `{artifact.get('config_hash')}` | Calibration Threshold: `{artifact.get('calibration_report', {}).get('calibrated_threshold')}`")

elif selected_page == "Alerts & Operations":
    st.subheader("Surveillance Alerts")
    alerts = fetch_alerts()
    if alerts:
        df_a = pd.DataFrame(alerts)
        st.dataframe(df_a, use_container_width=True, hide_index=True)
    else:
        st.info("No alerts generated yet.")

    st.subheader("Corporate Actions Registry")
    corp = fetch_corporate_actions()
    if corp:
        st.dataframe(pd.DataFrame(corp), use_container_width=True, hide_index=True)
    else:
        st.info("No corporate actions recorded.")

    st.subheader("Pipeline Ingestion Runs")
    runs = fetch_pipeline_runs()
    if runs:
        st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)
    else:
        st.info("No pipeline runs recorded yet.")
