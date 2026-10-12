"""Streamlit interactive dashboard entrypoint for PumpGuard."""

import streamlit as st

from app.core.constants import REGULATORY_DISCLAIMER

st.set_page_config(
    page_title="PumpGuard | Anomaly Risk Surveillance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🛡️ PumpGuard Surveillance Platform")
st.caption(
    "Quantitative Anomaly Detection for Indian Equities | Retrospective SEBI Benchmark Validation"
)

# Regulatory Disclaimer Banner
st.warning(f"⚖️ {REGULATORY_DISCLAIMER}")

st.info("System initialized. Dashboard modules will be loaded in subsequent phases.")
