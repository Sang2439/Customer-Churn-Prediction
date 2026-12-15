"""Điểm khởi chạy dashboard: ``streamlit run app/streamlit_app.py`` (chạy từ thư mục gốc dự án)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.pages import behavior_mining, churn_prediction, overview, segmentation  # noqa: E402

st.set_page_config(page_title="Customer Churn & Behavior Mining", page_icon="📊", layout="wide")

navigation = st.navigation([
    st.Page(overview.render, title="Overview", icon="🏠", url_path="overview", default=True),
    st.Page(segmentation.render, title="Segmentation", icon="🧩", url_path="segmentation"),
    st.Page(behavior_mining.render, title="Behavior Mining", icon="🛒", url_path="behavior-mining"),
    st.Page(churn_prediction.render, title="Prediction & Insights", icon="🎯", url_path="prediction"),
])
navigation.run()
