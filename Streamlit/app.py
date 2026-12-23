"""Telecom churn dashboard entry point.

Run from the project root:

    streamlit run Streamlit/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _path in (str(APP_DIR), str(ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

st.set_page_config(
    page_title="Telecom churn",
    page_icon=":material/analytics:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Overview",
            icon=":material/home:",
            default=True,
        ),
        st.Page(
            "app_pages/data_explorer.py",
            title="Data explorer",
            icon=":material/database:",
        ),
        st.Page(
            "app_pages/model_performance.py",
            title="Model performance",
            icon=":material/analytics:",
        ),
        st.Page(
            "app_pages/retention_sim.py",
            title="Retention simulator",
            icon=":material/savings:",
        ),
        st.Page(
            "app_pages/predict.py",
            title="Churn prediction",
            icon=":material/online_prediction:",
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
