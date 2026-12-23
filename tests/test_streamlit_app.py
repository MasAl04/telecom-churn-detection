"""Headless UI smoke tests for the multi-page Streamlit dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "Streamlit" / "app.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAGES = [
    ("app_pages/overview.py", "Overview"),
    ("app_pages/data_explorer.py", "Data explorer"),
    ("app_pages/model_performance.py", "Model performance"),
    ("app_pages/retention_sim.py", "Retention simulator"),
    ("app_pages/predict.py", "Churn prediction"),
]


def test_all_dashboard_pages_render():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Overview"

    for page, title in PAGES[1:]:
        at.switch_page(page).run(timeout=30)
        assert not at.exception, f"{page} raised: {at.exception}"
        assert at.title[0].value == title


def test_segment_selector_updates_segment_table():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.switch_page("app_pages/data_explorer.py").run(timeout=30)
    assert not at.exception

    at.selectbox(key="eda_segment").select("InternetService").run(timeout=30)
    assert not at.exception
    assert at.dataframe[0].value.iloc[:, 0].tolist() == ["DSL", "Fiber optic", "No"]


def test_threshold_slider_updates_test_metrics():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.switch_page("app_pages/model_performance.py").run(timeout=30)
    assert not at.exception

    before = at.metric[0].value
    at.slider(key="perf_threshold").set_value(0.5).run(timeout=30)
    assert not at.exception
    assert at.metric[0].value != before


def test_single_customer_prediction_renders_result():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.switch_page("app_pages/predict.py").run(timeout=30)
    assert not at.exception

    at.button[0].click().run(timeout=30)
    assert not at.exception
    labels = [metric.label for metric in at.metric]
    assert labels == ["Churn probability", "Risk band", "Action"]


def test_addons_follow_internet_service():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.switch_page("app_pages/predict.py").run(timeout=30)
    assert not at.exception

    at.selectbox(key="f_internet").select("No").run(timeout=30)
    assert not at.exception
    for key in (
        "f_security",
        "f_backup",
        "f_protection",
        "f_support",
        "f_tv",
        "f_movies",
    ):
        box = at.selectbox(key=key)
        assert box.value == "No internet service"
        assert box.options == ["No internet service"]
        assert box.disabled

    at.selectbox(key="f_internet").select("Fiber optic").run(timeout=30)
    assert not at.exception
    box = at.selectbox(key="f_security")
    assert box.value == "No"
    assert box.options == ["No", "Yes"]
    assert not box.disabled


def test_multiple_lines_follows_phone_service():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.switch_page("app_pages/predict.py").run(timeout=30)
    assert not at.exception

    at.selectbox(key="f_phone").select("No").run(timeout=30)
    assert not at.exception
    box = at.selectbox(key="f_multiple")
    assert box.value == "No phone service"
    assert box.options == ["No phone service"]
    assert box.disabled

    at.selectbox(key="f_phone").select("Yes").run(timeout=30)
    assert not at.exception
    box = at.selectbox(key="f_multiple")
    assert box.value == "No"
    assert box.options == ["No", "Yes"]
    assert not box.disabled
