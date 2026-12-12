"""Intelligent Traffic Monitoring System - run with:  streamlit run app.py"""
import streamlit as st

from config import settings as cfg

st.set_page_config(page_title=cfg.APP_TITLE.title(), page_icon="🚦", layout="wide")

from ui import dashboard, styles  # noqa: E402  (after set_page_config)

styles.inject()
dashboard.run()
