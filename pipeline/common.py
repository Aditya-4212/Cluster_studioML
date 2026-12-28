"""Shared helpers used by every step: guards and session resets.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import html as _html
from copy import deepcopy

import streamlit as st

from components.ui import (
    _reset_from_step,
)
from config.settings import (
    DATA_WIDGET_KEYS,
)
from utils.data import blank_infinite

# ── Shared helpers ───────────────────────────────────────────

def _need(key: str, msg: str = "Complete the previous step first.") -> None:
    if st.session_state.get(key) is None:
        st.warning(msg)
        st.stop()


def _safe_html(value) -> str:
    return _html.escape(str(value))


def _clear_downstream() -> None:
    """Drop everything built from data that has just changed (features, model, results)."""
    resets = [
        ("df_engineered", None), ("engineering_done", False),
        ("X_processed", None), ("labels", None), ("model", None), ("pipeline", None),
        ("model_name", ""), ("model_scaler", ""), ("metrics", {}), ("clustering_done", False),
    ]
    for key, value in resets:
        st.session_state[key] = deepcopy(value)


def _set_new_data(df) -> None:
    """Store a loaded dataset. A different dataset makes the old cleaning, features and
    results out of date, so they are cleared. Re-running with the same file changes nothing."""
    df = blank_infinite(df)
    current = st.session_state.get("df_raw")
    if current is None or not df.equals(current):
        _reset_from_step(2)
        st.session_state.eda_done = False
        # Choices that refer to the old columns no longer have options to match.
        for key in DATA_WIDGET_KEYS:
            st.session_state.pop(key, None)
    st.session_state.df_raw = df


# ── Report generator ─────────────────────────────────────────

