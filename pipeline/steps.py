"""Entry point for the pipeline steps.

The code used to live in this one file. It is now split by step:

    common.py      shared helpers (guards, session resets)
    report.py      the Markdown analysis report
    load_data.py   Step 0 - Load Data
    eda.py         Step 1 - EDA
    cleaning.py    Step 2 - Cleaning
    features.py    Step 3 - Feature engineering
    clustering.py  Step 4 - Clustering
    results.py     Step 5 - Results
    learn.py       Step 6 - Learn

This file re-exports the step functions, so `from pipeline.steps import step_load`
keeps working for app.py and the tests.
"""

from pipeline.cleaning import step_clean
from pipeline.clustering import (
    _build_model,
    _train_model,
    step_cluster,
)
from pipeline.common import (
    _clear_downstream,
    _need,
    _safe_html,
    _set_new_data,
)
from pipeline.eda import step_eda
from pipeline.features import step_features
from pipeline.learn import step_learn
from pipeline.load_data import step_load
from pipeline.report import generate_report
from pipeline.results import step_results

__all__ = [
    "step_load", "step_eda", "step_clean", "step_features", "step_cluster",
    "step_results", "step_learn", "generate_report", "_need", "_safe_html",
    "_clear_downstream", "_set_new_data", "_build_model",
    "_train_model",
]
