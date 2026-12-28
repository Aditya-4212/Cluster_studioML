"""Step 4 - Clustering: pick an algorithm, set its options and train it.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import (
    DBSCAN,
    AgglomerativeClustering,
    KMeans,
)

from components.ui import (
    explain,
    action_row,
    nav_buttons,
    recovery_panel,
    show_chart,
    section,
)
from config.settings import (
    AGGLOMERATIVE_MAX_ROWS,
    ALGO_INFO,
    SCALER_OPTIONS,
)
from pipeline.common import _safe_html
from pipeline.scoring import build_pipeline
from utils.charts import k_distance_chart, k_distances
from utils.data import (
    fit_preparation,
    preprocess_X,
)
from utils.metrics import compute_all_metrics

# ============================================================
# STEP 4 — CLUSTERING
# ============================================================

def step_cluster() -> None:
    df = st.session_state.df_engineered if st.session_state.df_engineered is not None else st.session_state.df_clean
    if df is None:
        st.warning("Complete previous steps first.")
        st.stop()

    # ── Warn if skipped cleaning ──
    if not st.session_state.get("preprocessing_done"):
        st.markdown(
            '<div class="warn-box"><strong>Cleaning step skipped.</strong> '
            'Results may be unreliable for datasets with text columns, missing values, '
            'or very different numeric scales. Consider going back to run Step 3 first.</div>',
            unsafe_allow_html=True,
        )

    # ── Warn if only 1 column ──
    if len(df.columns) < 2:
        st.error("Need at least 2 columns to cluster. Go back to Feature Engineering and select more features.")
        st.stop()

    explain(
        "What happens in this step?",
        "Clustering is <strong>unsupervised machine learning</strong> — unlike classification, "
        "we don't predict a known label. Instead, the algorithm discovers natural groups in the data "
        "based on similarity. Points that are close together in feature space end up in the same cluster. "
        "You choose the algorithm and its settings; the algorithm finds the groups automatically. "
        "Try more than one algorithm or setting and compare the scores in the Results step.",
        kind="learn",
    )

    section("Choose your algorithm")
    algo = st.selectbox("Algorithm", list(ALGO_INFO.keys()), key="algo_select")
    info = ALGO_INFO[algo]

    st.markdown(
        f'<div class="algo">'
        f'<div><div class="algo-name">{_safe_html(info["level"])} level</div>'
        f'<div class="algo-text">{info["desc"]}</div></div>'
        f'<div><div class="algo-name">Best when you have</div>'
        f'<div class="algo-text">{info["best"]}</div></div>'
        f'<div><div class="algo-name">Struggles with</div>'
        f'<div class="algo-text">{info["worst"]}</div></div></div>',
        unsafe_allow_html=True,
    )

    section("Hyperparameters")
    params = _algo_params_ui(algo, df)
    scaler_c = st.selectbox(
        "Scaler",
        SCALER_OPTIONS,
        index=_scaler_index(),
        key="c_scaler",
        help="Starts from the scaler chosen in the Clean step.",
    )

    reduction_c = st.selectbox(
        "Visualisation",
        ["PCA", "t-SNE"],
        key="c_red",
    )

    st.session_state["reduction"] = reduction_c

    if st.button("Train model", type="primary", key="train_manual"):
        _train_model(df, algo, params, scaler_c)

    # The outcome stays on the page, with the way on to the results
    if st.session_state.get("clustering_done", False):
        found = st.session_state.metrics
        n = found.get("Clusters", "?")
        text = f"{st.session_state.model_name} trained. It found {n} cluster{'' if n == 1 else 's'}"
        if "Silhouette ↑" in found:
            text += f", with a silhouette score of {found['Silhouette ↑']}"
        st.success(text + ".")
        if action_row("View results", "goto_results_1", back_step=3, back_label="Features"):
            st.session_state.step = 5
            st.rerun()
    else:
        nav_buttons(back_step=3, back_label="Features", show_proceed=False)

    recovery_panel(4)


def _scaler_index() -> int:
    """Index of the scaler chosen in the Clean step, so the Cluster step starts from it."""
    chosen = st.session_state.get("scaler", "StandardScaler")
    return SCALER_OPTIONS.index(chosen) if chosen in SCALER_OPTIONS else 0


def _algo_params_ui(algo: str, df: pd.DataFrame) -> dict:
    params: dict = {}
    if algo == "KMeans":
        c1, c2, c3 = st.columns(3)
        params["n_clusters"] = c1.slider("Clusters (k)", 2, 15, 3, key="km_k")
        params["init"]       = c2.selectbox("Init", ["k-means++", "random"], key="km_init")
        params["max_iter"]   = c3.slider("Max iterations", 100, 1000, 300, step=50, key="km_iter")
        explain("KMeans Parameters",
                "<strong>k</strong>: the number of clusters you expect. Use the Elbow and Silhouette "
                "charts in Step 6 Results to tune this. "
                "<strong>k-means++</strong>: a smarter initialisation method that spreads starting "
                "centres apart — almost always better than random. "
                "<strong>max_iter</strong>: how many reassignment cycles the algorithm runs. "
                "300 is almost always sufficient.", kind="learn")
    elif algo == "DBSCAN":
        curve = _eps_curve(df)
        # With many columns the distances grow, so the slider reaches past 3 when it has to.
        top = max(3.0, _round_eps(curve[1] * 1.5)) if curve else 3.0
        if st.session_state.get("db_eps", 0.5) > top:
            st.session_state.db_eps = top
        c1, c2 = st.columns(2)
        params["eps"]         = c1.slider("ε (epsilon)", 0.05, top, 0.5, step=0.05, key="db_eps")
        params["min_samples"] = c2.slider("Min Samples", 2, 30, 5, key="db_min")
        if curve:
            _eps_help(curve, params)
        explain("DBSCAN Parameters",
                "<strong>ε (epsilon)</strong>: the maximum distance between two points for them to "
                "be considered neighbours. Too small = everything becomes noise. Too large = clusters merge. "
                "A good starting point: the bend in the distance chart above (each point's distance to "
                "its nearest neighbours, sorted). "
                "<strong>min_samples</strong>: how many neighbours a point needs to be a 'core point'. "
                "Rule of thumb: set to 2 × number of features.", kind="learn")
    elif algo == "Agglomerative":
        c1, c2 = st.columns(2)
        params["n_clusters"] = c1.slider("Clusters", 2, 15, 3, key="agg_k")
        params["linkage"]    = c2.selectbox("Linkage", ["ward", "complete", "average", "single"], key="agg_link")
        explain("Agglomerative Parameters",
                "<strong>ward</strong>: merges clusters that minimise the increase in total within-cluster "
                "variance. Usually the best choice. "
                "<strong>complete</strong>: merges clusters based on their maximum pairwise distance — "
                "tends to produce compact, similarly-sized clusters. "
                "<strong>average</strong>: uses the mean of all pairwise distances. "
                "<strong>single</strong>: uses the minimum distance — can create long chain-like clusters.", kind="learn")
    return params


def _round_eps(value: float) -> float:
    """To the slider's steps of 0.05."""
    return max(0.05, round(round(value / 0.05) * 0.05, 2))


def _eps_curve(df: pd.DataFrame):
    """The sorted distances and the suggested ε, on the data exactly as DBSCAN will see it."""
    scaler = st.session_state.get("c_scaler") or SCALER_OPTIONS[_scaler_index()]
    try:
        X = preprocess_X(df, scaler, st.session_state.get("imputer", "Mean"))
        return k_distances(X, st.session_state.get("db_min", 5))
    except ValueError:
        return None      # the reason is shown when the model is trained


def _use_eps(value: float) -> None:
    st.session_state.db_eps = value


def _eps_help(curve: tuple, params: dict) -> None:
    dist, bend = curve
    suggested = _round_eps(bend)
    core = float((dist <= params["eps"]).mean())
    show_chart(
        k_distance_chart(dist, params["min_samples"], params["eps"], bend), "epsilon_distance",
        f"Where the curve turns sharply upwards, rows stop having close neighbours. A good ε is just past that bend: about "
        f"{suggested:.2f} here (red dot). With your ε, {core:.0%} of rows sit in a dense area. Compare a few values around it.",
    )
    st.button(f"Use ε = {suggested:.2f}", key="use_eps", on_click=_use_eps, args=(suggested,),
              disabled=abs(params["eps"] - suggested) < 0.001)


def _build_model(algo: str, params: dict):
    """Instantiate sklearn model from algo name + params dict (no eval() used)."""
    if algo == "KMeans":
        return KMeans(
            n_clusters=params.get("n_clusters", 3),
            init=params.get("init", "k-means++"),
            max_iter=params.get("max_iter", 300),
            random_state=42, n_init="auto",
        )
    elif algo == "DBSCAN":
        return DBSCAN(
            eps=params.get("eps", 0.5),
            min_samples=params.get("min_samples", 5),
        )
    elif algo == "Agglomerative":
        return AgglomerativeClustering(
            n_clusters=params.get("n_clusters", 3),
            linkage=params.get("linkage", "ward"),
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")


def _train_model(df: pd.DataFrame, algo: str, params: dict, scaler: str) -> None:
    if algo == "Agglomerative" and len(df) > AGGLOMERATIVE_MAX_ROWS:
        st.error(
            f"Agglomerative clustering is limited to {AGGLOMERATIVE_MAX_ROWS:,} rows, because its memory "
            f"use grows with the square of the row count. Your data has {len(df):,} rows. "
            "Try KMeans or DBSCAN, or work with a sample of your data."
        )
        return
    try:
        with st.spinner(f"Training {algo}… this may take a moment for large datasets."):
            X, prepare = fit_preparation(df, scaler, st.session_state.get("imputer", "Mean"))
            n_distinct = len(np.unique(X, axis=0))
            if algo in ("KMeans", "Agglomerative") and params.get("n_clusters", 0) > n_distinct:
                st.warning(
                    f"You asked for {params['n_clusters']} clusters, but the data has only "
                    f"{n_distinct} distinct rows, so some clusters will be empty or identical."
                )
            model  = _build_model(algo, params)
            labels = model.fit_predict(X)
            st.session_state.X_processed    = X
            st.session_state.model          = model
            st.session_state.pipeline       = build_pipeline(prepare, model, X, labels)
            st.session_state.model_name     = algo
            st.session_state.model_scaler   = scaler
            st.session_state.labels         = labels
            st.session_state.metrics        = compute_all_metrics(X, labels)
            st.session_state.clustering_done = True

    except Exception as e:
        st.error(f"Training failed: {_safe_html(e)}")
        st.caption("Tip: try a different algorithm, fewer clusters, or go back to adjust your features.")
