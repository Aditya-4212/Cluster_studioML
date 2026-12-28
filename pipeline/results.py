"""Step 5 - Results: cluster map, profiles, sweeps and downloads.

This file is one part of the pipeline. Shared helpers live in common.py."""

from __future__ import annotations

import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from components.ui import (
    nav_buttons,
    show_chart,
    shown_color,
    explain,
    metric_strip,
    recovery_panel,
    section,
)
from config.settings import (
    SWEEP_MAX_ROWS,
    TSNE_MAX_ROWS,
)
from pipeline.common import _safe_html
from pipeline.explain import best_k_from, chart_notes, closest_sentence, explain_result, stability_by_cluster
from pipeline.html_report import build_html_report
from pipeline.report import generate_report
from pipeline.scoring import model_bytes, model_details, model_package, prepare_rows, unseen_values
from pipeline.stability import check_stability
from utils.charts import (
    cluster_bar,
    cluster_color,
    cluster_heatmap,
    cluster_name,
    cluster_pie,
    elbow_chart,
    feature_importance_chart,
    radar_profile,
    scatter_clusters,
    scatter_matrix,
    silhouette_sweep,
)
from utils.data import (
    load_csv,
    reduce_2d,
)

# ============================================================
# STEP 5 — RESULTS
# ============================================================

def step_results() -> None:

    df_src = st.session_state.get("df_engineered")
    if df_src is None:
        df_src = st.session_state.get("df_clean")
    if df_src is None:
        df_src = st.session_state.get("df_raw")

    if df_src is None:
        st.warning("Run clustering first.")
        st.stop()

    X      = st.session_state.X_processed
    labels = st.session_state.labels
    metrics = st.session_state.metrics

    if labels is None or X is None:
        st.warning("Run clustering first.")
        st.stop()

    df_r = df_src.reset_index(drop=True).copy()

    if len(df_r) != len(labels):
        df_fallback = st.session_state.get("df_clean")
        if df_fallback is None:
            df_fallback = st.session_state.get("df_raw")
        if df_fallback is not None and len(df_fallback) == len(labels):
            df_r = df_fallback.reset_index(drop=True).copy()
        else:
            st.error("Row count mismatch between data and cluster labels. Please re-run clustering.")
            st.stop()

    df_r["Cluster"] = labels
    model_name = st.session_state.model_name

    # ── Score strip ──
    metric_strip(metrics, model_name)

    if metrics.get("Noise pts", 0) > 0:
        st.markdown(
            f'<div class="warn-box"><strong>{metrics["Noise pts"]} noise points</strong> '
            f'(DBSCAN label -1) — these are outliers not assigned to any cluster. '
            f'They are excluded from metric calculations.</div>',
            unsafe_allow_html=True,
        )

    explain(
        "How to read the scores?",
        "<strong>Silhouette Score</strong> (−1 to +1): measures how well each point fits its cluster "
        "vs neighbouring clusters. Above 0.5 indicates strong, well-separated clusters. "
        "Above 0.7 is excellent. Negative values suggest points may be mis-assigned. "
        "<strong>Davies-Bouldin</strong>: lower is better. It measures the average ratio of "
        "within-cluster scatter to between-cluster distance. "
        "<strong>Calinski-Harabasz</strong>: higher is better. Measures how dense and well-separated "
        "clusters are relative to each other. Use all three together — no single metric tells the full story.",
        kind="learn",
    )

    reduction = st.session_state.get("reduction", "PCA")
    if reduction == "t-SNE" and len(X) > TSNE_MAX_ROWS:
        st.info(f"t-SNE is slow on more than {TSNE_MAX_ROWS:,} rows, so the map uses PCA instead.")
        reduction = "PCA"

    # ── Work out every chart and the explanation once, for the tabs and the report ──
    with st.spinner(f"Computing {reduction} projection…"):
        X2d = reduce_2d(X, reduction)
    X_sweep = X
    if len(X) > SWEEP_MAX_ROWS:
        sample_idx = np.random.default_rng(42).choice(len(X), SWEEP_MAX_ROWS, replace=False)
        X_sweep = X[np.sort(sample_idx)]
    max_k = st.session_state.get("elbow_max_k", 10)
    k_max = max(3, min(max_k, len(X_sweep) - 1))  # K cannot exceed the number of rows
    fig_elbow, fig_sweep = elbow_chart(X_sweep, k_max), silhouette_sweep(X_sweep, k_max)
    best_k = best_k_from(fig_sweep)
    model = st.session_state.model
    with st.spinner("Checking whether the same groups come back…"):
        stability = check_stability(X, labels, model, repr(model)) if model is not None else None
    result = explain_result(df_r, metrics, st.session_state, best_k, stability)
    notes = chart_notes(df_r, X, labels, reduction, best_k)

    num_cols = [c for c in df_r.select_dtypes(include=np.number).columns if c != "Cluster"]
    means = df_r.groupby("Cluster")[num_cols].mean().round(3) if num_cols else None
    map_title = f"Cluster map ({reduction})"
    fig_bar, fig_pie = cluster_bar(labels), cluster_pie(labels)
    fig_radar, fig_imp = radar_profile(df_r), feature_importance_chart(df_r)
    fig_heat, fig_pair = cluster_heatmap(df_r), scatter_matrix(df_r)

    tab_sum, tab_sc, tab_dist, tab_prof, tab_heat, tab_elbow, tab_new, tab_exp = st.tabs([
        "Summary", "Scatter", "Distribution", "Profiles",
        "Heatmap", "Elbow / Sweep", "New data", "Export"
    ])

    with tab_sum:
        _summary(result)

    with tab_sc:
        hover_col = st.selectbox("Hover column", ["None"] + num_cols, key="hover")
        hover_s = (
            df_r[hover_col].reset_index(drop=True)
            if hover_col != "None" and len(df_r) == len(X2d)
            else None
        )
        show_chart(scatter_clusters(X2d, labels, map_title, hover_s), "cluster_map", notes["map"])

    with tab_dist:
        c1, c2 = st.columns(2)
        with c1:
            show_chart(fig_bar, "cluster_sizes", notes.get("sizes"))
        with c2:
            show_chart(fig_pie, "cluster_share")

    with tab_prof:
        if fig_radar:
            show_chart(fig_radar, "cluster_profiles", notes["radar"])
        if fig_imp:
            show_chart(fig_imp, "separating_features", notes.get("importance"))
        if means is not None:
            section("Mean values by cluster")
            st.dataframe(means, use_container_width=True)

    with tab_heat:
        if fig_heat:
            show_chart(fig_heat, "cluster_heatmap", notes["heatmap"])
        if fig_pair:
            show_chart(fig_pair, "feature_pairs", notes["pairs"])

    with tab_elbow:
        st.slider("Max K", 3, 15, 10, key="elbow_max_k")
        if len(X) > SWEEP_MAX_ROWS:
            st.caption(f"The K sweeps use a random sample of {SWEEP_MAX_ROWS:,} of the {len(X):,} rows, to keep them fast.")
        c1, c2 = st.columns(2)
        with c1:
            show_chart(fig_elbow, "elbow_curve", notes["elbow"])
        with c2:
            show_chart(fig_sweep, "silhouette_by_k", notes["silhouette"])
        explain(
            "How to use these charts?",
            "<strong>Elbow chart</strong>: plots inertia (within-cluster sum of squares) vs K. "
            "The 'elbow' — the point where the curve bends and improvement slows — is a good K. "
            "If no clear elbow exists, the data may not have strong natural clusters. "
            "<strong>Silhouette sweep</strong>: plots the Silhouette Score for each K. "
            "Pick the K with the highest peak. Always use both charts together for a more reliable decision.",
            kind="learn",
        )

    with tab_new:
        _new_data(df_src)

    with tab_exp:
        charts = [
            ("cluster_map", scatter_clusters(X2d, labels, map_title), notes["map"]),
            ("cluster_sizes", fig_bar, notes.get("sizes", "")),
            ("cluster_share", fig_pie, "The same sizes as a share of all rows."),
            ("cluster_profiles", fig_radar, notes["radar"]),
            ("separating_features", fig_imp, notes.get("importance", "")),
            ("cluster_heatmap", fig_heat, notes["heatmap"]),
            ("feature_pairs", fig_pair, notes["pairs"]),
            ("elbow_curve", fig_elbow, notes["elbow"]),
            ("silhouette_by_k", fig_sweep, notes["silhouette"]),
        ]
        charts = [c for c in charts if c[1] is not None]
        report_md = generate_report(df_r, metrics, model_name)
        table = means.rename(index=cluster_name).reset_index() if means is not None else None

        section("Reports")
        st.caption(
            f"The report with diagrams holds the summary, all {len(charts)} diagrams and the tables in one file. "
            "Open it in any browser, even offline. Its “Save all diagrams” button gives you every diagram as a PNG."
        )
        c1, c2, _ = st.columns([1.3, 1, 1])
        with c1:
            st.download_button(
                "Report with diagrams (.html)",
                build_html_report(result, metrics, model_name, charts, table).encode(),
                "clustering_report.html", "text/html", type="primary",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "Full Report (.md)",
                report_md.encode(),
                "analysis_report.md",
                "text/markdown",
                use_container_width=True,
                help="The same analysis as plain text, for any text editor.",
            )

        section("Data")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.download_button(
                "Clustered CSV",
                df_r.to_csv(index=False).encode(),
                "clustered_data.csv", "text/csv",
                use_container_width=True,
            )
        with c2:
            if num_cols:
                st.download_button(
                    "Stats Summary",
                    df_r.groupby("Cluster")[num_cols].describe().to_csv().encode(),
                    "cluster_summary.csv", "text/csv",
                    use_container_width=True,
                )
        with c3:
            st.download_button(
                "Metrics CSV",
                pd.DataFrame([metrics]).to_csv(index=False).encode(),
                "metrics.csv", "text/csv",
                use_container_width=True,
            )
        section("Model")
        pipeline = st.session_state.get("pipeline")
        if pipeline is not None:
            st.caption(
                "Both hold the whole model: filling gaps, scaling, encoding and clustering. The package adds a small "
                "script, predict.py, that puts the rows of a new CSV into these clusters without this app."
            )
            c1, c2, _ = st.columns([1.3, 1, 1])
            with c1:
                st.download_button(
                    "Model package (.zip)", model_package(pipeline, _details(df_src)),
                    "cluster_model.zip", "application/zip", use_container_width=True,
                )
            with c2:
                st.download_button(
                    "Model (.joblib)", model_bytes(pipeline), "model.joblib", use_container_width=True,
                )
        elif model is not None:
            buf = io.BytesIO()
            joblib.dump(model, buf)
            st.caption("This is the fitted algorithm only. It cannot place new rows.")
            st.download_button("Model (.joblib)", buf.getvalue(), "model.joblib")

        # ── Report preview ──
        with st.expander("Preview Full Report"):
            st.markdown(report_md)

    nav_buttons(back_step=4, back_label="Clustering", show_proceed=False, back_key="results_back")
    recovery_panel(5)


def _summary(result: dict) -> None:
    """The result in plain words. Column names come from the user's file, so all text is escaped."""
    title, text = result["verdict"]
    st.markdown(
        f'<div class="lead">{_safe_html(title)}</div><div class="lead-text">{_safe_html(text)}</div>',
        unsafe_allow_html=True,
    )

    if result["clusters"]:
        section("What each cluster is like")
        rows = "".join(
            f'<div class="group"><div>'
            f'<div class="group-title"><span style="background:{shown_color(cluster_color(c["label"]))}"></span>{cluster_name(c["label"])}</div>'
            f'<div class="group-name">{_safe_html(c["name"])}</div>'
            f'<div class="group-size">{c["size"]:,} rows ({c["share"]:.0%})</div></div>'
            f'<ul>{"".join(f"<li>{_safe_html(p)}</li>" for p in c["points"])}</ul></div>'
            for c in result["clusters"]
        )
        st.markdown(rows, unsafe_allow_html=True)
        closest = closest_sentence(result["closest"])
        if closest:
            st.markdown(f'<div class="insight">{_safe_html(closest)}</div>', unsafe_allow_html=True)

    section("Do the groups come back?")
    head, text = result["stability"]
    st.markdown(
        f'<div class="note"><strong>{_safe_html(head)}.</strong> {_safe_html(text)} '
        f'{_safe_html(stability_by_cluster(result["stability_share"]))}</div>',
        unsafe_allow_html=True,
    )

    if result["cautions"]:
        section("What to be careful about")
        items = "".join(f"<li>{_safe_html(t)}</li>" for t in result["cautions"])
        st.markdown(f'<div class="warn-box"><ul>{items}</ul></div>', unsafe_allow_html=True)

    section("How this result was made")
    steps = "".join(f"<div>{_safe_html(a)}</div><div>{_safe_html(b)}</div>" for a, b in result["recipe"])
    st.markdown(f'<div class="recipe">{steps}</div>', unsafe_allow_html=True)


def _details(df_used: pd.DataFrame) -> dict:
    """The model's description for the download and for checking new rows."""
    state = st.session_state
    return model_details(df_used, state.get("feature_recipes") or {}, {
        "algorithm": state.model_name, "scaler": state.model_scaler,
        "settings": {k: v for k, v in state.model.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))},
        "trained_on_rows": len(df_used), "clusters": state.metrics.get("Clusters"),
        "silhouette": state.metrics.get("Silhouette ↑"),
    })


def _new_data(df_used: pd.DataFrame) -> None:
    """Upload new rows and see which cluster each one belongs to."""
    section("Put new rows into these clusters")
    pipeline = st.session_state.get("pipeline")
    if pipeline is None:
        st.info("Train a model that finds at least one cluster first.")
        return
    details = _details(df_used)
    st.caption("The new rows are prepared exactly like the training data, then each one gets a cluster. The model does not change.")
    st.markdown(f'<div class="note">Your CSV needs these columns: <strong>{_safe_html(", ".join(details["columns_needed"]))}</strong>. '
                'Others are kept but not used.</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("CSV with new rows", type=["csv"], key=f"new_rows_{st.session_state.uploader_nonce}")
    if not uploaded:
        return
    try:
        rows = load_csv(uploaded)
        ready = prepare_rows(rows, details)
        placed = pipeline.predict(ready)
    except ValueError as e:
        st.error(str(e))
        return
    out = rows.copy()
    out["Cluster"] = placed
    counts = pd.Series(placed).value_counts().sort_index()
    st.success(f"{len(out):,} rows placed: " + ", ".join(
        f"{n:,} {'as noise' if c == -1 else 'in ' + cluster_name(c)}" for c, n in counts.items()) + ".")
    unseen = unseen_values(ready, df_used)
    if unseen:
        st.warning("Values the model has not seen are ignored: "
                   + "; ".join(f"{c}: {', '.join(v[:5])}" for c, v in unseen.items()) + ".")
    blanks = int(ready.isna().sum().sum())
    if blanks:
        st.caption(f"{blanks:,} missing values were filled the same way as in training.")
    st.dataframe(out.head(100), use_container_width=True, hide_index=True)
    st.download_button("Download with clusters (.csv)", out.to_csv(index=False).encode(), "new_rows_clustered.csv", "text/csv", key="new_rows_download")
