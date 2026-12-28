# ============================================================
# utils/charts.py
# Every Plotly figure used in the app. Figures are built in the light colours;
# components.ui.show_chart() swaps them for the dark ones when dark mode is on.
# ============================================================

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from config.settings import (
    AXIS, COLORS, GRID, INK, MUTED, NEUTRAL, NOISE, PLOTLY_THEME, SURFACE,
)

# After eight clusters the colours repeat, so the marker shape changes as well.
SYMBOLS = ["circle", "diamond", "square", "cross"]


# ── Shared helpers ──────────────────────────────────────────

def cluster_name(label) -> str:
    return "Noise" if int(label) == -1 else f"Cluster {int(label)}"


def cluster_color(label) -> str:
    """A cluster keeps its colour in every chart. Noise is always grey."""
    return NOISE if int(label) == -1 else COLORS[int(label) % len(COLORS)]


def _cluster_order(labels) -> list:
    """Cluster 0, 1, 2 ... with noise last."""
    found = sorted({int(v) for v in np.asarray(labels)})
    return [v for v in found if v != -1] + ([-1] if -1 in found else [])


def _finish(fig, title: str, height: int, legend_items: int = 0, x: str = "", y: str = ""):
    """The same title, margins, axes and legend for every chart."""
    side = legend_items > 6
    legend = (dict(orientation="v", x=1.02, y=1, xanchor="left", yanchor="top") if side
              else dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom"))
    fig.update_layout(
        **PLOTLY_THEME, height=height, showlegend=legend_items > 1,
        title=dict(text=title, x=0, xref="container", xanchor="left", y=1, yref="container",
                   yanchor="top", pad=dict(t=10, l=8), font=dict(size=16, color=INK)),
        margin=dict(l=8, r=16, t=80 if legend_items > 1 and not side else 48, b=8),
        legend=dict(**legend, title=dict(text=""), font=dict(size=13, color=INK),
                    itemsizing="constant"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK, size=13)),
        coloraxis=dict(colorbar=dict(thickness=10, outlinewidth=0, title="", len=0.9)),
    )
    axis = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True,
                tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=13))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    if x:
        fig.update_xaxes(title_text=x)
    if y:
        fig.update_yaxes(title_text=y)
    return fig


# ── Cluster map ─────────────────────────────────────────────

def scatter_clusters(X2d: np.ndarray, labels, title: str = "Cluster Map", hover_series=None):
    arr = np.asarray(labels).astype(int)
    order = _cluster_order(arr)
    fig = go.Figure()
    for lab in order:
        mask = arr == lab
        extra = ""
        custom = None
        if hover_series is not None:
            custom = np.asarray(hover_series)[mask]
            extra = f"<br>{hover_series.name}: %{{customdata}}"
        fig.add_trace(go.Scatter(
            x=X2d[mask, 0], y=X2d[mask, 1], mode="markers", name=cluster_name(lab),
            customdata=custom,
            hovertemplate=f"{cluster_name(lab)}{extra}<extra></extra>",
            marker=dict(size=8, opacity=0.85, color=cluster_color(lab),
                        symbol="x-thin-open" if lab == -1 else SYMBOLS[lab // len(COLORS) % len(SYMBOLS)],
                        line=dict(width=1, color=NOISE if lab == -1 else SURFACE)),
        ))
    return _finish(fig, title, 500, max(2, len(order)))


# ── Cluster sizes and share ─────────────────────────────────

def _cluster_counts(labels):
    arr = np.asarray(labels).astype(int)
    order = _cluster_order(arr)
    return order, [int((arr == lab).sum()) for lab in order]


def cluster_bar(labels, title: str = "Cluster sizes"):
    order, counts = _cluster_counts(labels)
    fig = go.Figure(go.Bar(
        x=[cluster_name(v) for v in order], y=counts, text=counts, textposition="outside",
        cliponaxis=False, marker=dict(color=[cluster_color(v) for v in order]),
        hovertemplate="%{x}: %{y} rows<extra></extra>",
    ))
    _finish(fig, title, 340, y="Rows")
    fig.update_layout(bargap=0.35)
    fig.update_xaxes(showgrid=False)
    return fig


def cluster_pie(labels):
    order, counts = _cluster_counts(labels)
    fig = go.Figure(go.Pie(
        labels=[cluster_name(v) for v in order], values=counts, hole=0.55, sort=False,
        marker=dict(colors=[cluster_color(v) for v in order], line=dict(color=SURFACE, width=2)),
        texttemplate="%{percent}", textposition="outside", textfont=dict(color=INK),
        hovertemplate="%{label}: %{value} rows (%{percent})<extra></extra>",
    ))
    _finish(fig, "Share of rows", 340, len(order))
    fig.update_layout(margin=dict(t=90, b=32))
    return fig


# ── One feature ─────────────────────────────────────────────

def feature_histogram(df: pd.DataFrame, col: str, nbins: int = 40):
    fig = px.histogram(df, x=col, nbins=nbins, color_discrete_sequence=[COLORS[0]])
    fig.update_traces(marker_line=dict(width=1, color=SURFACE))
    _finish(fig, f"Distribution of {col}", 320, x=col, y="Rows")
    fig.update_xaxes(showgrid=False)
    return fig


def feature_boxplot(df: pd.DataFrame, col: str):
    fig = px.box(df, x=col, color_discrete_sequence=[COLORS[0]])
    _finish(fig, f"Spread of {col}", 320, x=col)
    fig.update_yaxes(showgrid=False, showticklabels=False)
    return fig


def eda_scatter(df: pd.DataFrame, x_col: str, y_col: str, color_col=None):
    n = 0
    data = df
    orders = None
    if color_col is not None:
        data = df.copy()
        data[color_col] = data[color_col].astype(str)
        top = data[color_col].value_counts().index
        n = len(top)
        if n > len(COLORS):  # beyond the palette, the rarest values share one colour
            data.loc[~data[color_col].isin(top[:len(COLORS) - 1]), color_col] = "Other"
            n = len(COLORS)
        orders = {color_col: sorted(data[color_col].unique(), key=lambda v: (v == "Other", v))}
    fig = px.scatter(data, x=x_col, y=y_col, color=color_col, category_orders=orders,
                     color_discrete_sequence=COLORS, opacity=0.75)
    fig.update_traces(marker=dict(size=8, line=dict(width=1, color=SURFACE)))
    return _finish(fig, f"{y_col} against {x_col}", 420, n, x=x_col, y=y_col)


# ── Correlation ─────────────────────────────────────────────

def correlation_heatmap(df: pd.DataFrame):
    corr = df.corr()
    n = len(corr.columns)
    fig = px.imshow(corr, zmin=-1, zmax=1, aspect="auto", text_auto=".2f" if n <= 12 else False,
                    color_continuous_scale=[[0, COLORS[3]], [0.5, NEUTRAL], [1, COLORS[0]]])
    _finish(fig, "Correlation between numeric columns", max(360, 40 * n + 90))
    fig.update_traces(xgap=2, ygap=2, hovertemplate="%{x} and %{y}: %{z:.2f}<extra></extra>")
    fig.update_xaxes(showgrid=False, showline=False)
    fig.update_yaxes(showgrid=False, showline=False)
    return fig


# ── Outliers ────────────────────────────────────────────────

def outlier_scatter(series: pd.Series, z_scores: np.ndarray, col_name: str):
    values = series.to_numpy()
    rows = np.arange(len(values))
    far = np.asarray(z_scores) > 3
    fig = go.Figure()
    for mask, name, color, symbol in [
        (~far, "Within 3 standard deviations", COLORS[0], "circle"),
        (far, "Outlier (|z| > 3)", COLORS[3], "diamond"),
    ]:
        fig.add_trace(go.Scatter(
            x=rows[mask], y=values[mask], mode="markers", name=name,
            hovertemplate="Row %{x}: %{y}<extra></extra>",
            marker=dict(size=7, color=color, symbol=symbol, opacity=0.85),
        ))
    return _finish(fig, f"Outliers in {col_name}", 360, 2, x="Row", y=col_name)


# ── Categories ──────────────────────────────────────────────

def cat_bar(series: pd.Series, col_name: str):
    vc = series.astype(object).where(series.notna(), "(missing)").astype(str).value_counts().head(20)[::-1]
    fig = go.Figure(go.Bar(x=vc.to_numpy(), y=vc.index, orientation="h", text=vc.to_numpy(),
                           textposition="outside", cliponaxis=False, marker=dict(color=COLORS[0]),
                           hovertemplate="%{y}: %{x} rows<extra></extra>"))
    _finish(fig, f"Values in {col_name}", max(260, 34 * len(vc) + 100), x="Rows")
    fig.update_layout(bargap=0.35)
    fig.update_yaxes(showgrid=False, type="category")
    return fig


# ── PCA explained variance ──────────────────────────────────

def pca_variance_chart(individual: np.ndarray, cumulative: np.ndarray):
    names = [f"PC{i + 1}" for i in range(len(individual))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=individual, marker_color=COLORS[0], name="Each component",
                         hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=names, y=cumulative, mode="lines+markers", name="Running total",
                             line=dict(color=COLORS[1], width=2), marker=dict(size=8),
                             hovertemplate="%{x}: %{y:.1f}% in total<extra></extra>"))
    fig.add_hline(y=80, line_dash="dash", line_color=MUTED, annotation_text="80%",
                  annotation_position="bottom right", annotation_font_color=MUTED)
    _finish(fig, "Variance explained by each component", 340, 2, y="% of variance")
    fig.update_layout(bargap=0.4)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(range=[0, 108])
    return fig


# ── Choosing K (cached, so moving the slider does not refit) ─

@st.cache_data(show_spinner=False)
def elbow_chart(X: np.ndarray, max_k: int = 10):
    inertias = []
    ks = list(range(2, max_k + 1))
    for k in ks:
        m = KMeans(n_clusters=k, random_state=42, n_init="auto")
        m.fit(X)
        inertias.append(m.inertia_)
    fig = go.Figure(go.Scatter(
        x=ks, y=inertias, mode="lines+markers", line=dict(color=COLORS[0], width=2),
        marker=dict(size=8), hovertemplate="K = %{x}: %{y:,.1f}<extra></extra>",
    ))
    _finish(fig, "Elbow curve", 340, x="Number of clusters (K)", y="Inertia")
    fig.update_xaxes(dtick=1, showgrid=False)
    return fig


@st.cache_data(show_spinner=False)
def silhouette_sweep(X: np.ndarray, max_k: int = 10):
    scores = []
    ks = list(range(2, max_k + 1))
    for k in ks:
        try:
            lbl = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(X)
            scores.append(silhouette_score(X, lbl) if len(set(lbl)) >= 2 else np.nan)
        except Exception:
            scores.append(np.nan)
    fig = go.Figure(go.Scatter(
        x=ks, y=scores, mode="lines+markers", line=dict(color=COLORS[0], width=2),
        marker=dict(size=8), hovertemplate="K = %{x}: %{y:.3f}<extra></extra>",
    ))
    if not np.all(np.isnan(scores)):
        best = int(np.nanargmax(scores))
        fig.add_annotation(x=ks[best], y=scores[best], text=f"Highest: K = {ks[best]}",
                           showarrow=False, yshift=16, font=dict(color=INK, size=13))
    _finish(fig, "Silhouette score", 340, x="Number of clusters (K)", y="Score")
    fig.update_xaxes(dtick=1, showgrid=False)
    return fig


# ── Choosing ε for DBSCAN ───────────────────────────────────

PAST_BEND = 1.4           # chosen by testing on 169 datasets whose groups were known
K_DISTANCE_ROWS = 5000    # above this many rows, distances are measured from a sample


@st.cache_data(show_spinner=False)
def k_distances(X: np.ndarray, min_samples: int) -> tuple:
    """(each row's distance to its min_samples-th nearest row, sorted; suggested ε).
    A row counts as its own first neighbour, as in DBSCAN. The bend of the curve is
    the point farthest below the straight line from its start to its end. The suggestion is a
    little past it, because at the bend itself real groups tend to break into pieces."""
    X = np.asarray(X)
    rows = X
    if len(X) > K_DISTANCE_ROWS:
        rows = X[np.random.default_rng(42).choice(len(X), K_DISTANCE_ROWS, replace=False)]
    near = NearestNeighbors(n_neighbors=min(min_samples, len(X))).fit(X)
    dist = np.sort(near.kneighbors(rows)[0][:, -1])
    span = dist[-1] - dist[0]
    if len(dist) < 3 or not span > 0:
        return dist, float(dist[-1])
    line = np.linspace(0, 1, len(dist))
    return dist, PAST_BEND * float(dist[int(np.argmax(line - (dist - dist[0]) / span))])


def k_distance_chart(dist: np.ndarray, min_samples: int, eps: float, suggested: float):
    share = np.arange(1, len(dist) + 1) / len(dist) * 100
    fig = go.Figure(go.Scatter(
        x=share, y=dist, mode="lines", line=dict(color=COLORS[0], width=2),
        hovertemplate="%{x:.0f}% of rows are within %{y:.2f}<extra></extra>",
    ))
    fig.add_hline(y=eps, line_dash="dash", line_color=COLORS[1], annotation_text=f"Your ε = {eps:.2f}",
                  annotation_position="top left", annotation_font_color=INK)
    at = float(share[min(int(np.searchsorted(dist, suggested)), len(dist) - 1)])
    fig.add_trace(go.Scatter(x=[at], y=[suggested], mode="markers", marker=dict(size=11, color=COLORS[3]),
                             hovertemplate=f"Suggested ε = {suggested:.2f}<extra></extra>"))
    _finish(fig, "How close each row's neighbours are", 340, x="% of rows, closest first", y=f"Distance that holds {min_samples} rows")
    fig.update_yaxes(rangemode="tozero")
    return fig


# ── Cluster profiles ────────────────────────────────────────

def _numeric_features(df_clustered: pd.DataFrame) -> list:
    return [c for c in df_clustered.select_dtypes(include=np.number).columns if c != "Cluster"]


def feature_importance_chart(df_clustered: pd.DataFrame):
    """Gap between the highest and lowest cluster mean, in standard deviations, so that a
    column in large units (income) does not outrank one in small units (age)."""
    num_cols = _numeric_features(df_clustered)
    if not num_cols:
        return None
    summary = df_clustered.groupby("Cluster")[num_cols].mean()
    spread = df_clustered[num_cols].std(ddof=0).replace(0, np.nan)
    diff = ((summary.max() - summary.min()) / spread).fillna(0).sort_values().tail(10)
    fig = go.Figure(go.Bar(
        x=diff.to_numpy(), y=diff.index, orientation="h", marker=dict(color=COLORS[0]),
        text=[f"{v:.1f}" for v in diff], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f} standard deviations<extra></extra>",
    ))
    _finish(fig, "Features that separate the clusters most", max(240, 38 * len(diff) + 110),
            x="Gap between cluster means (standard deviations)")
    fig.update_layout(bargap=0.35)
    fig.update_yaxes(showgrid=False)
    return fig


def radar_profile(df_clustered: pd.DataFrame):
    """Each feature runs from its lowest value (centre) to its highest (edge)."""
    num_cols = _numeric_features(df_clustered)
    if not num_cols:
        return None
    means = df_clustered.groupby("Cluster")[num_cols].mean()
    low, high = df_clustered[num_cols].min(), df_clustered[num_cols].max()
    scaled = ((means - low) / (high - low).replace(0, np.nan)).fillna(0.5)
    order = _cluster_order(means.index)
    fig = go.Figure()
    for lab in order:
        fig.add_trace(go.Scatterpolar(
            r=[*scaled.loc[lab], scaled.loc[lab].iloc[0]], theta=[*num_cols, num_cols[0]],
            customdata=[*means.loc[lab], means.loc[lab].iloc[0]],
            name=cluster_name(lab), mode="lines+markers", marker=dict(size=7),
            line=dict(color=cluster_color(lab), width=2),
            hovertemplate=f"{cluster_name(lab)}<br>%{{theta}}: mean %{{customdata:.2f}}<extra></extra>",
        ))
    _finish(fig, "Cluster profiles", 480, max(2, len(order)))
    fig.update_layout(
        margin=dict(l=60, r=60, b=40),
        polar=dict(bgcolor="rgba(0,0,0,0)",
                   radialaxis=dict(range=[0, 1], gridcolor=GRID, showticklabels=False, showline=False, ticks=""),
                   angularaxis=dict(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK, size=13))),
    )
    return fig


def cluster_heatmap(df_clustered: pd.DataFrame):
    """Coloured by distance from the average of all rows, in standard deviations. A tiny
    difference stays pale; scaling each row to its own lowest and highest would hide that."""
    num_cols = _numeric_features(df_clustered)
    if len(num_cols) < 2:
        return None
    means = df_clustered.groupby("Cluster")[num_cols].mean()
    means = means.loc[_cluster_order(means.index)]
    spread = df_clustered[num_cols].std(ddof=0).replace(0, np.nan)
    z = ((means - df_clustered[num_cols].mean()) / spread).fillna(0)
    fig = go.Figure(go.Heatmap(
        z=z.T.to_numpy(), x=[cluster_name(v) for v in means.index], y=num_cols,
        customdata=means.T.to_numpy(), xgap=2, ygap=2, coloraxis="coloraxis",
        text=means.T.round(2).to_numpy(), texttemplate="%{text}" if len(means) <= 8 else None,
        hovertemplate="%{x}, %{y}: mean %{customdata:.3f}<br>%{z:.2f} standard deviations from average<extra></extra>",
    ))
    _finish(fig, "Mean of each feature by cluster", max(300, 44 * len(num_cols) + 90))
    fig.update_layout(coloraxis=dict(
        colorscale=[[0, COLORS[3]], [0.5, NEUTRAL], [1, COLORS[0]]], cmin=-1.5, cmax=1.5,
        colorbar=dict(tickvals=[-1.5, 0, 1.5], ticktext=["Below", "Average", "Above"], tickfont=dict(color=MUTED))))
    fig.update_xaxes(showgrid=False, showline=False)
    fig.update_yaxes(showgrid=False, showline=False, autorange="reversed")
    return fig


def scatter_matrix(df_clustered: pd.DataFrame, top_n: int = 4):
    num_cols = _numeric_features(df_clustered)
    if len(num_cols) < 2:
        return None
    means = df_clustered.groupby("Cluster")[num_cols].mean()
    spread = df_clustered[num_cols].std(ddof=0).replace(0, np.nan)
    top = ((means.max() - means.min()) / spread).fillna(0).sort_values(ascending=False).head(top_n).index
    order = _cluster_order(df_clustered["Cluster"])
    fig = go.Figure()
    for lab in order:
        part = df_clustered[df_clustered["Cluster"] == lab]
        fig.add_trace(go.Splom(
            dimensions=[dict(label=str(c), values=part[c]) for c in top], name=cluster_name(lab),
            diagonal_visible=False, showupperhalf=False,
            marker=dict(size=5, opacity=0.7, color=cluster_color(lab), line=dict(width=0)),
            hovertemplate=f"{cluster_name(lab)}<br>%{{xaxis.title.text}}: %{{x}}<br>%{{yaxis.title.text}}: %{{y}}<extra></extra>",
        ))
    _finish(fig, "Features plotted in pairs", 620, max(2, len(order)))
    axis = dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED, size=12),
                title=dict(font=dict(color=MUTED, size=13)))
    fig.update_layout(margin=dict(l=70, b=50),
                      **{f"{side}axis{i or ''}": axis for side in "xy" for i in [0, *range(2, len(top) + 1)]})
    return fig
