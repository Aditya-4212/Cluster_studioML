"""Puts a clustering result into plain words: how clear the groups are, what each one is
like, what separates them, what to be careful about, and how the result was made.

Everything here is worked out from the data and returned as plain text, so the Results page
and the HTML report say exactly the same thing."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from pipeline.stability import WEAK, stability_text
from utils.charts import cluster_name

# Differences from the dataset average, in standard deviations
MUCH, CLEAR, SLIGHT = 1.0, 0.5, 0.25
SHARE_GAP = 0.20        # a category must differ by 20 points before it is mentioned
SMALL_SHARE = 0.02      # a cluster below 2% of the rows is probably a few outliers
ANSWER_NAME = re.compile(r"^(status|label|target|class|outcome|diagnosis|result|y|category|cluster)$", re.I)


def _num(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.1f}" if abs(value) >= 10 else f"{value:.2f}"


def _pct(share: float) -> str:
    """Whole percent, without calling 99.7% "100%" or 0.3% "0%"."""
    if 0 < share < 0.01:
        return "under 1%"
    if 0.99 < share < 1:
        return "over 99%"
    return f"{share:.0%}"


def _join(items) -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _rows(n: int) -> str:
    return "1 row" if n == 1 else f"{n:,} rows"


def _is_yes_no(series: pd.Series) -> bool:
    values = set(series.dropna().unique())
    return len(values) == 2 and values <= {0, 1}


def _split_columns(df: pd.DataFrame) -> tuple:
    """Measured numbers, 0/1 columns, and categories (True/False counts as a category)."""
    cols = [c for c in df.columns if c != "Cluster"]
    numeric = [c for c in df[cols].select_dtypes(include=np.number).columns]
    yes_no = [c for c in numeric if _is_yes_no(df[c])]
    return [c for c in numeric if c not in yes_no], yes_no, [c for c in cols if c not in numeric]


# ── How clear are the groups? ───────────────────────────────

def verdict(metrics: dict) -> tuple:
    """(short heading, explanation) from the silhouette score."""
    n = metrics.get("Clusters", 0)
    sil = metrics.get("Silhouette ↑")
    if n == 0:
        return ("No groups were found", "Every row was treated as noise. For DBSCAN, try a larger ε or fewer minimum samples.")
    if n == 1 or sil is None:
        return ("The rows were not split into groups", "At least two clusters are needed before they can be compared.")
    score = f"The silhouette score is {sil:.2f}, on a scale from −1 to 1."
    if sil >= 0.7:
        return ("The groups are very clearly separated", f"{score} Rows sit close to their own group and far from the others.")
    if sil >= 0.5:
        return ("The groups are clearly separated", f"{score} Most rows sit well inside their own group.")
    if sil >= 0.25:
        return ("The groups are there, but they overlap at the edges", f"{score} Rows near a boundary could belong to either side.")
    return ("The groups overlap a lot", f"{score} Treat the boundaries as rough. Using fewer, more relevant columns often helps.")


# ── What is each group like? ────────────────────────────────

def describe_clusters(df: pd.DataFrame) -> list:
    """One entry per cluster: label, name, size, share and the points that set it apart."""
    measured, yes_no, cats = _split_columns(df)
    out = []
    for lab in sorted(v for v in df["Cluster"].unique() if v != -1):
        part = df[df["Cluster"] == lab]
        found = []                                      # (strength, short name, sentence)
        for c in measured:
            spread = df[c].std(ddof=0)
            if not spread > 0:
                continue
            z = (part[c].mean() - df[c].mean()) / spread
            if abs(z) < SLIGHT:
                continue
            word = "much " if abs(z) >= MUCH else "" if abs(z) >= CLEAR else "slightly "
            side = "higher" if z > 0 else "lower"
            found.append((abs(z), f"{'high' if z > 0 else 'low'} {c}" if abs(z) >= CLEAR else None,
                          f"{c} is {word}{side} than average: {_num(part[c].mean())} against {_num(df[c].mean())}"))
        for c in yes_no + cats:
            values = df[c].astype(object).where(df[c].notna(), "missing").map(str)
            overall = values.value_counts(normalize=True)
            here = values[part.index].value_counts(normalize=True).reindex(overall.index, fill_value=0)
            top = (here - overall).idxmax()
            gap = here[top] - overall[top]
            if gap < SHARE_GAP:
                continue
            strength = gap / max(np.sqrt(overall[top] * (1 - overall[top])), 1e-9)
            found.append((strength, f"{c} = {top}", f"{c} is {top} for {_pct(here[top])}, against {_pct(overall[top])} overall"))
        found.sort(key=lambda f: -f[0])
        names = [f[1] for f in found if f[1]][:2]
        name = _join(names) if names else "Close to average"
        out.append({
            "label": int(lab), "name": name[0].upper() + name[1:],
            "size": len(part), "share": len(part) / len(df),
            "points": [f[2] for f in found][:6] or ["No column differs much from the average of all rows"],
        })
    return out


# ── What separates them? ────────────────────────────────────

def separation(df: pd.DataFrame) -> pd.Series:
    """For each numeric column, the gap between the highest and lowest cluster mean, in
    standard deviations. Noise is left out."""
    d = df[df["Cluster"] != -1]
    measured, yes_no, _ = _split_columns(d)
    cols = measured + yes_no
    if not cols or d["Cluster"].nunique() < 2:
        return pd.Series(dtype=float)
    means = d.groupby("Cluster")[cols].mean()
    return ((means.max() - means.min()) / d[cols].std(ddof=0).replace(0, np.nan)).fillna(0).sort_values(ascending=False)


def closest_pair(df: pd.DataFrame):
    """The two clusters that are most alike, and the columns that still tell them apart."""
    d = df[df["Cluster"] != -1]
    measured, yes_no, _ = _split_columns(d)
    cols = measured + yes_no
    labels = sorted(d["Cluster"].unique())
    if len(labels) < 3 or not cols:
        return None
    z = d.groupby("Cluster")[cols].mean() / d[cols].std(ddof=0).replace(0, np.nan)
    pairs = [(np.sqrt(((z.loc[a] - z.loc[b]) ** 2).sum()), a, b) for i, a in enumerate(labels) for b in labels[i + 1:]]
    _, a, b = min(pairs)
    gap = (z.loc[a] - z.loc[b]).abs().sort_values(ascending=False)
    return int(a), int(b), gap[gap >= CLEAR].index.tolist()[:3]


# ── What to be careful about ────────────────────────────────

def repeated_columns(df: pd.DataFrame) -> list:
    """Measured columns that the other measured columns predict almost exactly (R² > 0.95),
    such as BMI beside weight and height."""
    measured, _, _ = _split_columns(df)
    data = df[measured].dropna()
    data = data.loc[:, data.std(ddof=0) > 0]
    if data.shape[1] < 2 or len(data) < 5 * data.shape[1]:
        return []
    z = ((data - data.mean()) / data.std(ddof=0)).to_numpy()
    found = []
    for i, col in enumerate(data.columns):
        others = np.delete(z, i, axis=1)
        fit = others @ np.linalg.lstsq(others, z[:, i], rcond=None)[0]
        if 1 - ((z[:, i] - fit) ** 2).mean() > 0.95:
            found.append(col)
    return found


def cautions(df: pd.DataFrame, metrics: dict, best_k: int | None = None, algorithm: str = "",
             stability: dict | None = None) -> list:
    """Things that could make the result misleading, each with what to do about it."""
    out = []
    cols = [c for c in df.columns if c != "Cluster"]
    answers = [c for c in cols if ANSWER_NAME.match(str(c).strip())]
    if answers:
        one = len(answers) == 1
        out.append(f"{_join(answers)} {'looks like an answer column' if one else 'look like answer columns'}. "
                   "If so, the model was given the answer. Remove it in Cleaning and train again.")
    repeated = repeated_columns(df)
    if len(repeated) > 1:
        out.append(f"{_join(repeated)} repeat each other: one can be worked out from the rest, "
                   "so the same information counts more than once. Keep only the ones you need.")
    tiny = [c for c in describe_clusters(df) if c["share"] < SMALL_SHARE]
    if tiny:
        named = _join(f"{cluster_name(c['label'])} ({_rows(c['size'])})" for c in tiny)
        out.append(f"{named}: very small. This may be a few outliers rather than a real group.")
    weak = [lab for lab, share in (stability or {}).get("clusters", {}).items() if share < WEAK]
    if weak:
        out.append(f"{_join(cluster_name(v) for v in weak)} did not come back reliably when the model was trained again "
                   "on part of the data. Do not base a conclusion on " + ("it." if len(weak) == 1 else "them."))
    noise = metrics.get("Noise pts", 0) / max(len(df), 1)
    if noise > 0.2:
        out.append(f"{_pct(noise)} of the rows were left out as noise. For DBSCAN, a larger ε brings more of them in.")
    n = metrics.get("Clusters", 0)
    if best_k and n >= 2 and best_k != n and algorithm != "DBSCAN":
        out.append(f"With KMeans, {best_k} clusters give the highest silhouette score on this data, and you used {n}. "
                   f"Try {best_k} and compare. The highest score is a guide, not a rule.")
    return out


# ── How the result was made ─────────────────────────────────

_SHOWN_PARAMS = {
    "KMeans": [("n_clusters", "clusters"), ("init", "start method"), ("max_iter", "maximum iterations")],
    "DBSCAN": [("eps", "ε"), ("min_samples", "minimum samples")],
    "Agglomerative": [("n_clusters", "clusters"), ("linkage", "linkage")],
}


def recipe(state, df: pd.DataFrame) -> list:
    """(step, what was done) for every step, so the result can be repeated."""
    used = [str(c) for c in df.columns if c != "Cluster"]
    raw = state.get("df_raw")
    done = state.get("applied_cleaning") or {}
    rows = []
    if raw is not None:
        rows.append(("Load Data", f"{_rows(len(raw))} and {raw.shape[1]} columns"))
        left_out = [str(c) for c in raw.columns if str(c) not in used]
    else:
        left_out = []
    if done:
        text = f"Missing values: {done['imputer']}. Outliers: {done['outliers']}. {_rows(done['rows'])} kept."
        rows.append(("Cleaning", text))
    features = f"Used {len(used)}: {', '.join(used)}."
    if left_out:
        features += f" Left out: {', '.join(left_out)}."
    made = [c for c in state.get("created_features", []) if c in used]
    if made:
        features += f" Created here: {', '.join(made)}."
    rows.append(("Feature Engineering", features))
    model, name = state.get("model"), state.get("model_name", "")
    settings = ""
    if model is not None and hasattr(model, "get_params"):
        params = model.get_params()
        settings = ", ".join(f"{label} = {params[key]}" for key, label in _SHOWN_PARAMS.get(name, []) if key in params)
    rows.append(("Clustering", f"{name}{' with ' + settings if settings else ''}. Scaler: {state.get('model_scaler') or 'none'}."))
    return rows


# ── What each chart shows ───────────────────────────────────

def chart_notes(df: pd.DataFrame, X: np.ndarray, labels, reduction: str, best_k: int | None) -> dict:
    """One or two sentences for each chart on the Results page."""
    notes = {}
    text = "Each dot is one row, coloured by its cluster. Dots close together are similar."
    if reduction == "PCA" and X.shape[1] > 2:
        centred = X - X.mean(axis=0)
        power = np.linalg.svd(centred, compute_uv=False) ** 2
        if power.sum() > 0:
            text += (f" The map squeezes everything into two directions and keeps {_pct(power[:2].sum() / power.sum())} "
                     "of the variation, so groups that overlap here can still be apart in the full data.")
    elif reduction == "t-SNE":
        text += " t-SNE keeps neighbours together, but the distance between groups and their size on the map mean little."
    notes["map"] = text

    groups = describe_clusters(df)
    if groups:
        big, small = max(groups, key=lambda c: c["size"]), min(groups, key=lambda c: c["size"])
        if big["size"] == small["size"]:
            notes["sizes"] = f"Every cluster has {_rows(big['size'])}."
        else:
            notes["sizes"] = (f"{cluster_name(big['label'])} is the largest with {_rows(big['size'])} ({_pct(big['share'])}), and "
                              f"{cluster_name(small['label'])} is the smallest with {_rows(small['size'])} ({_pct(small['share'])}).")
    notes["radar"] = ("Each line is one cluster. The centre is the lowest value in the data and the edge is the highest. "
                      "Where lines sit together, those clusters are alike on that feature.")
    sep = separation(df)
    if len(sep):
        top = sep.index[:2].tolist()
        text = f"{_join(top)} {'separates' if len(top) == 1 else 'separate'} the clusters most."
        weak = sep[sep < CLEAR].index.tolist()
        if weak:
            text += f" {_join(weak[:4])} {'makes' if len(weak[:4]) == 1 else 'make'} little difference."
        notes["importance"] = text
    notes["heatmap"] = ("Read one row at a time. Green is above the average of all rows, red is below, and pale means close to "
                        "average. The number is the cluster's own mean.")
    notes["pairs"] = "Each square compares two features. Look for a square where the colours form separate patches."
    notes["elbow"] = "Inertia always falls as K grows. Look for the bend, where adding another cluster stops helping much."
    notes["silhouette"] = "Higher is better."
    if best_k:
        notes["silhouette"] += f" With KMeans, this data scores highest at K = {best_k}."
    return notes


def best_k_from(fig) -> int | None:
    """The K with the highest score in the silhouette chart."""
    ks, scores = np.asarray(fig.data[0].x), np.asarray(fig.data[0].y, dtype=float)
    return None if np.all(np.isnan(scores)) else int(ks[np.nanargmax(scores)])


def explain_result(df: pd.DataFrame, metrics: dict, state, best_k: int | None, stability: dict | None = None) -> dict:
    """Everything the Summary tab and the report need."""
    return {
        "verdict": verdict(metrics),
        "clusters": describe_clusters(df),
        "closest": closest_pair(df),
        "cautions": cautions(df, metrics, best_k, state.get("model_name", ""), stability),
        "stability": stability_text(stability),
        "stability_share": (stability or {}).get("clusters", {}),
        "recipe": recipe(state, df),
    }


def closest_sentence(pair) -> str:
    if pair is None:
        return ""
    a, b, cols = pair
    start = f"{cluster_name(a)} and {cluster_name(b)} are the most alike. "
    if not cols:
        return start + "No single column clearly tells them apart."
    return start + (f"The main difference between them is {cols[0]}." if len(cols) == 1
                    else f"The main differences between them are in {_join(cols)}.")


def stability_by_cluster(shares: dict) -> str:
    """How much of each cluster came back, on average."""
    if not shares:
        return ""
    return "On average, this much of each cluster came back: " + ", ".join(
        f"{cluster_name(lab)} {_pct(share)}" for lab, share in shares.items()) + "."
