"""Checks whether the same clusters come back when the data changes a little.

The model is trained again on random samples of the rows, and each new grouping is compared
with the original one on the rows they share."""

from __future__ import annotations

import numpy as np
import streamlit as st
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score

RUNS = 20
SHARE = 0.8
# Largest sample per run. DBSCAN depends on how dense the points are, so it cannot be
# checked on a smaller share of the rows; above its limit the check is skipped.
MAX_ROWS = {"KMeans": 4000, "AgglomerativeClustering": 2000, "DBSCAN": 8000}
WEAK = 0.60       # below this, a cluster should not be relied on


@st.cache_data(show_spinner=False)
def check_stability(X: np.ndarray, labels: np.ndarray, _model, model_key: str) -> dict | None:
    """Average agreement (adjusted Rand index) and, for each cluster, how much of it comes
    back (mean Jaccard overlap with its best match). None when the check does not apply.
    `model_key` names the settings, because the model itself is not part of the cache key."""
    labels = np.asarray(labels)
    n, kind = len(X), type(_model).__name__
    found = sorted(set(labels.tolist()) - {-1})
    size = int(n * SHARE)
    if n < 25 or len(found) < 2 or size <= len(found):
        return None
    if kind == "DBSCAN" and size > MAX_ROWS[kind]:
        return None
    size = min(size, MAX_ROWS.get(kind, size))
    agreement, overlap = [], {lab: [] for lab in found}
    rng = np.random.default_rng(42)
    for run in range(RUNS):
        pick = rng.choice(n, size, replace=False)
        model = clone(_model)
        if "random_state" in model.get_params():
            model.set_params(random_state=run)      # a new start as well as new rows
        new, old = np.asarray(model.fit_predict(X[pick])), labels[pick]
        agreement.append(adjusted_rand_score(old, new))
        groups = [new == g for g in set(new.tolist()) - {-1}]
        for lab in found:
            mine = old == lab
            if mine.any():
                overlap[lab].append(max((np.sum(mine & g) / np.sum(mine | g) for g in groups), default=0.0))
    return {"runs": RUNS, "rows": size, "total": n, "agreement": float(np.mean(agreement)),
            "clusters": {lab: float(np.mean(v)) if v else 0.0 for lab, v in overlap.items()}}


def stability_text(result: dict | None) -> tuple:
    """(short heading, explanation)"""
    if result is None:
        return ("Not checked", "The check needs at least 25 rows and two clusters. For DBSCAN it also stops at 10,000 rows.")
    score = result["agreement"]
    if score >= 0.9:
        head = "The same groups come back almost every time"
    elif score >= 0.75:
        head = "The groups mostly come back"
    elif score >= 0.5:
        head = "The groups come back only partly"
    else:
        head = "The groups change a lot when the data changes a little"
    return (head, f"The model was trained again {result['runs']} times, each time on {result['rows']:,} of the {result['total']:,} rows "
                  f"chosen at random. The agreement was {score:.2f}, where 1 means identical groups and 0 means no better than chance. "
                  "Stable groups are repeatable, but that alone does not make them meaningful.")
