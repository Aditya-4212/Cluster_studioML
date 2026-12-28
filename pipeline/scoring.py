"""Puts new rows into the clusters that were found, inside the app or outside it.

A trained model is kept as one scikit-learn pipeline: the preparation (filling gaps, scaling,
encoding) followed by the step that gives a row its cluster. It holds only scikit-learn and
pandas parts, so the downloaded file opens without this app."""

from __future__ import annotations

import inspect
import io
import json
import zipfile
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.pipeline import Pipeline


def build_pipeline(prepare, model, X: np.ndarray, labels) -> Pipeline | None:
    """The preparation and the cluster step together, or None if no cluster was found.

    KMeans can place a new row itself. The other two cannot, so a neighbour rule does it:
    Agglomerative uses the 5 nearest training rows. DBSCAN uses the core points within ε, and
    a row with none nearby is noise (-1), which is DBSCAN's own rule."""
    labels = np.asarray(labels)
    if prepare is None or not (labels != -1).any():
        return None
    if hasattr(model, "predict"):
        place = model
    elif hasattr(model, "core_sample_indices_"):
        core = model.core_sample_indices_
        place = RadiusNeighborsClassifier(radius=model.eps, weights="distance", outlier_label=-1)
        place.fit(X[core], labels[core])
    else:
        place = KNeighborsClassifier(n_neighbors=min(5, len(X)), weights="distance").fit(X, labels)
    return Pipeline([("prepare", prepare), ("place", place)])


def model_details(df: pd.DataFrame, recipes: dict, info: dict) -> dict:
    """What someone needs to know to use the model: which columns to bring, which are made
    from them, and how it was trained. Only plain values, so it can be saved as JSON."""
    needed, made = [], []

    def need(col):
        if col in recipes:
            if col not in made:
                need(recipes[col][0])
                need(recipes[col][2])
                made.append(col)
        elif col not in needed:
            needed.append(col)

    used = [str(c) for c in df.columns]
    for col in used:
        need(col)
    numeric = set(df.select_dtypes(include=np.number).columns.astype(str))
    for col in made:
        numeric |= {recipes[col][0], recipes[col][2]}
    return {"columns_needed": needed, "numeric_columns": [c for c in needed if c in numeric],
            "created_features": {c: list(recipes[c]) for c in made}, "columns_used": used, **info}


def prepare_rows(rows, details):
    """Check the columns, turn numbers stored as text into numbers, and make the created features."""
    missing = [c for c in details["columns_needed"] if c not in rows.columns]
    if missing:
        raise ValueError("These columns are missing: " + ", ".join(missing))
    rows = rows[details["columns_needed"]].copy()
    for col in details["numeric_columns"]:
        rows[col] = pd.to_numeric(rows[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for name, (a, sign, b) in details["created_features"].items():
        if sign == "/":
            rows[name] = rows[a] / rows[b].where(rows[b].abs() > 1e-12)
        else:
            rows[name] = rows[a] * rows[b]
    return rows[details["columns_used"]]


_SCRIPT = '''"""Puts new rows into the clusters found by ML Clustering Studio.

    pip install -r requirements.txt
    python predict.py new_rows.csv clustered.csv
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


{prepare}

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict.py new_rows.csv clustered.csv")
    here = Path(__file__).parent
    details = json.loads((here / "model_details.json").read_text(encoding="utf-8"))
    model = joblib.load(here / "model.joblib")
    rows = pd.read_csv(sys.argv[1])
    try:
        rows["Cluster"] = model.predict(prepare_rows(rows, details))
    except ValueError as problem:
        sys.exit(str(problem))
    rows.to_csv(sys.argv[2], index=False)
    print(f"{{len(rows)}} rows saved to {{sys.argv[2]}}")
    print(rows["Cluster"].value_counts().sort_index().to_string())
'''


def model_bytes(pipeline) -> bytes:
    buf = io.BytesIO()
    joblib.dump(pipeline, buf)
    return buf.getvalue()


def model_package(pipeline, details: dict) -> bytes:
    """A zip with the model, a script that uses it, and the library versions it needs."""
    needs = "".join(f"{lib}=={version(lib)}\n" for lib in ("scikit-learn", "pandas", "numpy", "joblib"))
    files = {
        "model.joblib": model_bytes(pipeline),
        "model_details.json": json.dumps(details, indent=2, ensure_ascii=False, default=str).encode(),
        "predict.py": _SCRIPT.format(prepare=inspect.getsource(prepare_rows)).encode(),
        "requirements.txt": needs.encode(),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(f"cluster_model/{name}", content)
    return out.getvalue()


def unseen_values(rows: pd.DataFrame, training: pd.DataFrame) -> dict:
    """Categories in the new rows that the model never saw. They are ignored when a row is placed."""
    out = {}
    for col in rows.select_dtypes(exclude=np.number).columns:
        if col in training.columns:
            new = sorted(set(rows[col].dropna().map(str)) - set(training[col].dropna().map(str)))
            if new:
                out[col] = new
    return out
