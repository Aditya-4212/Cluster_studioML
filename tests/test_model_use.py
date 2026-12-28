"""The complete model (inside and outside the app), the stability check and the ε chart."""
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from streamlit.testing.v1 import AppTest

from pipeline.scoring import build_pipeline, model_details, model_package, prepare_rows, unseen_values
from pipeline.stability import check_stability, stability_text
from utils.charts import k_distances
from utils.data import fit_preparation

APP = str(Path(__file__).resolve().parents[1] / "app.py")
MODELS = [KMeans(3, random_state=42, n_init="auto"), AgglomerativeClustering(3), DBSCAN(eps=0.6, min_samples=5)]


def table(seed=0):
    X, y = make_blobs(210, centers=[[0, 0], [8, 0], [4, 9]], cluster_std=0.7, random_state=seed)
    return pd.DataFrame({"income": X[:, 0] * 1000 + 20000, "age": X[:, 1] * 3 + 30,
                         "city": np.where(y == 2, "Guntur", "Vizag"), "member": y == 0}), y


def fitted(model, df):
    X, prepare = fit_preparation(df, "StandardScaler", "Mean")
    labels = model.fit_predict(X)
    return build_pipeline(prepare, model, X, labels), labels


# ── the complete model ──────────────────────────────────────

@pytest.mark.parametrize("model", MODELS, ids=["KMeans", "Agglomerative", "DBSCAN"])
def test_training_rows_get_their_own_cluster_back(model):
    df, _ = table()
    pipe, labels = fitted(model, df)
    assert (pipe.predict(df) == labels).mean() == 1.0


@pytest.mark.parametrize("model", MODELS, ids=["KMeans", "Agglomerative", "DBSCAN"])
def test_new_rows_go_to_the_right_group(model):
    df, y = table()
    pipe, labels = fitted(model, df)
    new, truth = table(seed=5)
    placed = pipe.predict(new)
    keep = placed != -1
    assert keep.mean() > 0.9
    assert adjusted_rand_score(truth[keep], placed[keep]) > 0.99


def test_dbscan_calls_a_far_row_noise():
    df, _ = table()
    pipe, _ = fitted(DBSCAN(eps=0.6, min_samples=5), df)
    far = df.head(1).assign(income=10**6)
    assert pipe.predict(far)[0] == -1


def test_gaps_infinity_and_unknown_categories_do_not_stop_it():
    df, _ = table()
    pipe, _ = fitted(MODELS[0], df)
    new = pd.DataFrame({"income": [np.nan, np.inf, 20000], "age": [30, 31, np.nan], "city": ["Delhi", None, "Vizag"], "member": [True, None, False]})
    details = model_details(df, {}, {})
    ready = prepare_rows(new, details)
    assert set(pipe.predict(ready)) <= {0, 1, 2}
    assert unseen_values(ready, df) == {"city": ["Delhi"]}


def test_no_cluster_means_no_model_for_new_rows():
    df, _ = table()
    assert fitted(DBSCAN(eps=0.0001, min_samples=20), df)[0] is None


def test_details_follow_features_made_from_features():
    df, _ = table()
    recipes = {"ratio": ["income", "/", "age"], "twice": ["ratio", "*", "age"], "unused": ["age", "*", "age"]}
    used = df.assign(ratio=df.income / df.age, twice=lambda d: d.ratio * d.age)[["twice", "city"]]
    d = model_details(used, recipes, {})
    assert d["columns_needed"] == ["income", "age", "city"]
    assert list(d["created_features"]) == ["ratio", "twice"]
    new = pd.DataFrame({"income": ["100", "bad"], "age": [4, 0], "city": ["a", "b"]})
    out = prepare_rows(new, d)
    assert out["twice"].iloc[0] == 100 and np.isnan(out["twice"].iloc[1])
    with pytest.raises(ValueError, match="missing: age"):
        prepare_rows(new.drop(columns="age"), d)


@pytest.mark.parametrize("model", MODELS, ids=["KMeans", "Agglomerative", "DBSCAN"])
def test_the_package_works_without_the_app(model, tmp_path):
    df, _ = table()
    recipes = {"ratio": ["income", "/", "age"]}
    used = df.assign(ratio=df.income / df.age)
    pipe, labels = fitted(model, used)
    with zipfile.ZipFile(io.BytesIO(model_package(pipe, model_details(used, recipes, {})))) as z:
        z.extractall(tmp_path)
    home = tmp_path / "cluster_model"
    assert {p.name for p in home.iterdir()} == {"model.joblib", "model_details.json", "predict.py", "requirements.txt"}
    df.to_csv(tmp_path / "new.csv", index=False)
    run = [sys.executable, "-I", str(home / "predict.py"), str(tmp_path / "new.csv"), str(tmp_path / "out.csv")]
    done = subprocess.run(run, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert (pd.read_csv(tmp_path / "out.csv")["Cluster"] == labels).all()
    df.drop(columns="age").to_csv(tmp_path / "new.csv", index=False)
    done = subprocess.run(run, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode != 0 and "missing: age" in done.stderr and "Traceback" not in done.stderr


# ── stability ───────────────────────────────────────────────

@pytest.mark.parametrize("model", MODELS, ids=["KMeans", "Agglomerative", "DBSCAN"])
def test_real_groups_are_stable(model):
    X = make_blobs(300, centers=[[0, 0], [9, 0], [4, 9]], cluster_std=0.5, random_state=0)[0]
    out = check_stability(X, model.fit_predict(X), model, repr(model))
    assert out["agreement"] > 0.95 and min(out["clusters"].values()) > 0.9
    assert "almost every time" in stability_text(out)[0]


def test_made_up_groups_are_not_stable():
    X = np.random.default_rng(0).normal(size=(300, 6))
    m = KMeans(7, random_state=42, n_init="auto")
    out = check_stability(X, m.fit_predict(X), m, repr(m))
    assert out["agreement"] < 0.6
    assert "almost" not in stability_text(out)[0]


def test_stability_is_skipped_when_it_would_mislead():
    X = np.random.default_rng(0).normal(size=(20, 2))
    m = KMeans(2, random_state=42, n_init="auto")
    assert check_stability(X, m.fit_predict(X), m, "small") is None
    big = np.random.default_rng(0).normal(size=(10100, 2))
    lab = (big[:, 0] > 0).astype(int)
    assert check_stability(big, lab, DBSCAN(eps=0.1), "big") is None
    assert check_stability(big, lab, KMeans(2, n_init="auto"), "km")["rows"] == 4000
    assert stability_text(None)[0] == "Not checked"


# ── choosing ε ──────────────────────────────────────────────

def test_the_suggested_epsilon_usually_finds_curved_groups():
    """No rule is right every time, so this checks the average over ten datasets."""
    scores = []
    for seed in range(10):
        X, y = make_moons(500, noise=0.05, random_state=seed)
        X = (X - X.mean(0)) / X.std(0)
        dist, eps = k_distances(X, 5)
        assert (np.diff(dist) >= 0).all() and len(dist) == 500
        scores.append(adjusted_rand_score(y, DBSCAN(eps=eps, min_samples=5).fit_predict(X)))
    assert np.mean(scores) > 0.85


def test_core_share_matches_dbscan():
    X = make_blobs(200, random_state=1)[0]
    dist, _ = k_distances(X, 6)
    assert int((dist <= 0.8).sum()) == len(DBSCAN(eps=0.8, min_samples=6).fit(X).core_sample_indices_)


@pytest.mark.parametrize("X", [np.zeros((30, 2)), np.arange(4.0).reshape(2, 2)])
def test_epsilon_help_survives_odd_data(X):
    dist, eps = k_distances(X, 5)
    assert np.isfinite(eps) and len(dist) == len(X)


def page(step, **state):
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in {**state, "step": step}.items():
        at.session_state[k] = v
    return at.run()


def test_use_epsilon_button_sets_the_slider():
    df, _ = table()
    at = page(4, df_clean=df, preprocessing_done=True)
    at.selectbox(key="algo_select").set_value("DBSCAN").run()
    want = float(at.button(key="use_eps").label.split("=")[1])
    at.button(key="use_eps").click().run()
    assert not at.exception and at.slider(key="db_eps").value == pytest.approx(want)
    assert at.button(key="use_eps").disabled


def test_slider_reaches_the_suggestion_with_many_columns():
    X = np.random.default_rng(0).normal(size=(200, 40))
    at = page(4, df_clean=pd.DataFrame(X, columns=[f"c{i}" for i in range(40)]), preprocessing_done=True)
    at.selectbox(key="algo_select").set_value("DBSCAN").run()
    at.button(key="use_eps").click().run()
    assert not at.exception and at.slider(key="db_eps").value > 3
    small = table()[0]
    at.session_state["df_clean"] = small
    at.run()
    assert not at.exception and at.slider(key="db_eps").value <= at.slider(key="db_eps").max


def test_a_created_feature_is_remembered_for_the_model():
    df, _ = table()
    at = page(3, df_clean=df, preprocessing_done=True)
    at.button(key="create_ratio").click().run()
    assert at.session_state["feature_recipes"] == {"income_per_age": ["income", "/", "age"]}
    df2 = at.session_state["df_features"]
    at = page(4, df_clean=df, df_engineered=df2, preprocessing_done=True,
              feature_recipes={"income_per_age": ["income", "/", "age"]})
    at.button(key="train_manual").click().run()
    pipe = joblib.load(io.BytesIO(__import__("pipeline.scoring", fromlist=["x"]).model_bytes(at.session_state["pipeline"])))
    ready = prepare_rows(df, model_details(df2, {"income_per_age": ["income", "/", "age"]}, {}))
    assert (pipe.predict(ready) == at.session_state["labels"]).all()
