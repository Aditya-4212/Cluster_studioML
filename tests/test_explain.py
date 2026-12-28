"""The summary of the clusters, the HTML report, chart downloads and the loaded message."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config.theme import build_css
from pipeline import explain
from pipeline.html_report import build_html_report
from utils import charts

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def data(n=60):
    rng = np.random.default_rng(0)
    lab = np.repeat([0, 1, 2], n)
    height = rng.normal(165, 9, 3 * n)
    weight = rng.normal(70, 9, 3 * n)
    return pd.DataFrame({
        "pulse": np.r_[rng.normal(50, 3, n), rng.normal(75, 3, 2 * n)],
        "height": height, "weight": weight, "bmi": weight / (height / 100) ** 2,
        "flag": np.r_[np.ones(n), np.zeros(2 * n)].astype(int),
        "sex": ["F"] * n + ["M"] * n + ["F"] * n, "Cluster": lab})


def test_clusters_are_described_by_what_sets_them_apart():
    low, _, third = explain.describe_clusters(data())
    text = " ".join(low["points"])
    assert "pulse is much lower than average" in text
    assert "flag is 1 for 100%, against 33% overall" in text
    assert low["size"] == 60 and low["share"] == pytest.approx(1 / 3)
    assert not any("height" in p for p in third["points"])


def test_noise_is_not_described_as_a_cluster():
    df = data()
    df.loc[:9, "Cluster"] = -1
    assert [c["label"] for c in explain.describe_clusters(df)] == [0, 1, 2]
    df["Cluster"] = -1
    assert explain.describe_clusters(df) == []
    assert explain.verdict({"Clusters": 0, "Noise pts": 180})[0] == "No groups were found"


@pytest.mark.parametrize("sil,words", [(0.8, "very clearly"), (0.55, "clearly"), (0.3, "overlap at the edges"), (0.1, "overlap a lot")])
def test_verdict_follows_the_score(sil, words):
    assert words in explain.verdict({"Clusters": 3, "Silhouette ↑": sil})[0]


def test_cautions_point_out_answer_columns_repeats_small_groups_and_k():
    df = data().rename(columns={"flag": "Status"})
    df.loc[0, "Cluster"] = 3
    text = " ".join(explain.cautions(df, {"Clusters": 4, "Noise pts": 0}, 2, "KMeans"))
    assert "Status looks like an answer column" in text
    assert "height, weight and bmi repeat each other" in text
    assert "Cluster 3 (1 row): very small" in text
    assert "2 clusters give the highest silhouette score" in text


def test_a_clean_result_has_no_cautions():
    df = data().drop(columns="bmi")
    assert explain.cautions(df, {"Clusters": 3, "Noise pts": 0}, 3, "KMeans") == []


def test_heatmap_keeps_tiny_differences_pale():
    fig = charts.cluster_heatmap(data())
    z = dict(zip(fig.data[0].y, np.abs(np.array(fig.data[0].z)).max(axis=1)))
    assert z["pulse"] > 1 > 0.4 > z["height"]


def test_report_is_one_offline_file_and_escapes_column_names():
    df = data().rename(columns={"pulse": "<script>x</script>"})
    m = {"Clusters": 3, "Noise pts": 0, "Silhouette ↑": 0.6}
    result = explain.explain_result(df, m, {"model_name": "KMeans"}, 3)
    figs = [("heat", charts.cluster_heatmap(df), "note"), ("sizes", charts.cluster_bar(df["Cluster"]), "note")]
    page = build_html_report(result, m, "KMeans", figs, None)
    assert not re.search(r"<(script|link|img)[^>]+(src|href)=[\"']?http", page)
    assert page.count("<script>") == 2 and "<script>x" not in page
    saved = json.loads(re.search(r"const FIGS=(\[.*?\]);\n", page, re.S).group(1))
    assert [f["file"] for f in saved] == ["01_heat.png", "02_sizes.png"]


def trained(df):
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in {"df_raw": df, "step": 2}.items():
        at.session_state[k] = v
    at.run()
    next(b for b in at.button if b.key == "clean_apply").click().run()
    clean, done = at.session_state["df_clean"], at.session_state["applied_cleaning"]
    at = AppTest.from_file(APP, default_timeout=180)
    for k, v in {"df_raw": df, "df_clean": clean, "applied_cleaning": done, "preprocessing_done": True, "step": 4}.items():
        at.session_state[k] = v
    at.run()
    next(b for b in at.button if b.key == "train_manual").click().run()
    keep = ["df_raw", "df_clean", "applied_cleaning", "X_processed", "labels", "model", "pipeline", "model_name", "model_scaler", "metrics", "clustering_done"]
    out = AppTest.from_file(APP, default_timeout=180)
    for k in keep:
        out.session_state[k] = at.session_state[k]
    out.session_state["step"] = 5
    return out.run()


def test_results_page_opens_on_a_summary_and_offers_the_report():
    at = trained(data().drop(columns="Cluster"))
    assert not at.exception
    assert [t.label for t in at.tabs][0] == "Summary"
    text = " ".join(m.value for m in at.markdown)
    assert "What each cluster is like" in text and "How this result was made" in text
    assert "Missing values: Mean. Outliers: None. 180 rows kept." in text
    labels = [d.proto.label for d in at.get("download_button")]
    assert labels == ["Report with diagrams (.html)", "Full Report (.md)", "Clustered CSV", "Stats Summary", "Metrics CSV", "Model package (.zip)", "Model (.joblib)"]


def test_every_chart_has_a_png_button_that_stays_still():
    at = trained(data().drop(columns="Cluster"))
    configs = [json.loads(c.proto.config) for c in at.get("plotly_chart")]
    assert len(configs) == 9
    names = [c["toImageButtonOptions"]["filename"] for c in configs]
    assert len(set(names)) == 9 and all(c["modeBarButtons"] == [["toImage"]] for c in configs)
    assert "all: unset !important" in build_css()   # without it Plotly moves the button on hover


def test_loaded_message_names_the_dataset():
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["df_raw"] = data()
    at.session_state["data_name"] = "my<b>.csv"
    at.run()
    text = " ".join(m.value for m in at.markdown)
    assert "my&lt;b&gt;.csv is still loaded" in text and "180 rows and 7 columns" in text
