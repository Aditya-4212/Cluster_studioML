from pathlib import Path

import pytest
from sklearn.datasets import make_blobs

from config.settings import ALGO_INFO
import pipeline.steps as steps
from pipeline.steps import _build_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("algo", list(ALGO_INFO))
def test_every_listed_algorithm_builds_and_fits(algo):
    X, _ = make_blobs(n_samples=120, centers=3, random_state=0)
    labels = _build_model(algo, {}).fit_predict(X)
    assert len(labels) == 120


def test_every_algorithm_has_an_info_card():
    assert set(ALGO_INFO) == {"KMeans", "DBSCAN", "Agglomerative"}
    for info in ALGO_INFO.values():
        assert info["desc"] and info["best"] and info["worst"]


def test_unknown_algorithm_is_rejected():
    with pytest.raises(ValueError):
        _build_model("NotAnAlgorithm", {})


def test_dendrogram_is_removed_from_the_project():
    for path in ROOT.rglob("*"):
        if not path.is_file() or "tests" in path.parts or ".git" in path.parts:
            continue
        if path.suffix not in {".py", ".md", ".txt", ".toml", ".json"}:
            continue
        assert "dendrogram" not in path.read_text(encoding="utf-8").lower(), str(path)
