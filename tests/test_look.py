"""The interface: colours that agree between charts, dark mode, and page headers."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config.settings import COLORS, NEUTRAL, NOISE
from config.theme import CHART_DARK, build_css, to_dark
from utils import charts

ROOT = Path(__file__).resolve().parents[1]
LABELS = np.array([2, 2, 0, 1, -1, 1, 0, 2])   # cluster 2 comes first in the data


def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"income": rng.normal(50000, 9000, 8), "age": rng.normal(40, 9, 8), "Cluster": LABELS})


def test_a_cluster_has_the_same_colour_in_every_chart():
    want = {"Cluster 0": COLORS[0], "Cluster 1": COLORS[1], "Cluster 2": COLORS[2], "Noise": NOISE}
    dots = charts.scatter_clusters(np.random.default_rng(0).normal(size=(8, 2)), LABELS)
    assert {t.name: t.marker.color for t in dots.data} == want
    assert {t.name: t.line.color for t in charts.radar_profile(frame()).data} == want
    assert {t.name: t.marker.color for t in charts.scatter_matrix(frame()).data} == want
    bar = charts.cluster_bar(LABELS).data[0]
    assert dict(zip(bar.x, bar.marker.color)) == want
    assert list(bar.y) == [2, 2, 3, 1]


def test_large_units_do_not_decide_which_feature_matters_most():
    df = pd.DataFrame({"income": [50000, 90000] * 10, "age": [20.0] * 10 + [60.0] * 10,
                       "Cluster": [0] * 10 + [1] * 10})
    assert charts.feature_importance_chart(df).data[0].y[-1] == "age"


def test_every_chart_colour_has_a_dark_partner():
    for colour in [*COLORS, NOISE, NEUTRAL]:
        assert colour in CHART_DARK
        assert to_dark(colour) == CHART_DARK[colour]


@pytest.mark.parametrize("dark", [False, True])
def test_styles_have_no_blank_line_and_the_font_file_exists(dark):
    assert "\n\n" not in build_css(dark)
    assert (ROOT / "static" / "schibsted-grotesk.woff2").exists()


def test_dark_mode_survives_moving_between_steps():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    at.toggle(key="dark_mode").set_value(True).run()
    for step in (6, 0, 1, 6):
        next(b for b in at.button if b.key == f"nav_{step}").click().run()
        assert not at.exception
        assert at.session_state["dark_mode"] is True
        assert "color-scheme:dark" in at.markdown[0].value or any("color-scheme:dark" in m.value for m in at.markdown)


@pytest.mark.parametrize("step", range(7))
def test_every_step_has_a_header(step):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.session_state["step"] = step
    at.run()
    assert sum("page-title" in m.value and "role=" in m.value for m in at.markdown) == 1
