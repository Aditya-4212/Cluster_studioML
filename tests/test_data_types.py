"""True/False columns, infinite values, and one extreme row, from Clean to Results."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config.settings import ALGO_INFO
from pipeline.steps import _set_new_data
from utils.data import blank_infinite, preprocess_X

APP = Path(__file__).resolve().parents[1] / "app.py"


def go(step, **state):
    at = AppTest.from_file(str(APP), default_timeout=240)
    for k, v in state.items():
        at.session_state[k] = v
    at.session_state["step"] = step
    at.run()
    return at


def btn(at, key):
    return next(b for b in at.button if b.key == key)


def blobs():
    rng = np.random.default_rng(0)
    return pd.DataFrame(np.vstack([rng.normal(m, 0.7, (40, 3)) for m in (0, 5, 10)]), columns=list("abc"))


def with_flag():
    return blobs().assign(flag=[True, False] * 60)


def with_flag_and_blank():
    df = with_flag().astype({"flag": object})
    df.loc[3, "flag"] = None
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def with_infinity():
    df = blobs()
    df.loc[0, "a"], df.loc[1, "b"] = np.inf, -np.inf
    return df


def with_extreme_row():
    return pd.concat([blobs(), pd.DataFrame([[99.0] * 3], columns=list("abc"))], ignore_index=True)


def with_everything():
    df = with_extreme_row().assign(flag=[True, False] * 60 + [True])
    df.loc[0, "a"] = np.inf
    return df


CASES = {"everything": with_everything, "flag": with_flag, "flag_and_blank": with_flag_and_blank,
         "infinity": with_infinity, "extreme_row": with_extreme_row}


@pytest.mark.parametrize("algo", list(ALGO_INFO))
@pytest.mark.parametrize("name", list(CASES))
def test_whole_journey(name, algo):
    raw = CASES[name]()
    at = go(1, df_raw=raw)
    assert not at.exception

    at = go(2, df_raw=raw)
    btn(at, "clean_apply").click().run()
    assert not at.exception and not at.error
    clean = at.session_state["df_clean"]

    at = go(3, df_clean=clean, preprocessing_done=True)
    btn(at, "features_proceed").click().run()
    assert not at.exception and not at.error
    features = at.session_state["df_engineered"]
    assert list(features.columns) == list(raw.columns)

    at = go(4, df_clean=clean, df_engineered=features, preprocessing_done=True)
    at.selectbox(key="algo_select").set_value(algo).run()
    btn(at, "train_manual").click().run()
    assert not at.exception and not at.error
    assert len(at.session_state["labels"]) == len(raw)

    keep = ["df_clean", "df_engineered", "X_processed", "labels", "model", "model_name",
            "metrics", "clustering_done", "preprocessing_done"]
    at = go(5, **{k: at.session_state[k] for k in keep})
    assert not at.exception and not at.error


def test_true_false_becomes_two_columns():
    X = preprocess_X(with_flag(), "StandardScaler", "Mean")
    assert X.shape == (120, 5)
    assert (X[:, 3:].sum(axis=1) == 1).all()


def test_infinity_is_loaded_as_missing_and_the_original_is_not_changed():
    import streamlit as st
    df = with_infinity()
    _set_new_data(df)
    assert int(st.session_state["df_raw"].isna().sum().sum()) == 2
    assert np.isinf(df.loc[0, "a"])


def test_data_without_infinity_is_returned_as_is():
    df = blobs()
    assert blank_infinite(df) is df


def test_only_some_near_constant_features_are_still_left_out():
    df = blobs().assign(k=[0.0] * 119 + [1.0])
    at = go(3, df_clean=df, preprocessing_done=True)
    assert at.multiselect(key="feat_selected").value == ["a", "b", "c"]


def test_constant_column_is_left_out_even_when_every_feature_is_flagged():
    df = with_extreme_row().assign(k=1.0)
    at = go(3, df_clean=df, preprocessing_done=True)
    assert at.multiselect(key="feat_selected").value == ["a", "b", "c"]
