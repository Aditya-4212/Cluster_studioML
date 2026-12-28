# ============================================================
# components/ui.py
# Small shared UI helpers used by the steps.
# ============================================================

import base64
import html as _html
import random
import re
from copy import deepcopy

import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

from config.settings import AXIS, COLORS, MUTED, SESSION_DEFAULTS, STEP_RESET_KEYS, SURFACE
from config.theme import is_dark, to_dark

STEP_NAMES = [
    "Load Data", "EDA", "Cleaning", "Feature Engineering",
    "Clustering", "Results", "Learn",
]

# Set by reset_session(). app.py reads it at the start of the next run, before any widget
# is drawn, and clears the widget choices then. (Widget keys cannot be changed after they
# have been drawn in the same run.)
WIDGET_RESET_FLAG = "reset_widgets_pending"


# ── Page header ──────────────────────────────────────────────

PAGE_HEADERS = [
    ("Load your data", "Upload a CSV file. Each row is one record, and each column is something you know about it."),
    ("Explore the data", "Look at ranges, shapes and relationships before you change anything."),
    ("Clean the data", "Fill the gaps, drop columns that don't help, and choose how to handle outliers."),
    ("Choose the features", "Combine columns into new ones, then pick what the clustering should use."),
    ("Train a clustering model", "Choose an algorithm, set its options and train it."),
    ("Read the results", "See the groups, compare them, and download everything."),
    ("Learn clustering", "Short notes on clustering, from a first model to production."),
]

# How far the points in the header have moved towards their groups at each step.
_GATHERED = [0.0, 0.12, 0.35, 0.7, 1.0, 1.0, 1.0]


def _points_picture(step: int, trained: bool) -> str:
    """The header picture: loose points that gather step by step. The strays go at Clean,
    and the groups are coloured once a model has been trained."""
    rng = random.Random(7)
    centres = [(55, 72), (150, 34), (243, 70)]
    t = _GATHERED[step]
    dots = []
    for i in range(54):
        group = i % 3
        x0, y0 = rng.uniform(8, 292), rng.uniform(8, 102)
        cx, cy = centres[group]
        x1, y1 = cx + rng.gauss(0, 15), cy + rng.gauss(0, 10)
        x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        colour = COLORS[group] if trained and step >= 4 else AXIS
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colour}"/>')
    if step < 2:
        dots += [f'<circle cx="{x}" cy="{y}" r="4" fill="none" stroke="{MUTED}" stroke-width="1.5"/>'
                 for x, y in [(12, 12), (288, 14), (286, 98)]]
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 110">{"".join(dots)}</svg>'
    if is_dark():
        svg = to_dark(svg)
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def page_header(step: int) -> None:
    """What this step is for, beside a picture of the points at this stage."""
    step = min(max(step, 0), len(PAGE_HEADERS) - 1)
    title, text = PAGE_HEADERS[step]
    picture = _points_picture(step, bool(st.session_state.get("clustering_done")))
    st.markdown(
        f'<div class="page-head"><div>'
        f'<div class="page-title" role="heading" aria-level="1">{_html.escape(title)}</div>'
        f'<div class="page-text">{_html.escape(text)}</div></div>'
        f'<img src="{picture}" alt=""></div>',
        unsafe_allow_html=True,
    )


def scroll_to_top(step: int) -> None:
    """Start each step at the top. Without this, a new step opens wherever the last one was
    scrolled to. It is drawn only on the run in which the step changes."""
    if st.session_state.get("_last_step", step) != step:
        with st.sidebar.container(key="scroll_top"):  # there it takes no room on the page
            components.html(
                f"<script>/* {step} */ const m = window.parent.document"
                ".querySelector('[data-testid=stMain]'); if (m) m.scrollTo(0, 0);</script>",
                height=0,
            )
    st.session_state["_last_step"] = step


# ── Charts ───────────────────────────────────────────────────

def shown_color(colour: str) -> str:
    """A chart colour as it appears in the current mode."""
    return to_dark(colour) if is_dark() else colour


def show_chart(fig, name: str = None, note: str = None) -> None:
    """Draw a chart in the colours of the current mode, with a button that saves it as a PNG.
    `name` is the file name; without it, the chart title is used. `note` goes under the chart."""
    name = re.sub(r"[^\w-]+", "_", name or fig.layout.title.text or "chart").strip("_").lower()
    fig.update_layout(paper_bgcolor=SURFACE)  # a saved picture needs a background
    if is_dark():
        fig = pio.from_json(to_dark(fig.to_json()))
    st.plotly_chart(fig, use_container_width=True, theme=None,
                    config={
                        "displaylogo": False, "displayModeBar": True, "modeBarButtons": [["toImage"]],
                        "toImageButtonOptions": {"format": "png", "filename": name, "scale": 3},
                    })
    if note:
        # Column names may contain characters that Markdown would treat as formatting.
        st.caption(re.sub(r"([\\`*_$~<>\[\]])", r"\\\1", note))


# ── Section heading ──────────────────────────────────────────

def section(title: str) -> None:
    safe = _html.escape(str(title))
    st.markdown(f'<div class="sec">{safe}</div>', unsafe_allow_html=True)


# ── Explanations (collapsed by default to keep pages short) ──

def explain(title: str, body: str, kind: str = "learn") -> None:
    with st.expander(title):
        st.markdown(body, unsafe_allow_html=True)


# ── Metrics ──────────────────────────────────────────────────

def metric_strip(metrics: dict, model_name: str) -> None:
    n_clusters = metrics.get("Clusters", "?")
    groups = "1 cluster" if n_clusters == 1 else f"{n_clusters} clusters"
    section(f"{model_name} found {groups}")
    display = {k: v for k, v in metrics.items() if k != "Clusters"}
    if not display:
        return
    cols = st.columns(len(display))
    for col, (key, value) in zip(cols, display.items()):
        col.metric(label=key, value=value)


# ── Progress ─────────────────────────────────────────────────

def progress_tracker() -> None:
    flags = [
        ("preprocessing_done", "Data cleaned"),
        ("eda_done",           "EDA complete"),
        ("engineering_done",   "Features locked"),
        ("clustering_done",    "Model trained"),
    ]
    done = [label for key, label in flags if st.session_state.get(key)]
    total = len(flags)
    count = len(done)
    bar_pct = int(count / total * 100)
    labels_str = ", ".join(done) if done else "Not started"
    st.markdown(
        f'<div class="insight">'
        f'<strong>Progress: {count} of {total} steps done</strong>'
        f'<div class="bar"><div style="width:{bar_pct}%"></div></div>'
        f'<span>{_html.escape(labels_str)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Recovery ─────────────────────────────────────────────────

def reset_session() -> None:
    """Clear the data, results and choices, and empty the file uploader.

    The uploader gets a new key, so the file that was uploaded is no longer attached.
    Widget choices are cleared at the start of the next run (see WIDGET_RESET_FLAG).
    The caller should call st.rerun() afterwards."""
    nonce = st.session_state.get("uploader_nonce", 0) + 1
    for key, value in SESSION_DEFAULTS.items():
        st.session_state[key] = deepcopy(value)
    st.session_state.uploader_nonce = nonce
    st.session_state[WIDGET_RESET_FLAG] = True
    st.session_state.step = 0


def recovery_panel(current_step: int) -> None:
    """Collapsible panel at the bottom of each step: restart this step, or start over."""
    current_name = STEP_NAMES[current_step] if current_step < len(STEP_NAMES) else "this step"

    with st.expander("Recovery options"):
        st.caption(
            "Use these to redo a step with different settings. "
            "Earlier work is kept unless you start over."
        )
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"**Restart from {current_name}**")
            st.caption("Clears this step's output and everything after it.")
            if st.button(f"Restart from {current_name}", key=f"restart_step_{current_step}",
                         use_container_width=True):
                _reset_from_step(current_step)
                st.rerun()

        with col2:
            st.markdown("**Start over**")
            st.caption("Clears the data, results and choices.")
            if st.session_state.get("confirm_reset"):
                st.warning("All data and results will be cleared. Continue?")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Yes, clear all", key="confirm_reset_yes", use_container_width=True):
                        reset_session()
                        st.rerun()
                with c2:
                    if st.button("Cancel", key="confirm_reset_no", use_container_width=True):
                        st.session_state.confirm_reset = False
                        st.rerun()
            elif st.button("Start over", key="restart_all", use_container_width=True):
                st.session_state.confirm_reset = True
                st.rerun()


def _reset_from_step(step: int) -> None:
    """Clear the keys owned by `step` and every later step. Earlier steps are kept."""
    for key in STEP_RESET_KEYS.get(step, []):
        st.session_state[key] = deepcopy(SESSION_DEFAULTS.get(key))


# ── Buttons at the foot of a step: back on the left, forward on the right ──

def _back_button(back_step: int, back_label: str = None, key: str = None) -> None:
    name = back_label or (STEP_NAMES[back_step] if back_step < len(STEP_NAMES) else "Back")
    if st.button(f"Back to {name}", key=key or f"nav_back_{back_step}"):
        st.session_state.step = back_step
        st.rerun()


def action_row(label: str, key: str, back_step: int = None, back_label: str = None) -> bool:
    """Draw the row and return True when the forward button was clicked."""
    if back_step is None:
        return st.button(label, type="primary", key=key)
    left, right = st.columns([1, 1])
    with left:
        _back_button(back_step, back_label)
    with right:
        with st.container(key=f"forward_{key}"):
            return st.button(label, type="primary", key=key)


def nav_buttons(
    proceed_label: str = "Continue",
    proceed_step: int = None,
    back_step: int = None,
    back_label: str = None,
    proceed_key: str = "nav_proceed",
    show_proceed: bool = True,
    back_key: str = None,
) -> bool:
    """Back and forward buttons. Returns True if the forward button was clicked and no step
    change was requested. With show_proceed=False only the Back button is drawn."""
    if not show_proceed:
        if back_step is not None:
            _back_button(back_step, back_label, back_key)
        return False
    clicked = action_row(proceed_label, proceed_key, back_step, back_label)
    if clicked and proceed_step is not None:
        st.session_state.step = proceed_step
        st.rerun()
    return clicked
