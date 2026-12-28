# ============================================================
# config/theme.py
# Look and feel. Colours are CSS variables: a light set (the default) and a dark set.
# The Dark mode switch in the sidebar chooses between them.
# Charts use the light colours; to_dark() swaps each one for its dark partner.
# ============================================================

import streamlit as st

LIGHT_VARS = {
    "page": "#FFFFFF", "side": "#EFF4F2", "panel": "#F6F9F8", "field": "#FFFFFF",
    "line": "#D3DEDA", "ink": "#1C2B2A", "soft": "#50615D",
    "accent": "#12806F", "accent-text": "#0B6557", "accent-wash": "#D9EBE6",
    "warn": "#8A5200", "warn-wash": "#FBF1DF", "good-wash": "#E3F2ED",
    "table-filter": "none", "table-blend": "normal",
}

DARK_VARS = {
    "page": "#12201E", "side": "#0D1816", "panel": "#182B28", "field": "#1B302D",
    "line": "#34504A", "ink": "#E8F0EE", "soft": "#AABDB8",
    "accent": "#12806F", "accent-text": "#6FD3BF", "accent-wash": "#1D403A",
    "warn": "#F0BC6A", "warn-wash": "#332A18", "good-wash": "#1B3832",
    # Tables are drawn on a canvas that CSS colours cannot reach, so they are inverted,
    # and the blend lets the page colour show through as their background.
    "table-filter": "invert(1) hue-rotate(180deg)", "table-blend": "screen",
}

# Chart colours: light -> dark. Both columns were checked for contrast and for
# colour-blind separation between neighbours.
CHART_DARK = {
    "#0F8A78": "#22A391", "#C97A00": "#CF8420", "#5257D0": "#8085EE", "#D0405E": "#E0607A",
    "#2787C9": "#3C97D6", "#6E8A14": "#83A02A", "#B0479E": "#C865B6", "#A6501A": "#C26A35",
    "#7D8B88": "#8FA09C",                         # noise points
    "#1C2B2A": "#E8F0EE", "#50615D": "#AABDB8",   # text
    "#E1E8E6": "#2B433E", "#A9B8B4": "#5B746E",   # grid, axis
    "#FFFFFF": "#12201E",                         # surface
    "#F0F2F1": "#263B37",                         # neutral middle of the correlation scale
}

_RULES = """
@font-face {
    font-family: 'Schibsted Grotesk'; font-weight: 400 900; font-display: swap;
    src: url('app/static/schibsted-grotesk.woff2') format('woff2');
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp input, .stApp textarea, .stApp button, .stApp [data-baseweb], .stApp summary,
.stApp [data-testid="stMarkdownContainer"], [data-testid="stMetricValue"] div, [data-testid="stSlider"] div,
[data-testid="stFileUploader"] small,
[data-baseweb="popover"] li, [data-testid="stMetricValue"], [data-testid="stSliderThumbValue"],
[data-testid="stTickBar"] div {
    font-family: 'Schibsted Grotesk', 'Segoe UI', system-ui, sans-serif !important;
}

/* Page */
.stApp, [data-testid="stHeader"] { background: var(--page); color: var(--ink); }
[data-testid="stDecoration"] { display: none; }
[data-testid="stHeader"] button, [data-testid="stHeader"] svg { color: var(--soft); }
[data-testid="stMainBlockContainer"] { max-width: 1120px; padding: 2.75rem 2.5rem 4rem; }
.stApp p, .stApp li, .stApp label, .stApp summary, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stMetricValue"] { color: var(--ink); }
.stApp [data-testid="stMarkdownContainer"] p, .stApp [data-testid="stMarkdownContainer"] li { line-height: 1.6; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--soft) !important; opacity: 1; }
.stApp code { background: var(--panel); color: var(--accent-text); }
.stApp a { color: var(--accent-text); }
.stApp :focus-visible { outline: 2px solid var(--accent-text) !important; outline-offset: 2px; }
.stApp [data-baseweb="select"] input:focus-visible { outline: none !important; }
.stApp * { scrollbar-color: var(--line) transparent; }

/* Page header: what this step is for, and the points as they stand at this step */
.page-head {
    display: flex; align-items: flex-start; justify-content: space-between; gap: 2rem;
    border-bottom: 1px solid var(--line); padding-bottom: 1rem; margin-bottom: 1.25rem;
}
.stApp .page-head .page-title {
    font-size: 2.1rem; font-weight: 700; line-height: 1.15; letter-spacing: -0.015em; color: var(--ink);
}
.page-head .page-text { font-size: 1.05rem; line-height: 1.5; color: var(--soft); margin-top: 0.5rem; max-width: 34rem; }
.page-head img { width: 300px; height: 110px; flex: none; }

/* Section headings and text blocks */
.sec { font-size: 1.25rem; font-weight: 650; color: var(--ink); padding: 1.6rem 0 0.9rem; line-height: 1.3; }
.insight, .warn-box, .success-box {
    border-radius: 6px; padding: 0.85rem 1rem; line-height: 1.55; color: var(--ink); background: var(--panel);
}
.warn-box { background: var(--warn-wash); }
.warn-box strong { color: var(--warn); }
.success-box { background: var(--good-wash); }
.bar { background: var(--line); border-radius: 3px; height: 6px; margin: 0.6rem 0; }
.bar > div { background: var(--accent); border-radius: 3px; height: 6px; }

.algo { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.75rem; padding: 0.25rem 0 0.5rem; }
.algo-name { font-weight: 650; color: var(--ink); margin-bottom: 0.2rem; }
.algo-text { color: var(--soft); line-height: 1.5; }

.note { line-height: 1.65; max-width: 72ch; color: var(--ink); margin-bottom: 0.9rem; }
.note-example { background: var(--panel); border-radius: 6px; padding: 0.85rem 1rem; line-height: 1.6; max-width: 72ch; color: var(--ink); margin-bottom: 1rem; }
.note-point { line-height: 1.6; max-width: 72ch; color: var(--ink); padding-left: 1.1rem; text-indent: -1.1rem; }
.term { border-top: 1px solid var(--line); padding: 0.75rem 0; }
.term-name { font-weight: 650; color: var(--ink); }
.term-text { color: var(--soft); line-height: 1.55; }

/* Summary of the clusters */
.lead { font-size: 1.25rem; font-weight: 650; color: var(--ink); line-height: 1.4; }
.lead-text { color: var(--soft); line-height: 1.55; max-width: 72ch; padding-top: 0.25rem; }
.group { display: grid; grid-template-columns: 15rem 1fr; gap: 0.4rem 2rem; border-top: 1px solid var(--line); padding: 1rem 0; }
.group-title { font-weight: 650; color: var(--ink); }
.group-title span { display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 0.5rem; }
.group-name { color: var(--ink); line-height: 1.4; }
.group-size { color: var(--soft); }
.stApp .group ul, .stApp .warn-box ul { margin: 0; padding-left: 1.2rem; }
.stApp .group li, .stApp .warn-box li { margin: 0 0 0.25rem; }
.recipe { display: grid; grid-template-columns: 11rem 1fr; gap: 0.5rem 1.5rem; line-height: 1.5; color: var(--ink); padding-bottom: 1.5rem; }
.recipe div:nth-child(odd) { font-weight: 600; }

/* The download button on every chart */
.stApp .js-plotly-plot .modebar { opacity: 1 !important; top: 4px !important; right: 4px !important; }
.stApp .js-plotly-plot .modebar-group { background: transparent !important; padding: 0 !important; }
.stApp .js-plotly-plot .modebar-btn {
    display: block !important; height: auto !important; padding: 0.25rem 0.7rem !important; border: 1px solid var(--line); border-radius: 6px;
    background: var(--field); font-size: 0.875rem !important; line-height: 1.4 !important;
}
.stApp .js-plotly-plot .modebar-btn svg { display: none; }
.stApp .js-plotly-plot .modebar-btn::after {
    /* !important on everything: Plotly restyles this on hover, which would move the button away from the click */
    all: unset !important; content: "Download PNG" !important; color: var(--ink) !important; pointer-events: none !important;
    font: 600 0.875rem 'Schibsted Grotesk', system-ui, sans-serif !important; white-space: nowrap !important;
}
.stApp .js-plotly-plot .modebar-btn::before { display: none !important; }
.stApp .js-plotly-plot .modebar-btn:hover { border-color: var(--accent-text); }

body .plotly-notifier { font-family: 'Schibsted Grotesk', system-ui, sans-serif; }
body .plotly-notifier .notifier-note { background: #1C2B2A !important; border: 0; border-radius: 6px; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] button svg, [data-testid="stSidebarCollapsedControl"] svg { color: var(--ink); }
.brand { font-size: 1.3rem; font-weight: 700; line-height: 1.2; color: var(--ink); padding: 0 0 2rem 0.75rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.25rem; }
[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start; border: 0; background: transparent; padding: 0.5rem 0.75rem; min-height: 2.6rem;
}
[data-testid="stSidebar"] .stButton > button p { font-weight: 450; font-size: 1rem; color: var(--ink); }
[data-testid="stSidebar"] .stButton > button [data-testid="stIconMaterial"] { color: var(--accent-text); }
[data-testid="stSidebar"] .stButton > button:hover { background: var(--accent-wash); }
[data-testid="stSidebar"] .stButton > button[kind="primary"] { background: var(--accent-wash); }
[data-testid="stSidebar"] .stButton > button[kind="primary"] p { font-weight: 700; color: var(--ink) !important; }
[data-testid="stSidebar"] .st-key-dark_mode { margin: 1.5rem 0 0 0.75rem; }

/* Buttons */
.stButton button, .stDownloadButton button, [data-testid="stFileUploaderDropzone"] button {
    background: var(--field); color: var(--ink) !important; border: 1px solid var(--line);
    border-radius: 6px; min-height: 2.6rem; padding: 0.4rem 1.1rem;
}
.stButton button p, .stDownloadButton button p { font-weight: 600; white-space: nowrap; }
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFileUploaderDropzone"] button:hover { border-color: var(--accent-text); color: var(--ink) !important; }
[data-testid="stMain"] .stDownloadButton button[kind="primary"], [data-testid="stMain"] .stButton > button[kind="primary"] { background: var(--accent); border-color: var(--accent); }
[data-testid="stMain"] .stDownloadButton button[kind="primary"] p, [data-testid="stMain"] .stButton > button[kind="primary"] p { color: #FFFFFF !important; }
[data-testid="stMain"] .stDownloadButton button[kind="primary"]:hover, [data-testid="stMain"] .stButton > button[kind="primary"]:hover { background: #0B6557; }

/* The forward button sits at the right edge */
[class*="st-key-forward_"] .stButton { display: flex; justify-content: flex-end; }

/* Fields */
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"],
.stApp input { background: var(--field) !important; color: var(--ink) !important; border-color: var(--line) !important; }
.stApp input::placeholder { color: var(--soft) !important; opacity: 1; }
.stApp [data-baseweb="select"] svg { color: var(--soft); }
.stApp [data-baseweb="tag"] { background: var(--accent-wash) !important; color: var(--ink) !important; }
.stApp [data-baseweb="tag"] * { color: var(--ink) !important; }
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--field) !important; }
[data-baseweb="popover"] li { background: var(--field) !important; color: var(--ink) !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--accent-wash) !important; }
[data-testid="stTooltipContent"], [data-testid="stTooltipContent"] p { color: var(--ink) !important; background: var(--field); }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipIcon"] svg * { stroke: var(--soft) !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] * { color: var(--accent-text) !important; }
[data-testid="stTickBar"] div, [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--soft) !important; }

/* Upload */
[data-testid="stFileUploaderDropzone"] { background: var(--panel); border: 1.5px dashed var(--line); border-radius: 8px; }
[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--ink); }
[data-testid="stFileUploaderDropzoneInstructions"] small, [data-testid="stFileUploaderFile"] small { color: var(--soft); }
[data-testid="stFileUploaderDropzoneInstructions"] svg, [data-testid="stFileUploaderFile"] svg { color: var(--soft); }
[data-testid="stFileUploaderFileName"] { color: var(--ink); }
[data-testid="stFileUploaderFile"] button { background: transparent; border: 0; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; }
.stTabs [data-baseweb="tab"] { padding: 0.5rem 0; background: transparent; }
.stTabs [data-baseweb="tab"] p { font-size: 1rem; color: var(--soft); }
.stTabs [aria-selected="true"] p { color: var(--ink); font-weight: 650; }
.stTabs [data-baseweb="tab-border"] { background: var(--line); }

/* Numbers, expanders, tables, charts, messages */
[data-testid="stMetric"] { border-left: 3px solid var(--accent); padding: 0.1rem 0 0.1rem 0.9rem; }
[data-testid="stMetricLabel"] p { color: var(--soft); font-size: 0.95rem; }
[data-testid="stMetricValue"] { font-size: 1.75rem; font-weight: 600; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 6px; background: transparent; }
[data-testid="stExpander"] summary:hover p, [data-testid="stExpander"] summary:hover svg { color: var(--accent-text); }
[data-testid="stExpander"] summary svg { color: var(--soft); }
[data-testid="stExpander"] table, [data-testid="stExpander"] th, [data-testid="stExpander"] td { border-color: var(--line) !important; color: var(--ink); }
[data-testid="stDataFrame"] canvas { filter: var(--table-filter); mix-blend-mode: var(--table-blend); }
[data-testid="stAlert"] p { color: var(--ink); }
[data-testid="stAlertContainer"] { background: var(--panel); color: var(--ink); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) { background: var(--good-wash); }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background: var(--warn-wash); }
.st-key-scroll_top { position: absolute; height: 0; overflow: hidden; }

@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] { padding: 3rem 1rem 3rem; }
    .page-head img { display: none; }
    .stApp .page-head .page-title { font-size: 1.7rem; }
    .algo, .group, .recipe { grid-template-columns: 1fr; gap: 0.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 1rem; }
}
"""


def is_dark() -> bool:
    return bool(st.session_state.get("dark_mode", False))


def to_dark(text: str) -> str:
    """Swap every light chart colour in a piece of text for its dark partner."""
    marks = {light: f"@@{i}@@" for i, light in enumerate(CHART_DARK)}
    for light, mark in marks.items():
        text = text.replace(light, mark)
    for light, mark in marks.items():
        text = text.replace(mark, CHART_DARK[light])
    return text


def build_css(dark: bool = False) -> str:
    """The full stylesheet for one mode."""
    names = DARK_VARS if dark else LIGHT_VARS
    root = "".join(f"--{name}:{value};" for name, value in names.items())
    scheme = "dark" if dark else "light"
    # A blank line would end the HTML block in Markdown, so blank lines are dropped.
    rules = "\n".join(line for line in _RULES.splitlines() if line.strip())
    return f"<style>\n:root {{{root}color-scheme:{scheme};}}\n{rules}\n</style>"


def inject_css(dark: bool = False) -> None:
    """Call once on every run."""
    st.markdown(build_css(dark), unsafe_allow_html=True)
