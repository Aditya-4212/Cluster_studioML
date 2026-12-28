# ============================================================
# config/settings.py
# Colours, chart theme, step names, algorithm notes, session defaults, limits.
# ============================================================

# ── Chart colours (light mode; config/theme.py holds the matching dark ones) ──
COLORS = ["#0F8A78", "#C97A00", "#5257D0", "#D0405E", "#2787C9", "#6E8A14", "#B0479E", "#A6501A"]
NOISE   = "#7D8B88"
INK     = "#1C2B2A"
MUTED   = "#50615D"
GRID    = "#E1E8E6"
AXIS    = "#A9B8B4"
SURFACE = "#FFFFFF"
NEUTRAL = "#F0F2F1"

# ── Plotly chart defaults ──
PLOTLY_THEME = dict(
    template="none",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="'Schibsted Grotesk', 'Segoe UI', system-ui, sans-serif", color=INK, size=13),
    colorway=COLORS,
)

# ── Step names, in order (the sidebar and the step router use the same order) ──
PIPELINE_STEPS = [
    "Load Data",
    "EDA",
    "Clean",
    "Features",
    "Cluster",
    "Results",
    "Learn",
]

# ── Algorithm notes shown on the Clustering step ──
ALGO_INFO = {
    "KMeans": {
        "level": "Beginner",
        "desc":  "Splits the data into K round groups by minimising the spread inside each group. Fast.",
        "best":  "Clean data, groups of similar size, and a rough idea of how many groups to expect.",
        "worst": "Outliers, long or uneven shapes, and groups with very different densities.",
    },
    "DBSCAN": {
        "level": "Intermediate",
        "desc":  "Groups points that sit in dense areas and marks isolated points as noise.",
        "best":  "Irregular shapes, data with outliers, and an unknown number of groups.",
        "worst": "Groups with very different densities, and high-dimensional data.",
    },
    "Agglomerative": {
        "level": "Intermediate",
        "desc":  "Starts with every point alone and merges the closest groups step by step.",
        "best":  "Small to medium datasets where you want to compare several values of K.",
        "worst": "Large datasets, because it is slow.",
    },
}

# ── Scalers offered in the Clean and Cluster steps ──
SCALER_OPTIONS = ["StandardScaler", "MinMaxScaler", "RobustScaler"]

# ── Limits that keep the app responsive and within memory ──
MAX_CATEGORIES         = 50      # text columns with more distinct values are refused (one-hot encoding)
AGGLOMERATIVE_MAX_ROWS = 10000   # Agglomerative needs memory that grows with rows squared
METRIC_SAMPLE_ROWS     = 10000   # silhouette is estimated on a sample above this many rows
SWEEP_MAX_ROWS         = 5000    # elbow and silhouette sweeps use a sample above this many rows
TSNE_MAX_ROWS          = 5000    # t-SNE is replaced by PCA above this many rows

# ── Session state defaults ──
SESSION_DEFAULTS = {
    "step":                0,
    "df_raw":              None,
    "data_name":           "",     # file or sample the data came from
    "df_clean":            None,
    "df_features":         None,   # working copy used by the Features step (cleaned data plus new features)
    "df_engineered":       None,   # the locked feature set used for clustering
    "X_processed":         None,
    "labels":              None,
    "model":               None,
    "model_name":          "",
    "pipeline":            None,   # preparation and model together, for new rows and the download
    "model_scaler":        "",     # the scaler actually used for the last model
    "metrics":             {},
    "preprocessing_done":  False,
    "eda_done":            False,
    "engineering_done":    False,
    "clustering_done":     False,
    "outlier_method":      "None",
    "scaler":              "StandardScaler",
    "imputer":             "Mean",
    "applied_cleaning":    None,   # what the Clean step last did, for the summary and the report
    "reduction":           "PCA",
    "feat_sig":            None,   # columns shown on the Features step, used to reset its selection
    "feature_flash":       None,   # one-time message after a feature is created
    # Recovery / confirmation flags
    "confirm_reset":       False,
    "created_features":    [],
    "feature_recipes":     {},     # created feature -> [column, "/" or "*", column]
    "uploader_nonce":      0,      # changing this gives the file uploader a new key, which empties it
}

# ── Step-specific session keys (for partial reset) ──
# Restarting from step N clears this step's keys AND all later steps' keys.
STEP_RESET_KEYS: dict = {
    0: ["df_raw", "data_name", "df_clean", "df_features", "df_engineered",
        "X_processed", "labels", "model", "pipeline", "model_name", "model_scaler", "metrics",
        "preprocessing_done", "applied_cleaning", "eda_done", "engineering_done",
        "clustering_done", "created_features", "feature_recipes",
        "feature_flash", "feat_sig"],
    1: ["eda_done"],
    2: ["df_clean", "df_features", "df_engineered",
        "X_processed", "labels", "model", "pipeline", "model_name", "model_scaler", "metrics",
        "preprocessing_done", "applied_cleaning", "engineering_done",
        "clustering_done", "created_features", "feature_recipes",
        "feature_flash", "feat_sig"],
    3: ["df_features", "df_engineered",
        "X_processed", "labels", "model", "pipeline", "model_name", "model_scaler", "metrics",
        "engineering_done", "clustering_done",
        "created_features", "feature_recipes", "feature_flash", "feat_sig"],
    4: ["X_processed", "labels", "model", "pipeline", "model_name", "model_scaler",
        "metrics", "clustering_done"],
    5: [],
    6: [],
}

# ── Widget keys whose choices depend on the columns of the data ──
# Cleared when a different dataset is loaded, because their options no longer exist.
DATA_WIDGET_KEYS = [
    "clean_keep", "eda_feat", "sc_x", "sc_y", "sc_c", "out_feat", "cat_sel",
    "ra", "rb", "ia", "ib", "feat_selected", "hover",
]

# ── Every widget key the app uses; cleared by "Start over" ──
ALL_WIDGET_KEYS = DATA_WIDGET_KEYS + [
    "clean_imputer", "clean_outlier", "clean_scaler",
    "c_scaler", "c_red", "algo_select", "km_k", "km_init", "km_iter",
    "db_eps", "db_min", "agg_k", "agg_link",
    "elbow_max_k", "glossary_search",
]
