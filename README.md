# ML Clustering Studio

A step-by-step Streamlit app for unsupervised clustering. Upload a CSV, explore it, clean it, engineer features, train a clustering model, review the results, and download the outputs.

## Steps

1. **Load Data**: upload a CSV (max 50 MB) or load the sample dataset.
2. **EDA**: summary statistics, distributions, correlations, outliers, and categorical counts.
3. **Cleaning**: imputation (Mean, Median, KNN, or drop rows), outlier handling, column selection, and scaling.
4. **Feature Engineering**: add ratio or interaction features, review low-variance features, and check PCA.
5. **Clustering**: choose an algorithm, set its options and train it.
6. **Results**: a plain-language summary of each cluster, the cluster map, sizes, profiles, heatmap, elbow and silhouette charts, and downloads (report with diagrams, Markdown report, clustered CSV, statistics, metrics, model). Every chart in the app has a Download PNG button.
7. **Learn**: short notes on clustering concepts and a glossary.

## Algorithms

| Algorithm      | Level        | Good for                                   |
|----------------|--------------|--------------------------------------------|
| KMeans         | Beginner     | Round groups of similar size, K known      |
| DBSCAN         | Intermediate | Irregular shapes, noise, unknown K         |
| Agglomerative  | Intermediate | Small to medium data, comparing several K  |

## Suggested reading order

1. `config/settings.py`: the limits and names the app uses
2. `utils/data.py` and `utils/metrics.py`: loading, cleaning, scaling and scoring
3. `pipeline/common.py`: the helpers every step uses
4. `pipeline/load_data.py`, then `eda.py`, `cleaning.py`, `features.py`: the first steps in order
5. `pipeline/clustering.py`: how models are built and trained
6. `pipeline/results.py` and `report.py`: outputs and downloads
7. `app.py`: how the steps are wired into the sidebar and the router

## Project layout

```
app.py                 entry point: page setup, sidebar, step router
config/settings.py     colours, chart theme, step names, algorithm notes, session defaults
config/theme.py        light and dark colours, page styles
static/                the font (Schibsted Grotesk, SIL Open Font License)
components/ui.py       shared UI helpers (sections, explanations, metrics, recovery)
pipeline/steps.py      entry point: re-exports the step functions (app.py imports from here)
pipeline/common.py     shared helpers: guards, session resets
pipeline/report.py     builds the Markdown analysis report
pipeline/explain.py    turns the result into plain words: clusters, cautions, chart notes
pipeline/stability.py  checks whether the same clusters come back on samples of the data
pipeline/scoring.py    the whole model in one file, and placing new rows
pipeline/html_report.py  one offline HTML file with the summary and every diagram
pipeline/load_data.py  Step 0 - Load Data
pipeline/eda.py        Step 1 - EDA
pipeline/cleaning.py   Step 2 - Cleaning
pipeline/features.py   Step 3 - Feature engineering
pipeline/clustering.py Step 4 - Clustering and model building
pipeline/results.py    Step 5 - Results
pipeline/learn.py      Step 6 - Learn (notes and glossary)
utils/data.py          loading, imputation, outliers, scaling, encoding, feature helpers
utils/metrics.py       silhouette, Davies-Bouldin, Calinski-Harabasz
utils/charts.py        Plotly figure builders
tests/                 automated tests
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover data loading and cleaning, metrics, every algorithm, and the full app flow (load, clean, features, cluster, results, learn).

## Notes

- Session state carries results from one step to the next. Changing an earlier step clears the results built from it.
- The model download holds the preparation (gaps, scaling, encoding) and the model in one scikit-learn pipeline. The model package adds `predict.py`, which puts the rows of a new CSV into the clusters without the app. The New data tab does the same inside the app.
- KMeans places new rows itself. Agglomerative uses the 5 nearest training rows. DBSCAN uses the core points within ε, and rows with none nearby are noise.
- Rows are placed without outlier removal, so an extreme new row still gets a KMeans or Agglomerative cluster.
- The stability check trains the model again on 20 random samples of the rows (80%, or fewer for large data). It is skipped below 25 rows, and for DBSCAN above 10,000 rows.
- Requires Python 3.12 (see `runtime.txt`).
- Limits (set in `config/settings.py`, so they are easy to change):
  - Text columns with more than 50 different values are refused, because one-hot encoding them would be too large.
  - Agglomerative clustering is limited to 10,000 rows, because its memory use grows with the square of the row count.
  - t-SNE is replaced by PCA above 5,000 rows, because it is slow on large data.
  - The elbow and silhouette sweeps use a random sample above 5,000 rows, and the silhouette score is estimated on a sample above 10,000 rows.
- True/False columns are treated as categories, and infinite values are treated as missing.
- Columns with no values at all are left out in the Clean step, with a notice.
- The Clean step's scaler is the default for the Cluster step; the scaler actually used is recorded in the report.
