# TMDB movie revenue analysis

Reproduce the analysis of recorded movie revenue with Linear Regression, Random Forest, XGBoost, and a mean-log baseline. The pipeline uses a chronological holdout and explains the selected model with permutation importance and SHAP.

## Data and setup

Download both CSVs from the [TMDB 5000 Movie Dataset on Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). Place them at these paths from the repository root:

```text
tmdb_5000_movies.csv/tmdb_5000_movies.csv
tmdb_5000_credits.csv/tmdb_5000_credits.csv
```

Use Python 3.11 and run these commands in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe tmdb_pipeline.py
& .\.venv\Scripts\python.exe rq_association_analysis.py
& .\.venv\Scripts\python.exe prepare_rq_evidence_data.py
& .\.venv\Scripts\python.exe validate_tmdb.py
```

The scripts build the models, compute retrospective associations and audience summaries, and verify the temporal split, prediction errors, and SHAP additivity. They generate `outputs/` and `figures/` locally. Start with `outputs/metrics.csv` and `outputs/run_summary.json`.
