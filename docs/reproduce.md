# Reproduce the report

## Pick where to start

- **Open the dashboard:** download [the PBIX](../TMDB_Revenue_Research_Reviewed.pbix?raw=true) and open it in Power BI Desktop. The eight report pages already have the research snapshot loaded.
- **Edit or refresh:** open [the PBIP](../TMDB_Revenue_Research.pbip). In Power Query, set `RootFolder` to your local clone (the directory containing `outputs/`), apply the change, and refresh. Alternatively, with Power BI closed, edit [the TMDL expression](../TMDB_Revenue_Research.SemanticModel/definition/expressions.tmdl), then reopen the PBIP.
- **Rerun the analysis:** use Python 3.11 and the instructions below. This is separate from refreshing the dashboard.

## Get the input files

Download the two source CSVs from [TMDB 5000 Movie Dataset on Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). Put each one inside the matching folder at the repo root:

```text
tmdb_5000_movies.csv/tmdb_5000_movies.csv
tmdb_5000_credits.csv/tmdb_5000_credits.csv
```

From PowerShell at the repo root:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe tmdb_pipeline.py
& .\.venv\Scripts\python.exe rq_association_analysis.py
& .\.venv\Scripts\python.exe prepare_rq_evidence_data.py
```

The last two scripts build the six association tests and the separate audience-evidence table. Refresh Power BI after the CSVs have been regenerated. To run the supplied validation checks, execute `validate_tmdb.py` in the same environment; it fetches Microsoft’s report JSON schemas.

## What is in the repo?

| Path | Use |
|---|---|
| [Power BI report definition](../TMDB_Revenue_Research.Report/) | Layout and interactions for the eight pages |
| [TMDL model](../TMDB_Revenue_Research.SemanticModel/) | Power Query expressions, model relationships and DAX |
| [outputs](../outputs/) | Research snapshot used by the report |
| [figures](../figures/) | Dashboard screenshot and figures |
| [Model scorecard](../outputs/metrics.csv) | Full precision for validation and holdout metrics |
| [Paper](Research_Paper.pdf) and [slides](Movie_revenue_slide.pdf) | Research methods and presentation |

## Scorecard

| Model | Validation RMSE (log) ↓ | Test RMSE (log) ↓ | Test MAE (USD M) ↓ | Test R² (USD) ↑ |
|---|---:|---:|---:|---:|
| Mean-log baseline | 2.2619 | 2.2052 | 145.88 | −0.305 |
| Linear Regression | 1.7227 | 1.5718 | 107.22 | 0.081 |
| Random Forest | **1.6576** | 1.5800 | **85.37** | **0.575** |
| XGBoost | 1.6603 | **1.5133** | 88.84 | 0.504 |

The holdout covers releases from 22 November 2011 to 9 September 2016. Film revenue and budget use nominal USD. The split and model selection are historical, and the source snapshot does not establish when every input field first became available.
