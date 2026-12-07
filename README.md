# Predicting and Explaining Movie Revenue

A Power BI and Python project using the TMDB 5000 Movie Dataset. It asks how much of recorded movie revenue can be predicted using metadata available near release, where the predictions fail, and what the model relies on.

**[Open the Power BI report](TMDB_Revenue_Research_Reviewed.pbix)** · **[Research paper](docs/Research_Paper.pdf)** · **[Defence slides](docs/Movie_revenue_slide.pdf)** · **[Tiếng Việt](#bắt-đầu-nhanh)**

![Power BI Explainable AI page with global importance and local SHAP explanations](figures/power-bi-explainable-ai.png)

## What the analysis found

- **Random Forest** was selected before viewing the holdout: mean chronological validation RMSE **1.6576** on the log scale. On the 676-film test set, it gave the best USD MAE (**$85.37M**, about **41.5%** below the mean-log baseline).
- **XGBoost** gave the lowest holdout RMSE on the log scale (**1.5133**). Model ranking depends on which split and error scale you use.
- **Budget** was the strongest feature in permutation importance and mean absolute SHAP. For Random Forest, films with budget above $50M were about 31.5% of the test set but accounted for roughly 65% of absolute dollar error. This is a risk signal, not a recommendation to spend more.

| Model | Validation RMSE (log) ↓ | Test RMSE (log) ↓ | Test MAE (USD M) ↓ | Test R² (USD) ↑ |
|---|---:|---:|---:|---:|
| Mean-log baseline | 2.2619 | 2.2052 | 145.88 | −0.305 |
| Linear Regression | 1.7227 | 1.5718 | 107.22 | 0.081 |
| Random Forest | **1.6576** | 1.5800 | **85.37** | **0.575** |
| XGBoost | 1.6603 | **1.5133** | 88.84 | 0.504 |

## Research questions and where to find the evidence

| Question | Report page |
|---|---|
| RQ1 · Which measured factors are associated with recorded revenue? | RQ Evidence |
| RQ2 · How do ratings, vote counts and popularity relate to revenue? | RQ Evidence |
| RQ3 · How is budget associated with revenue? | Revenue Exploration, RQ Evidence |
| RQ4 · Which genres have higher typical revenue? | Revenue Exploration, RQ Evidence |
| RQ5 · Can machine learning improve on the baseline, and where does it fail? | Model Comparison, Error Investigation |
| RQ6 · What features drive fitted predictions, globally and for individual films? | Explainable AI |

**Workflow:** TMDB movies + credits → eligible movies → chronological split → 3 expanding-window validation folds → fixed holdout → CSV evidence → Power BI semantic model and visuals. Rating, vote count and popularity are retrospective signals and do not enter the predictive features. Model errors are measured on both the log and USD scales. SHAP explains predictions, not causal effects.

## Bắt đầu nhanh

1. **Chỉ xem dashboard:** tải và mở `TMDB_Revenue_Research_Reviewed.pbix` bằng Power BI Desktop. Bản này có dữ liệu nghiên cứu đã lưu, không cần Refresh để xem.
2. **Xem/chỉnh source:** mở `TMDB_Revenue_Research.pbip`. Trước khi Refresh, đặt tham số `RootFolder` trong Power Query thành đường dẫn đến thư mục repo vừa clone, chính là thư mục chứa `outputs/`. Nếu sửa trực tiếp source, đóng Power BI rồi sửa biểu thức trong `TMDB_Revenue_Research.SemanticModel/definition/expressions.tmdl`, sau đó mở lại PBIP.
3. **Tái lập bằng Python:** cài Python 3.11, tải hai CSV gốc từ [Kaggle: TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata), rồi đặt theo cấu trúc dưới. Hai CSV gốc không được đưa lại lên repo; `outputs/` là bản kết quả đã tạo, đủ để Refresh báo cáo sau khi chỉnh đường dẫn.

```text
tmdb_5000_movies.csv/tmdb_5000_movies.csv
tmdb_5000_credits.csv/tmdb_5000_credits.csv
```

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe tmdb_pipeline.py
& .\.venv\Scripts\python.exe rq_association_analysis.py
& .\.venv\Scripts\python.exe prepare_rq_evidence_data.py
```

## Repository map

| Location | Purpose |
|---|---|
| `TMDB_Revenue_Research_Reviewed.pbix` | Ready-to-open dashboard (eight pages) |
| `TMDB_Revenue_Research.pbip`, `*.Report/`, `*.SemanticModel/` | Editable report and TMDL model, versioned as text |
| `tmdb_pipeline.py`, `rq_association_analysis.py`, `prepare_rq_evidence_data.py` | Modeling, association tests, and report evidence export |
| `outputs/` | Existing results for refresh: data views, metrics, CV, predictions and explanations |
| `docs/`, `figures/` | Paper, slides, screenshot and analytical figures |
| `TMDB_Editorial.json` | Dashboard theme |

## Where the conclusions stop

The study retains 3,375 of 4,803 source records: released films with valid dates and positive recorded revenue. Results apply to this sample, not the whole film market. Recorded revenue is not profit. Dollar values are nominal, the holdout is historical, and the metadata snapshot has no field-level availability timestamps. This is a research benchmark, not a budget approval system.

**Data credit:** The source movie metadata is from [The Movie Database (TMDB)](https://www.themoviedb.org/) via the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). This project is not affiliated with or endorsed by TMDB. Consult the upstream dataset terms for reuse.

