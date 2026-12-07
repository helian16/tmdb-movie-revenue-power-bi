# Can you predict a movie’s box office?

A Power BI case study on predicting **recorded movie revenue** and explaining where those predictions go wrong. I started with the TMDB 5000 dataset and tried to answer a practical question: if all I know is a film’s metadata near release, how much confidence should I put in the forecast?

[Download the Power BI report](TMDB_Revenue_Research_Reviewed.pbix?raw=true) · [Read the paper](docs/Research_Paper.pdf) · [See the slides](docs/Movie_revenue_slide.pdf) · [Run the project](docs/reproduce.md)

![Explainable AI page in Power BI. Feature importance is on the left; film-level SHAP charts are on the right.](figures/power-bi-explainable-ai.png)

## The result that changed how I read the scorecard

**Random Forest missed by $85.37M per film on average** on the 676-film holdout. That was 41.5% better than the mean-log baseline. But switch the scorecard to **RMSE on the log scale** and XGBoost comes out ahead. Both results are correct: the two metrics answer different questions.

The errors weren’t spread evenly, either. Films with recorded budgets above $50M made up about **32% of the test set** and **65% of Random Forest’s absolute dollar error**. That’s the group I’d check first before relying on a forecast.

## A good route through the report

1. **Revenue Exploration:** Look at the gap between mean and median revenue before comparing genres. A few very large films change the ranking.
2. **Model Comparison → Error Investigation:** Switch between log RMSE and dollar MAE, then see which budget groups account for most of the dollar error.
3. **Explainable AI:** Find *Nurse 3-D*. The budget in the data is **$10**, recorded revenue is **$10M**, and the prediction is about **$81**. SHAP helps explain why the model went so low. It doesn’t tell us whether the budget entry is correct.

## How I tested it

I kept **3,375** released films with valid dates and positive recorded revenue. I trained on **2,699** earlier films and held out **676** later ones. Random Forest was selected using three expanding-window validation folds, before I compared the models on the holdout. Ratings, vote count and popularity are shown in the exploratory pages but excluded from the forecasts because they can accumulate after release.

This is a historical benchmark, not a tool for approving a film budget. Recorded revenue isn’t profit, and neither correlation nor SHAP tells you what would happen if you changed the budget.

**Muốn xem nhanh?** Tải file PBIX ở đầu trang và mở bằng Power BI Desktop. Không cần Refresh để xem bộ kết quả đã lưu. Nếu muốn sửa mô hình hoặc chạy lại Python, xem [hướng dẫn tái lập](docs/reproduce.md).

### Data credit

This academic project uses data from [The Movie Database (TMDB)](https://www.themoviedb.org/) via the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). It is not endorsed or certified by TMDB. The raw source CSVs are not redistributed here.
