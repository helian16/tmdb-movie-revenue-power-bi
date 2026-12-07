"""Validate the exported research results without Power BI or network access."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
summary=json.loads((ROOT/'outputs/run_summary.json').read_text())
movies=pd.read_csv(ROOT/'outputs/movies.csv')
pred=pd.read_csv(ROOT/'outputs/predictions.csv')
metrics=pd.read_csv(ROOT/'outputs/metrics.csv')
assert len(movies)==summary['eligible_rows']
assert movies.id.is_unique and movies.revenue.gt(0).all()
assert movies.loc[movies.split.eq('Train'),'release_date'].max()<movies.loc[movies.split.eq('Test'),'release_date'].min()
assert len(pred)==summary['test_rows']*4
for _,row in metrics.iterrows():
    group=pred.loc[pred.model.eq(row.model)]
    assert np.isclose(mean_absolute_error(group.revenue,group.predicted_revenue),row.mae_usd)
    assert np.isclose(np.sqrt(mean_squared_error(group.actual_log,group.predicted_log)),row.rmse_log)
cases=pd.read_csv(ROOT/'outputs/shap_cases.csv')
for _,case in cases.groupby('title'):
    assert np.isclose(case.contribution.sum()+case.base_log.iloc[0],case.prediction_log.iloc[0],rtol=1e-4,atol=1e-4)
result = {"metrics": "recomputed from predictions", "temporal_split": "strict train/test date separation passed", "shap_cases": "additivity passed"}
(ROOT/'outputs/validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
