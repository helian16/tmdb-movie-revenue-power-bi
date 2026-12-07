from pathlib import Path
import copy, json, uuid
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
report=root/'TMDB_Revenue_Research.Report/definition/pages'
model=root/'TMDB_Revenue_Research.SemanticModel/definition'
source=pd.read_csv(root/'tmdb_5000_movies.csv/tmdb_5000_movies.csv').drop_duplicates('id')
date=pd.to_datetime(source.release_date,errors='coerce')
df=source.loc[source.revenue.gt(0)&date.notna()&source.status.eq('Released'),['id','title','vote_average','popularity','revenue']].copy()
assert len(df)==3375
df.loc[df.vote_average.le(0),'vote_average']=np.nan
df['log_revenue']=np.log1p(df.revenue)
df['log_popularity']=np.log1p(df.popularity.clip(lower=0))
df.to_csv(root/'outputs/audience_revenue.csv',index=False,encoding='utf-8-sig')
assert (root/'outputs/rq_associations.csv').exists(), 'Run rq_association_analysis.py first.'


print("Prepared audience and association CSV files.")
