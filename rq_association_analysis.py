from pathlib import Path
import json, re, hashlib, copy, uuid
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RQS = [
 'What factors significantly influence the commercial success of movies?',
 'What is the relationship between audience ratings, popularity, and movie revenue?',
 'How does production budget influence box office revenue?',
 'Which movie genres are associated with higher commercial success?',
 'Can machine learning models effectively predict movie revenue?',
 'What are the most influential factors affecting movie success according to explainable AI analysis?']
raw = pd.read_csv(ROOT/'tmdb_5000_movies.csv/tmdb_5000_movies.csv').drop_duplicates('id')
data = raw.loc[raw.revenue.gt(0) & pd.to_datetime(raw.release_date, errors='coerce').notna() & raw.status.eq('Released')].copy()
assert len(data)==3375
data['year'] = pd.to_datetime(data.release_date).dt.year
rows=[]
for field in ['budget','runtime','year','vote_average','vote_count','popularity']:
 subset=data.loc[data[field].notna() & (data[field].gt(0) if field in ['budget','runtime','vote_average','vote_count'] else True)]
 rho,p=spearmanr(subset[field],subset.revenue)
 rows.append(dict(factor=field,n=len(subset),rho=float(rho),p=float(p)))
associations=pd.DataFrame(rows)
order=np.argsort(associations.p.to_numpy()); adjusted=np.empty(len(rows))
adjusted[order]=np.minimum.accumulate((associations.p.to_numpy()[order]*len(rows)/np.arange(1,len(rows)+1))[::-1])[::-1].clip(0,1)
associations['q_bh']=adjusted
genre_rows=[]
for _,row in data.iterrows():
 for genre in json.loads(row.genres):genre_rows.append({'genre':genre['name'],'revenue':row.revenue})
genres=pd.DataFrame(genre_rows).groupby('genre').revenue.agg(n='size',median_revenue='median',mean_revenue='mean').reset_index().sort_values('median_revenue',ascending=False)
top=genres.loc[genres.n.ge(30)].head(5)
def value(field):return associations.set_index('factor').loc[field]
def summary(field):
 row=value(field)
 return f"{field.replace('_',' ')} (n={int(row.n)}, rho={row.rho:.3f}, BH q{('<0.001' if row.q_bh < .001 else '=' + format(row.q_bh, '.3f'))})"
evidence=[
 'Exploratory Spearman associations with revenue. '+ '; '.join(summary(f) for f in ['budget','runtime','year'])+'. Six tests use BH false-discovery-rate correction. These are pairwise associations.',
 '; '.join(summary(f) for f in ['vote_average','vote_count','popularity'])+'. Snapshot timing supports retrospective analysis. These fields remain excluded from near-release prediction.',
 summary('budget')+'. Only positive recorded budgets enter this correlation. Budget is also the strongest model feature. Causal effects and profitability require additional evidence.',
 'Highest median recorded revenue among genres with at least 30 eligible films: '+', '.join(f"{r.genre} ({r.median_revenue/1e6:.1f}M USD, n={int(r.n)})" for r in top.itertuples())+'. Multi-genre memberships overlap.',
 'Random Forest selected by chronological validation. Test MAE 85.37M USD and R squared 0.575. XGBoost has the lowest test RMSE log, 1.513. Performance improves on the mean-log baseline.',
 'Log budget ranks first in permutation importance and mean absolute SHAP. Release year, cast count and crew count also receive attribution. Explanations describe the fitted model.']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.facecolor':'#FBF9F4','figure.facecolor':'#F5F1E8','text.color':'#20252B','axes.labelcolor':'#20252B','xtick.color':'#5E625F','ytick.color':'#5E625F'})
out = ROOT / 'outputs'
figures = ROOT / 'figures'
out.mkdir(exist_ok=True)
figures.mkdir(exist_ok=True)
associations.to_csv(out / 'rq_associations.csv', index=False)
genres.to_csv(out / 'rq_genres_summary.csv', index=False)
fig, ax = plt.subplots(figsize=(9, 4.5))
ordered = associations.sort_values('rho')
ax.barh(ordered.factor.str.replace('_', ' '), ordered.rho, color='#286C70')
ax.set_xlabel('Spearman correlation with recorded revenue')
ax.set_xlim(-.1, 1)
fig.tight_layout()
fig.savefig(figures / 'rq_associations.png', dpi=220)
plt.close(fig)
fig, ax = plt.subplots(figsize=(9, 4.5))
ordered = top.iloc[::-1]
ax.barh(ordered.genre, ordered.median_revenue / 1e6, color='#9D731C')
ax.set_xlabel('Median recorded revenue (million USD)')
fig.tight_layout()
fig.savefig(figures / 'rq_genres.png', dpi=220)
plt.close(fig)
