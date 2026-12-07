"""Reproduce the TMDB revenue research outputs used by Power BI."""
from pathlib import Path
import json
import platform
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore', message='Found unknown categories')

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
FIG = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
SEED = 42

def save(name, frame):
    frame.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')

def parse(value):
    try:
        return json.loads(value) if pd.notna(value) else []
    except (ValueError, TypeError):
        return []

def locate(name):
    direct = ROOT / name
    return direct if direct.is_file() else next(direct.rglob(name))

movies = pd.read_csv(locate('tmdb_5000_movies.csv'))
credits = pd.read_csv(locate('tmdb_5000_credits.csv'))
quality = [{'stage': 'Raw movies', 'count': len(movies)}]
for c in ['budget', 'revenue', 'runtime', 'release_date']:
    missing = movies[c].isna().sum()
    quality.append({'stage': f'Missing {c}', 'count': int(missing)})
for c in ['budget', 'revenue']:
    quality.append({'stage': f'Zero {c}', 'count': int(movies[c].eq(0).sum())})
movies = movies.drop_duplicates('id')
movies['release_date'] = pd.to_datetime(movies.release_date, errors='coerce')
data = movies.loc[movies.revenue.gt(0) & movies.release_date.notna() & movies.status.eq('Released')].copy()
data = data.merge(credits[['movie_id','cast','crew']], left_on='id', right_on='movie_id', how='left', validate='one_to_one')
data = data.sort_values(['release_date', 'id']).reset_index(drop=True)
quality.append({'stage': 'Eligible positive-revenue released movies', 'count': len(data)})
data['year'] = data.release_date.dt.year
data['month'] = data.release_date.dt.month
data['log_budget'] = np.log1p(data.budget.where(data.budget.gt(0)))
data['runtime'] = data.runtime.where(data.runtime.gt(0))
data['genre_names'] = data.genres.map(lambda v: [g['name'] for g in parse(v)])
for column in ['production_companies','production_countries','cast','crew']:
    data[column+'_count'] = data[column].map(lambda v: len(parse(v)))

# Hold out the latest 20% and move all films on the boundary date into test.
cutoff = data.release_date.iloc[int(len(data)*0.8)]
train_mask = data.release_date.lt(cutoff)
train, test = data.loc[train_mask].copy(), data.loc[~train_mask].copy()
genres = sorted({g for row in train.genre_names for g in row})
genre_columns = []
for genre in genres:
    name = 'genre_' + genre.lower().replace(' ', '_').replace('-', '_')
    genre_columns.append(name)
    data[name] = data.genre_names.map(lambda gs: int(genre in gs))
numeric = ['log_budget','runtime','year','month','production_companies_count','production_countries_count','cast_count','crew_count']
features = numeric + genre_columns + ['original_language']
X = data[features]
y = np.log1p(data.revenue)
X_train, X_test = X.loc[train_mask], X.loc[~train_mask]
y_train, y_test = y.loc[train_mask], y.loc[~train_mask]

def preprocessing():
    return ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True)), ('scale', StandardScaler())]), numeric),
        ('genres', 'passthrough', genre_columns),
        ('language', OneHotEncoder(handle_unknown='ignore', min_frequency=15, drop='first', sparse_output=False), ['original_language'])
    ], verbose_feature_names_out=False)

candidates = {
 'Baseline': [DummyRegressor(strategy='mean')],
 'Linear Regression': [LinearRegression()],
 'Random Forest': [RandomForestRegressor(n_estimators=220, max_depth=d, min_samples_leaf=4, random_state=SEED, n_jobs=-1) for d in [10, None]],
 'XGBoost': [XGBRegressor(n_estimators=400, max_depth=d, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85, reg_lambda=5, objective='reg:squarederror', random_state=SEED, n_jobs=4) for d in [3, 5]]
}
# Keep equal release dates on one side of each validation boundary.
date_groups = np.sort(data.loc[train_mask, 'release_date'].unique())
splits=[]
for a,b in TimeSeriesSplit(n_splits=3).split(date_groups):
    tr = np.flatnonzero(data.loc[train_mask,'release_date'].isin(date_groups[a]))
    va = np.flatnonzero(data.loc[train_mask,'release_date'].isin(date_groups[b]))
    splits.append((tr,va))
cv_rows=[]
fitted={}
for name, models in candidates.items():
    scores=[]
    for candidate_index, model in enumerate(models):
        fold_scores=[]
        for fold,(tr,va) in enumerate(splits,1):
            pipe=Pipeline([('prepare',preprocessing()),('model',model)])
            pipe.fit(X_train.iloc[tr], y_train.iloc[tr])
            pred=pipe.predict(X_train.iloc[va])
            rmse=float(np.sqrt(mean_squared_error(y_train.iloc[va],pred)))
            fold_scores.append(rmse)
            cv_rows.append({'model':name,'candidate':candidate_index,'fold':fold,'rmse_log':rmse})
        scores.append(np.mean(fold_scores))
    chosen=int(np.argmin(scores))
    pipe=Pipeline([('prepare',preprocessing()),('model',models[chosen])])
    pipe.fit(X_train,y_train)
    fitted[name]={'pipeline':pipe,'cv_rmse':float(scores[chosen]),'candidate':chosen}
    print(name, 'CV RMSE log', round(scores[chosen],4), flush=True)
best=min((n for n in fitted if n!='Baseline'),key=lambda n:fitted[n]['cv_rmse'])
metrics=[]
predictions=[]
for name,item in fitted.items():
    pred_log=item['pipeline'].predict(X_test)
    pred_usd=np.maximum(0,np.expm1(np.clip(pred_log,-20,30)))
    actual=test.revenue.to_numpy()
    metrics.append({'model':name,'rmse_log':float(np.sqrt(mean_squared_error(y_test,pred_log))), 'mae_usd':mean_absolute_error(actual,pred_usd), 'rmse_usd':float(np.sqrt(mean_squared_error(actual,pred_usd))), 'r2_usd':r2_score(actual,pred_usd),'cv_rmse_log':item['cv_rmse'],'selected':int(name==best)})
    frame=data.loc[~train_mask,['id','title','year','budget','revenue']].copy()
    frame['model']=name
    frame['predicted_revenue']=pred_usd
    frame['actual_log']=y_test.to_numpy()
    frame['predicted_log']=pred_log
    frame['residual_log']=frame.actual_log-frame.predicted_log
    frame['abs_error_usd']=np.abs(actual-pred_usd)
    frame['budget_group']=pd.cut(frame.budget,[-1,0,10e6,50e6,np.inf],labels=['Unknown budget','Up to 10m','10m to 50m','Over 50m']).astype(str)
    predictions.append(frame)
predictions=pd.concat(predictions,ignore_index=True)
save('metrics',pd.DataFrame(metrics));save('cv_results',pd.DataFrame(cv_rows));save('predictions',predictions)
save('subgroups', predictions.groupby(['model','budget_group'],observed=True).agg(mae_usd=('abs_error_usd','mean'),n=('id','size')).reset_index())

selected=fitted[best]['pipeline']
importance=permutation_importance(selected,X_test,y_test,n_repeats=8,random_state=SEED,scoring='neg_root_mean_squared_error',n_jobs=2)
save('permutation',pd.DataFrame({'feature':features,'importance':importance.importances_mean,'std':importance.importances_std,'model':best}).sort_values('importance',ascending=False))
prepared=selected['prepare'].transform(X_test)
feature_names=list(selected['prepare'].get_feature_names_out())
rng=np.random.default_rng(SEED)
sample_indices=np.sort(rng.choice(len(X_test),min(400,len(X_test)),replace=False))
background=selected['prepare'].transform(X_train.sample(min(100,len(X_train)),random_state=SEED))
estimator=selected['model']
if best=='Linear Regression':
    explainer=shap.LinearExplainer(estimator,background)
else:
    explainer=shap.TreeExplainer(estimator,feature_perturbation='tree_path_dependent')
explanation=explainer(prepared[sample_indices])
values=np.asarray(explanation.values)
save('shap_importance',pd.DataFrame({'feature':feature_names,'mean_abs_shap':np.abs(values).mean(axis=0),'model':best}).sort_values('mean_abs_shap',ascending=False))
chosen_predictions=predictions.loc[predictions.model.eq(best)].reset_index(drop=True)
errors=chosen_predictions.residual_log.to_numpy()
cases=list(dict.fromkeys([int(np.argmin(np.abs(errors))),int(np.argmin(errors)),int(np.argmax(errors))]))
case_rows=[]
for i in cases:
    exp=explainer(prepared[[i]])
    base=float(np.asarray(exp.base_values).ravel()[0])
    contributions=np.asarray(exp.values).ravel()
    order=np.argsort(np.abs(contributions))[::-1]
    top=order[:10]
    for j in top:
        case_rows.append({'title':str(test.iloc[i].title),'feature':feature_names[j],'contribution':float(contributions[j]),'base_log':base,'prediction_log':float(selected.predict(X_test.iloc[[i]])[0]),'model':best})
    case_rows.append({'title':str(test.iloc[i].title),'feature':'Other features','contribution':float(contributions[order[10:]].sum()),'base_log':base,'prediction_log':float(selected.predict(X_test.iloc[[i]])[0]),'model':best})
save('shap_cases',pd.DataFrame(case_rows))
reconstructed=np.asarray(explanation.base_values).reshape(-1)+values.sum(axis=1)
assert np.allclose(reconstructed,selected.predict(X_test.iloc[sample_indices]),rtol=1e-4,atol=1e-4), float(np.max(np.abs(reconstructed-selected.predict(X_test.iloc[sample_indices]))))

data['split']=np.where(train_mask,'Train','Test')
data['log_revenue']=np.log1p(data.revenue)
data['revenue_bin_log']=np.floor(data.log_revenue)
save('movies',data[['id','title','release_date','year','month','budget','revenue','log_budget','log_revenue','runtime','original_language','split','revenue_bin_log']])
save('quality',pd.DataFrame(quality))
genre_data=data[['id','revenue','genre_names']].explode('genre_names').dropna()
save('genres',genre_data.rename(columns={'genre_names':'genre'}))
save('models',pd.DataFrame({'model':list(fitted)}))
summary={'raw_rows':len(movies),'eligible_rows':len(data),'train_rows':len(train),'test_rows':len(test),'test_start':str(cutoff.date()),'selected_model':best,'selection_rule':'Lowest mean expanding-window validation RMSE(log1p revenue)','shap_sample_rows':len(sample_indices),'seed':SEED,'feature_columns':features,'assumptions':['Positive recorded revenue and Released status only','Metadata assumed available near release; snapshot timestamps unavailable','Revenue is nominal and not inflation adjusted','Popularity and voting fields excluded','Inverse log predictions are uncorrected and can underpredict arithmetic means','Cast and crew counts describe recorded credits, which may be revised after release']}
(OUT/'run_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

# Export actual analytical figures, also useful in the research paper.
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(12,4.6));ax[0].hist(data.revenue/1e6,bins=35,color='#118DFF');ax[0].set(xlabel='Revenue (million USD)',ylabel='Films',title='Recorded revenue');ax[1].hist(data.log_revenue,bins=30,color='#12239E');ax[1].set(xlabel='log(1 + revenue)',title='Transformed target');fig.tight_layout();fig.savefig(FIG/'revenue_distribution.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5));p=chosen_predictions;ax.scatter(p.actual_log,p.predicted_log,s=12,alpha=.45,color='#118DFF');lims=[min(p.actual_log.min(),p.predicted_log.min()),max(p.actual_log.max(),p.predicted_log.max())];ax.plot(lims,lims,color='#12239E');ax.set(xlabel='Actual log revenue',ylabel='Predicted log revenue',title=best+' | temporal test');fig.tight_layout();fig.savefig(FIG/'actual_predicted.png',dpi=180);plt.close(fig)
shap.summary_plot(values,prepared[sample_indices],feature_names=feature_names,max_display=12,show=False);plt.tight_layout();plt.savefig(FIG/'shap_beeswarm.png',dpi=180,bbox_inches='tight');plt.close('all')
print(json.dumps(summary,indent=2),flush=True)
