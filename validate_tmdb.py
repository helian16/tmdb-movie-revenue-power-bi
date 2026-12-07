"""Validate report schemas, source bindings, and exported research results."""
from pathlib import Path
import json
import urllib.request
from urllib.parse import urljoin
import warnings
import numpy as np
import pandas as pd
from jsonschema import Draft7Validator, RefResolver
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings('ignore', category=DeprecationWarning)
ROOT=Path(__file__).resolve().parent
REPORT=ROOT/'TMDB_Revenue_Research.Report'
MODEL=ROOT/'TMDB_Revenue_Research.SemanticModel'
cache={}
def normalize(value, base):
    if isinstance(value, dict):
        return {k: urljoin(base,v) if k=='$ref' else normalize(v,base) for k,v in value.items() if k!='$id'}
    if isinstance(value, list):
        return [normalize(v,base) for v in value]
    return value

def fetch(url):
    if url not in cache:
        with urllib.request.urlopen(url,timeout=30) as response:
            cache[url]=normalize(json.load(response),url)
    return cache[url]

json_count=0
for file in [ROOT/'TMDB_Revenue_Research.pbip', *REPORT.rglob('*.json'), REPORT/'definition.pbir', MODEL/'definition.pbism']:
    document=json.loads(file.read_text(encoding='utf-8-sig'))
    if '$schema' in document:
        schema=fetch(document['$schema'])
        resolver=RefResolver(document['$schema'],schema,handlers={'https':fetch})
        Draft7Validator(schema,resolver=resolver).validate(document)
        json_count+=1

page_files=list((REPORT/'definition/pages').glob('*/page.json'))
visual_count=0
for page_file in page_files:
    page=json.loads(page_file.read_text())
    visuals=[json.loads(f.read_text()) for f in page_file.parent.glob('visuals/*/visual.json')]
    ids={v['name'] for v in visuals}
    for interaction in page.get('visualInteractions',[]):
        assert interaction['source'] in ids and interaction['target'] in ids
    for i,visual in enumerate(visuals):
        a=visual['position']
        assert a['x']>=0 and a['y']>=0
        assert a['x']+a['width']<=page['width']
        assert a['y']+a['height']<=page['height']
        for other in visuals[i+1:]:
            b=other['position']
            assert not (a['x']<b['x']+b['width'] and a['x']+a['width']>b['x'] and a['y']<b['y']+b['height'] and a['y']+a['height']>b['y'])
    visual_count+=len(visuals)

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
result={'pages':len(page_files),'visuals':visual_count,'json_schema_files':json_count,'layout':'bounds and non-overlap passed','metrics':'recomputed from predictions','temporal_split':'strict train/test date separation passed','shap_cases':'additivity passed','native_desktop_preview':'Editorial source updated; final Desktop screenshot pending'}
(ROOT/'outputs/validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
