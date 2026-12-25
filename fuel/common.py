"""Rebuild the fuel study from the original Kaggle CSV. Python 3.9+."""
from pathlib import Path
import hashlib, sys, json, os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='2'
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error as mae, r2_score

base=Path(__file__).resolve().parent
out=base/'results'
out.mkdir(exist_ok=True)
source=Path(sys.argv[1]).expanduser()
digest=hashlib.sha256(source.read_bytes()).hexdigest()
if digest!='5b5a083707db9ce31809ec3c7fa4648cdf0afd11ea2fdc31b4f3bb4391fa889c':
    raise ValueError('Different CSV version. Check the original Kaggle download.')
d=pd.read_csv(source)
seed=42
target='COMB (L/100 km)'
nums=['YEAR','ENGINE SIZE','CYLINDERS']
cats=['MAKE','VEHICLE CLASS','TRANSMISSION','FUEL']
print('Python',sys.version.split()[0], 'sklearn',sklearn.__version__)
print('Source',d.shape,'missing',d.isna().sum().sum(),'exact duplicates',d.duplicated().sum())
for c in cats+['MODEL']:
    d[c]=d[c].str.upper().str.strip().str.replace(r'\s+',' ',regex=True)
d['VEHICLE CLASS']=d['VEHICLE CLASS'].str.replace(': ',' - ',regex=False)
print('Normalized duplicates',d.duplicated().sum())
d=d.drop_duplicates()
print('Excluded fuel N',sum(d.FUEL=='N'))
d=d[d.FUEL!='N'].copy()
g=(d.MAKE+'|'+d.MODEL).to_numpy()
X=d[nums+cats]
y=d[target].to_numpy()
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(X,groups=g))
assert not set(g[a]) & set(g[b])
print('Rows, makes, classes, groups',len(d),d.MAKE.nunique(),d['VEHICLE CLASS'].nunique(),len(set(g)))
print('Train and test rows',len(a),len(b),'groups',len(set(g[a])),len(set(g[b])))
train=X.iloc[a]
Y=y[a]
G=g[a]
# Replay the original GroupKFold(5) assignment. Equal-size groups can
# change order when NumPy selects a different sorting implementation.
mapping=base/'cv_groups.csv'
if hashlib.sha256(mapping.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!='da3b303caa337483e4075c5b23f5e7f05597002e95020e44e4219487dde9ce2a':
    raise ValueError('Unexpected CV group mapping. Restore fuel/cv_groups.csv.')
labels=pd.read_csv(mapping).set_index('group',verify_integrity=True)['fold']
if set(labels.index)!=set(G) or set(labels)!=set(range(1,6)):
    raise ValueError('Training groups or fold labels do not match the reference.')
folds=list(PredefinedSplit(labels.loc[G].to_numpy()-1).split())
print('Validation rows by fold', [len(v) for t,v in folds])
for t,v in folds:
    assert not set(G[t]) & set(G[v])
print('Training EDA')
print(d.iloc[a][nums+[target]].describe())
print(d.iloc[a][nums+[target]].corr()[target])
pd.DataFrame({'source_line':d.index+2,'group':g,'partition':np.where(np.isin(np.arange(len(d)),a),'train','test')}).to_csv(out/'split.csv',index=False)
models={'Dummy':[{}],'Linear Regression':[{}],
        'KNN':[dict(n_neighbors=k,weights=w) for k in (5,15) for w in ('uniform','distance')],
        'Random Forest':[dict(n_estimators=100,max_features=f,min_samples_leaf=m) for f in (.35,.7) for m in (1,3)]}
def build(name,params):
    algo={'Dummy':DummyRegressor(strategy='mean'),'Linear Regression':LinearRegression(),
          'KNN':KNeighborsRegressor(algorithm='brute',p=2),
          'Random Forest':RandomForestRegressor(random_state=seed,n_jobs=3)}[name].set_params(**params)
    prep=ColumnTransformer([('numbers','passthrough' if name=='Random Forest' else StandardScaler(),nums),
                            ('labels',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
    return make_pipeline(prep,algo)
def predict(pipe,U):
    pred=pipe.predict(U)
    assert np.isfinite(pred).all()
    if isinstance(pipe[-1],LinearRegression):
        check=np.einsum('ij,j->i',pipe[0].transform(U),pipe[-1].coef_)+pipe[-1].intercept_
        print('Linear check max abs',abs(check-pred).max())
        np.testing.assert_allclose(pred,check,atol=1e-8,rtol=0)
    return pred
