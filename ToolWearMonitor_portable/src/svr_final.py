"""Deterministic nested LOTO search for SVR; no future observations in features."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, FunctionTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.svm import SVR
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

TOOLS = ('c1','c4','c6')
SEED = 1703

def history_features(df, cols, window):
    df = df.sort_values(['tool','cut']).reset_index(drop=True)
    x = df[cols].astype('float64')
    if window == 1:
        return x.to_numpy()
    g = x.groupby(df.tool, sort=False)
    avg = g.transform(lambda s: s.rolling(window, min_periods=1).mean())
    prev = g.shift(window-1).fillna(x.groupby(df.tool).transform('first'))
    return np.concatenate([x, avg, (x-prev)/(window-1)], axis=1)

def clip(x, bound=5.):
    return np.clip(x, -bound, bound)

def make_model(p):
    steps = [('scale', RobustScaler() if p['scale']=='robust' else StandardScaler())]
    if p['clip'] is not None:
        steps.append(('clip', FunctionTransformer(clip, kw_args={'bound':p['clip']})))
    steps += [('select', SelectKBest(f_regression, k=p['k'])),
              ('svr', SVR(C=p['C'], gamma=p['gamma'], epsilon=p['epsilon'], cache_size=256))]
    return Pipeline(steps)

def smooth(pred, alpha):
    # Input must be a single tool in increasing cut order.
    return pd.Series(pred).ewm(alpha=alpha, adjust=False).mean().to_numpy()

def candidates(n, history, draws=72):
    grid = dict(window=[5,10,20] if history else [1], scale=['standard','robust'],
                clip=[None,3.,5.,8.], k=[k for k in (5,10,15,20,30,50,80) if k<n*(3 if history else 1)]+['all'],
                C=[10.,30.,100.,300.,1000.,3000.], gamma=[.0001,.0003,.001,.003,.01,.03,.1,'scale'],
                epsilon=[.1,.5,1.,2.,5.])
    return list(ParameterSampler(grid,n_iter=draws,random_state=SEED))

def run(df, cols, dataset, out, draws=72):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df=df.sort_values(['tool','cut']).reset_index(drop=True)
    assert len(df)==945 and set(df.tool)==set(TOOLS)
    assert all(list(g.cut)==list(range(1,316)) for _,g in df.groupby('tool'))
    y=df.VB_max.to_numpy(float); groups=df.tool.to_numpy()
    X={w:history_features(df,cols,w) for w in (1,5,10,20)}
    assert all(np.isfinite(a).all() for a in [y,*X.values()])
    records=[]; preds=[]; search_rows=[]
    for history in (False,True):
        configs=candidates(len(cols),history,draws)
        for test in TOOLS:
            train=groups!=test; outer=~train
            inner_tools=[t for t in TOOLS if t!=test]
            scores=[]
            for i,p in enumerate(configs):
                x=X[p['window']]; inner_preds=[]
                for val in inner_tools:
                    tr=train & (groups!=val); va=groups==val
                    model=make_model(p).fit(x[tr],y[tr]); pr=model.predict(x[va])
                    inner_preds.append((y[va],pr))
                for alpha in (1.,.5,.25,.1):
                    score=float(np.mean([mean_absolute_error(a,smooth(b,alpha)) for a,b in inner_preds]))
                    scores.append((score,i,alpha))
                    search_rows.append(dict(dataset=dataset,history=history,test_tool=test,candidate=i,alpha=alpha,inner_MAE=score,params=json.dumps(p)))
            for mode in ('raw','causal'):
                score,i,alpha=min(s for s in scores if mode=='causal' or s[2]==1.)
                p=configs[i]; x=X[p['window']]; model=make_model(p).fit(x[train],y[train]); pred=smooth(model.predict(x[outer]),alpha)
                name='SVR Final '+('History' if history else 'Current')+' '+mode
                late=df.loc[outer,'cut'].to_numpy()>=253; err=pred-y[outer]
                records.append(dict(dataset=dataset,model=name,test_tool=test,MAE=np.abs(err).mean(),RMSE=np.sqrt(np.mean(err**2)),R2=r2_score(y[outer],pred),Late_MAE=np.abs(err[late]).mean(),Late_Bias=err[late].mean(),inner_MAE=score,alpha=alpha,params=json.dumps(p)))
                preds.append(pd.DataFrame(dict(dataset=dataset,model=name,tool=test,cut=df.loc[outer,'cut'].to_numpy(),y_true=y[outer],y_pred=pred)))
                joblib.dump(dict(model=model,columns=list(cols),params=p,alpha=alpha,train_tools=inner_tools),out/f'{dataset}_{name.replace(" ","_")}_{test}.joblib')
                print(dataset,name,test,round(records[-1]['MAE'],3),flush=True)
            pd.DataFrame(records).to_csv(out/f'{dataset}_metrics.csv',index=False)
            pd.concat(preds).to_csv(out/f'{dataset}_predictions.csv',index=False)
            pd.DataFrame(search_rows).to_csv(out/f'{dataset}_search.csv',index=False)
    return pd.DataFrame(records),pd.concat(preds,ignore_index=True)
