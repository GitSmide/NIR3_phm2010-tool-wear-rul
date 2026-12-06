"""Causal feature banks and deterministic, bounded nested LOTO SVR search."""
from pathlib import Path
import hashlib, json, warnings, os
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, FunctionTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.svm import SVR
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterSampler
from joblib import Parallel, delayed

VERSION='1.0.0'
TOOLS=('c1','c4','c6')
FAMILIES=('Current','Relative','Cumulative','Multiscale','Combined')
ALPHAS=(1., .5, .25, .1)

def ordered(df, cols):
    if len(set(cols)) != len(cols) or set(cols)&{'tool','cut','VB_max'}: raise ValueError('Invalid feature columns')
    d=df.sort_values(['tool','cut']).reset_index(drop=True)
    if d.duplicated(['tool','cut']).any(): raise ValueError('Duplicate cuts')
    for t,g in d.groupby('tool'):
        if not np.array_equal(g.cut.to_numpy(),np.arange(1,len(g)+1)): raise ValueError(f'Non-contiguous cuts: {t}')
    if not np.isfinite(d[cols].to_numpy(float)).all(): raise ValueError('Nonfinite input')
    return d

def features(df, cols, family):
    d=ordered(df,cols); parts=[]
    for _,g in d.groupby('tool',sort=False):
        x=g[cols].to_numpy(dtype=float,copy=True); blocks=[x]
        # Reference uses at most the first five *available* observations.
        if family in ('Relative','Combined'):
            ref=np.vstack([np.median(x[:min(i+1,5)],axis=0) for i in range(len(x))])
            # Dimensionless bounded signed difference; stable for near-zero means.
            blocks.append((x-ref)/(np.abs(x)+np.abs(ref)+1e-8))
        if family in ('Cumulative','Combined'):
            rms=[i for i,c in enumerate(cols) if c.lower().endswith('_rms')]
            if not rms: raise ValueError('No RMS columns')
            a=x[:,rms]; count=np.arange(1,len(a)+1)[:,None]
            blocks.extend([np.cumsum(np.abs(a),axis=0),np.cumsum(a*a,axis=0),np.cumsum(np.abs(a),axis=0)/count])
        if family in ('Multiscale','Combined'):
            f=pd.DataFrame(x)
            for w in (5,20,40):
                avg=f.rolling(w,min_periods=1).mean().to_numpy()
                prev=x[np.maximum(np.arange(len(x))-w+1,0)]
                blocks.extend([avg,(x-prev)/(w-1)])
        parts.append(np.concatenate(blocks,axis=1))
    z=np.concatenate(parts,axis=0)
    if not np.isfinite(z).all(): raise ValueError('Nonfinite feature bank')
    return z

def clip(x,bound): return np.clip(x,-bound,bound)
def model_for(p):
    steps=[('scale',StandardScaler() if p['scale']=='standard' else RobustScaler())]
    if p['clip'] is not None: steps.append(('clip',FunctionTransformer(clip,kw_args={'bound':p['clip']})))
    steps.extend([('select',SelectKBest(f_regression,k=p['k'])),('svr',SVR(C=p['C'],gamma=p['gamma'],epsilon=p['epsilon'],cache_size=128,max_iter=200000))])
    return Pipeline(steps)
def fit(p,x,y):
    m=model_for(p)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        m.fit(x,y)
    if m.named_steps['svr'].fit_status_!=0: raise ArithmeticError('SVR nonconvergence')
    return m

def smooth(pred,alpha): return pd.Series(pred).ewm(alpha=alpha,adjust=False).mean().to_numpy()
def candidates(n,draws,seed):
    grid=dict(scale=['standard','robust'],clip=[None,3.,5.,8.],k=[i for i in (5,10,15,20,30,50,80) if i<n]+['all'],C=[10.,30.,100.,300.,1000.,3000.],gamma=[.0001,.0003,.001,.003,.01,.03,.1,'scale'],epsilon=[.1,.5,1.,2.,5.])
    anchor=dict(scale='standard',clip=5.,k='all',C=100.,gamma=.001,epsilon=1.)
    out=[anchor]+list(ParameterSampler(grid,n_iter=draws,random_state=seed))
    return out

def evaluate(p,x,y,groups,inner):
    try:
        raw=[]
        for val in inner:
            tr=groups==next(t for t in inner if t!=val); va=groups==val
            pr=fit(p,x[tr],y[tr]).predict(x[va])
            if not np.isfinite(pr).all(): raise ArithmeticError('Nonfinite prediction')
            raw.append(pr)
        return {'params':p,'raw':raw,'error':None}
    except (ArithmeticError,FloatingPointError,ValueError) as e:
        return {'params':p,'raw':None,'error':f'{type(e).__name__}: {e}'}

def score(preds,truth):
    errors=np.array([np.mean(np.abs(a-b)) for a,b in zip(preds,truth)])
    return float(errors.mean()+.5*errors.std()),float(errors.mean()),float(errors.max())

def atomic_dump(obj,path):
    tmp=path.with_suffix(path.suffix+'.tmp'); joblib.dump(obj,tmp); os.replace(tmp,path)

def run(df,cols,out,draws=240,workers=6,seed=1703):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    d=ordered(df,cols); groups=d.tool.to_numpy(); y=d.VB_max.to_numpy(float)
    if set(groups)!=set(TOOLS) or len(d)!=945 or not np.isfinite(y).all(): raise ValueError('Expected 945 labeled rows')
    if any(len(g)!=315 for _,g in d.groupby('tool')): raise ValueError('Expected 315 per tool')
    banks={f:features(d,cols,f) for f in FAMILIES}
    # Prefix invariance and target independence, checked for every family.
    for f,x in banks.items():
        prefix=d[d.cut<=100].copy(); prefix['VB_max']=np.nan
        np.testing.assert_allclose(features(prefix,cols,f),x[d.cut.to_numpy()<=100],rtol=1e-10,atol=1e-10)
    signature=hashlib.sha256(Path(__file__).read_bytes()+pd.util.hash_pandas_object(d[['tool','cut','VB_max']+list(cols)],index=False).values.tobytes()+repr((list(cols),draws,seed)).encode()).hexdigest()[:20]
    cache=out/'cache'/signature; cache.mkdir(parents=True,exist_ok=True)
    metrics=[]; predictions=[]; logs=[]
    for test in TOOLS:
        train=groups!=test; outer=~train; inner=[t for t in TOOLS if t!=test]; truth=[y[groups==t] for t in inner]; chosen={}
        for family,x in banks.items():
            path=cache/f'{test}_{family}.joblib'
            if path.exists(): results=joblib.load(path)
            else:
                params=candidates(x.shape[1],draws,seed)
                results=Parallel(n_jobs=workers,prefer='processes')(delayed(evaluate)(p,x,y,groups,inner) for p in params)
                atomic_dump(results,path)
            ranked=[]
            for i,r in enumerate(results):
                if r['error'] is not None:
                    logs.append(dict(test_tool=test,family=family,candidate=i,error=r['error'],params=json.dumps(r['params']))); continue
                for alpha in ALPHAS:
                    pp=[smooth(a,alpha) for a in r['raw']]; j,mae,worst=score(pp,truth)
                    ranked.append((j,i,alpha,pp,mae,worst))
                    logs.append(dict(test_tool=test,family=family,candidate=i,alpha=alpha,objective=j,inner_MAE=mae,inner_worst=worst,params=json.dumps(r['params'])))
            for j,i,alpha,pp,mae,worst in sorted(ranked,key=lambda a:a[:3]):
                p=results[i]['params']
                try:
                    m=fit(p,x[train],y[train]); pred=smooth(m.predict(x[outer]),alpha)
                    if not np.isfinite(pred).all(): raise ArithmeticError('Nonfinite outer prediction')
                except (ArithmeticError,FloatingPointError,ValueError): continue
                chosen[family]=dict(model=m,params=p,alpha=alpha,inner=pp,pred=pred,objective=j,inner_MAE=mae); break
            if family not in chosen: raise RuntimeError(f'No converged candidates: {test} {family}; inspect {path}')
            print(f'{test} {family}: inner J={chosen[family]["objective"]:.3f}; rejected {sum(r["error"] is not None for r in results)} / {len(results)}',flush=True)
        # Fixed-size equally weighted subsets; selected by inner predictions only.
        from itertools import combinations
        opts=[]
        for k in (2,3,len(FAMILIES)):
            for subset in combinations(FAMILIES,k):
                pp=[np.mean([chosen[f]['inner'][i] for f in subset],axis=0) for i in range(2)]
                j,mae,_=score(pp,truth); opts.append((j,subset,mae))
        j,subset,mae=min(opts); chosen['Ensemble']=dict(pred=np.mean([chosen[f]['pred'] for f in subset],axis=0),objective=j,inner_MAE=mae,params={'members':subset},alpha=None)
        for family,r in chosen.items():
            pred=r['pred']; err=pred-y[outer]; cut=d.loc[outer,'cut'].to_numpy(); late=cut>=253; name='SVR Robust '+family
            metrics.append(dict(model=name,test_tool=test,MAE=np.abs(err).mean(),RMSE=np.sqrt(np.mean(err**2)),R2=r2_score(y[outer],pred),Late_MAE=np.abs(err[late]).mean(),Late_Bias=err[late].mean(),inner_MAE=r['inner_MAE'],objective=r['objective'],alpha=r['alpha'],params=json.dumps(r['params'])))
            predictions.append(pd.DataFrame(dict(model=name,tool=test,cut=cut,y_true=y[outer],y_pred=pred)))
            members=r['params']['members'] if family=='Ensemble' else [family]
            artifact=dict(version=VERSION,columns=list(cols),train_tools=inner,members={f:{k:chosen[f][k] for k in ('model','params','alpha')} for f in members})
            atomic_dump(artifact,out/f'{family}_{test}.joblib')
        pd.DataFrame(metrics).to_csv(out/'robust_metrics.csv',index=False); pd.concat(predictions,ignore_index=True).to_csv(out/'robust_predictions.csv',index=False); pd.DataFrame(logs).to_csv(out/'robust_search.csv',index=False)
    return pd.DataFrame(metrics),pd.concat(predictions,ignore_index=True)

def predict_tool(bundle,df):
    """Complete available prefix of ONE tool, without wear labels, in cut order."""
    if df.tool.nunique()!=1: raise ValueError('Expected one tool')
    cols=bundle['columns']; d=ordered(df,cols)
    return np.mean([smooth(v['model'].predict(features(d,cols,f)),v['alpha']) for f,v in bundle['members'].items()],axis=0)
