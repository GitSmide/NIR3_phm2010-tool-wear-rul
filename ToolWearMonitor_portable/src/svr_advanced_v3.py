"""Advanced SVR: causal features, nested LOTO, resumable TPE search."""
from pathlib import Path
import hashlib, json, warnings, importlib.metadata as md
from collections import Counter
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize._optimize import BracketError
import numpy as np
import pandas as pd
import optuna
import joblib
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.feature_selection import SelectKBest, f_regression, VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import rbf_kernel, linear_kernel
from sklearn.base import BaseEstimator, TransformerMixin

VERSION='3.0.0'
TOOLS=('c1','c4','c6')
FAMILIES=('absolute','relative','dynamic','extended')
SEEDS=(1703,1704,1705)
POST=('raw','ema10','ema25','ema50','adaptive')

class Clip(BaseEstimator,TransformerMixin):
    def __init__(self,bound=5.): self.bound=bound
    def fit(self,X,y=None): return self
    def transform(self,X): return np.clip(X,-self.bound,self.bound)

class MixedKernel:
    def __init__(self,gamma,weight): self.gamma=gamma; self.weight=weight
    def __call__(self,X,Y):
        return self.weight*rbf_kernel(X,Y,gamma=self.gamma/X.shape[1])+(1-self.weight)*linear_kernel(X,Y)/X.shape[1]

def select_columns(cols,group):
    base=[c for c in cols if c.endswith(('_mean','_rms','_std')) and c!='F_resultant_rms']
    if group=='base': return base
    if group=='amplitude': return [c for c in base if not c.endswith('_mean')]
    if group=='force': return [c for c in cols if c.startswith(('Fx_','Fy_','Fz_','F_resultant_'))]
    if group=='vibration': return [c for c in cols if c.startswith(('ax_','ay_','az_'))]
    if group=='no_h1040': return [c for c in cols if '_h1040_' not in c]
    return list(cols)

class CausalFeatures:
    """Pass complete ordered prefixes for each tool, never future rows."""
    def __init__(self,cols,p): self.cols=tuple(cols); self.p=dict(p)
    def fit(self,df):
        self.selected=select_columns(self.cols,self.p['group'])
        if not self.selected: raise ValueError('Empty feature group')
        x=df[self.selected].to_numpy(float)
        self.floor=np.maximum(np.median(np.abs(x),axis=0)*.05,1e-10)
        return self
    def transform(self,df):
        df=df.reset_index(drop=True)
        x=df[self.selected].to_numpy(float); out=None
        for _,g in df.groupby('tool',sort=False):
            idx=g.index.to_numpy(); a=x[idx]; s=pd.DataFrame(a)
            if not np.array_equal(g.cut.to_numpy(),np.arange(1,len(g)+1)):
                raise ValueError('Each tool must be a complete ordered prefix from cut 1')
            parts=[a]
            if self.p['family'] in ('relative','dynamic','extended'):
                n=self.p['ref']; ref=s.expanding().median().to_numpy(copy=True)
                if len(a)>n: ref[n:]=ref[n-1]
                rel=np.arcsinh((a-ref)/np.maximum(np.abs(ref),self.floor))
                parts += [rel]
            if self.p['family'] in ('dynamic','extended'):
                w=self.p['window']; avg=s.rolling(w,min_periods=1).mean().to_numpy()
                prev=a[np.maximum(np.arange(len(a))-w+1,0)]
                delta=np.arcsinh((a-prev)/np.maximum(np.abs(prev),self.floor))
                parts += [avg,delta]
            z=np.concatenate(parts,axis=1)
            if out is None: out=np.empty((len(df),z.shape[1]))
            out[idx]=z
        if not np.isfinite(out).all(): raise ValueError('Nonfinite engineered features')
        return out

def suggest(t,family):
    p={'family':family,'group':t.suggest_categorical('group',['base','amplitude'] if family!='extended' else ['all','no_h1040','force','vibration'])}
    if family!='absolute': p['ref']=t.suggest_categorical('ref',[1,3,5,10])
    if family in ('dynamic','extended'): p['window']=t.suggest_categorical('window',[3,5,10,20,40])
    p.update(scale=t.suggest_categorical('scale',['standard','robust','power']),clip=t.suggest_categorical('clip',[3.,5.,8.,20.]),k=t.suggest_categorical('k',[5,10,15,20,30,50,80,'all']),kernel=t.suggest_categorical('kernel',['rbf','linear','poly','mixed']),C=t.suggest_float('C',.1,100.,log=True),epsilon=t.suggest_float('epsilon',.001,.15,log=True))
    if p['kernel']!='linear': p['gamma']=t.suggest_float('gamma',.003,3.,log=True)
    if p['kernel']=='poly': p['degree']=t.suggest_categorical('degree',[2,3]); p['coef0']=t.suggest_categorical('coef0',[0.,1.])
    if p['kernel']=='mixed': p['weight']=t.suggest_float('weight',.2,.95)
    return p

class AdaptiveSVR:
    def __init__(self,cols,p): self.cols=tuple(cols); self.p=dict(p)
    def fit(self,df):
        p=self.p; self.features=CausalFeatures(self.cols,p).fit(df); x=self.features.transform(df)
        scaler=RobustScaler() if p['scale']=='robust' else StandardScaler()
        steps=[('variance',VarianceThreshold()),('scale',scaler),('clip',Clip(p['clip']))]
        if p['scale']=='power': steps.append(('power',PowerTransformer()))
        # select after fitting variance filter; avoid k exceeding actual dimension
        nv=int(np.sum(np.var(x,axis=0)>0)); k='all' if p['k']=='all' or p['k']>=nv else p['k']
        steps.append(('select',SelectKBest(f_regression,k=k)))
        d=nv if k=='all' else k
        kernel=p['kernel']; gamma=p.get('gamma',1.)/max(d,1)
        if kernel=='mixed': kernel=MixedKernel(p['gamma'],p['weight'])
        steps.append(('svr',SVR(kernel=kernel,C=p['C'],epsilon=p['epsilon'],gamma=gamma,degree=p.get('degree',3),coef0=p.get('coef0',0.),cache_size=128,max_iter=100000)))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=ConvergenceWarning)
            self.model=TransformedTargetRegressor(regressor=Pipeline(steps),transformer=StandardScaler()).fit(x,df.VB_max.to_numpy(float))
        if self.model.regressor_.named_steps['svr'].fit_status_!=0: raise ValueError('SVR did not converge')
        return self
    def predict(self,df):
        y=self.model.predict(self.features.transform(df))
        if not np.isfinite(y).all(): raise ValueError('Nonfinite SVR predictions')
        return y

def postprocess(pred,mode):
    p=np.asarray(pred,float); z=p.copy()
    if mode=='raw': return z
    for i in range(1,len(p)):
        a={'ema10':.1,'ema25':.25,'ema50':.5,'adaptive':.1}[mode]
        if mode=='adaptive': a=.1+.4*min(abs(p[i]-z[i-1])/20.,1.)
        z[i]=z[i-1]+a*(p[i]-z[i-1])
    return z

def inner_predictions(train,cols,p):
    ans=[]
    for tool in sorted(train.tool.unique()):
        tr=train[train.tool!=tool]; va=train[train.tool==tool]
        model=AdaptiveSVR(cols,p).fit(tr); ans.append((va.VB_max.to_numpy(float),model.predict(va)))
    return ans

def best_post(pairs):
    return min((float(np.mean([np.abs(y-postprocess(p,m)).mean() for y,p in pairs])),m) for m in POST)

def fingerprint(df,cols,source=None):
    h=hashlib.sha256(Path(__file__).read_bytes() if source is None else source)
    h.update(pd.util.hash_pandas_object(df[['tool','cut','VB_max',*cols]],index=False).values.tobytes())
    h.update(json.dumps(list(cols)).encode())
    if source is None:
        h.update(json.dumps({p:md.version(p) for p in ('numpy','pandas','scikit-learn','scipy','optuna')},sort_keys=True).encode())
    return h.hexdigest()[:16]

def safe_params(family):
    p=dict(group='all' if family=='extended' else 'base',scale='standard',clip=5.,k='all',kernel='rbf',C=1.,epsilon=.05,gamma=.1)
    if family!='absolute': p['ref']=5
    if family in ('dynamic','extended'): p['window']=5
    return p


def preflight(df,cols):
    """Check every family on each inner training/validation pair and full refit before TPE."""
    for tool in TOOLS:
        train=df[df.tool!=tool]
        for family in FAMILIES:
            p=dict(safe_params(family),family=family)
            try:
                pairs=inner_predictions(train,cols,p)
                score,_=best_post(pairs)
                AdaptiveSVR(cols,p).fit(train)
                if not np.isfinite(score): raise ValueError('Nonfinite preflight score')
            except Exception as e:
                raise RuntimeError(f'Preflight failed: outer={tool}, family={family}: {type(e).__name__}: {e}') from e
            print(f'Preflight {tool} {family}: OK',flush=True)


def run(df,cols,out,trials_per_seed=170,seeds=SEEDS):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    df=df.sort_values(['tool','cut']).reset_index(drop=True); cols=list(cols)
    assert len(df)==945 and set(df.tool)==set(TOOLS) and not df.duplicated(['tool','cut']).any()
    assert all(list(g.cut)==list(range(1,316)) for _,g in df.groupby('tool'))
    assert np.isfinite(df[cols+['VB_max']].to_numpy(float)).all()
    if trials_per_seed<1 or not seeds: raise ValueError('Positive trial budget and at least one seed required')
    print(f'SVR ADVANCED VERSION {VERSION} | {Path(__file__).resolve()}',flush=True)
    preflight(df,cols)
    key=fingerprint(df,cols); storage='sqlite:///'+(out/f'search_{key}.sqlite3').resolve().as_posix()
    # Copy only completed absolute trials with matching source/data fingerprint.
    legacy=[]
    for version in ('v1','v2'):
        source=Path(__file__).with_name(f'svr_advanced_{version}.txt')
        if source.exists():
            path=out/f'search_{fingerprint(df,cols,source.read_bytes())}.sqlite3'
            if path.exists(): legacy.append(('sqlite:///'+path.resolve().as_posix(),path.name))
    print('Database:',storage,flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records=[]; predictions=[]; search=[]
    for tool in TOOLS:
        train=df[df.tool!=tool]; test=df[df.tool==tool]; chosen=[]; fitted={}
        for family in FAMILIES:
            candidates=[]
            for seed in seeds:
                study=optuna.create_study(study_name=f'{tool}_{family}_{seed}',storage=storage,load_if_exists=True,direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=30))
                if not study.trials:
                    if family=='absolute':
                        imported=[]
                        for old_storage,old_name in legacy:
                            try:
                                old=optuna.load_study(study_name=study.study_name,storage=old_storage)
                            except KeyError:
                                continue
                            valid=[t for t in old.trials if t.state==optuna.trial.TrialState.COMPLETE and t.value is not None and np.isfinite(t.value) and t.user_attrs.get('config')]
                            if len(valid)>len(imported): imported=valid
                        if imported:
                            study.add_trials(imported[:trials_per_seed])
                            print(f'{study.study_name}: imported {min(len(imported),trials_per_seed)} completed absolute trials',flush=True)
                safe=safe_params(family)
                # Always evaluate a validated safe starting point, even when old completed trials fill the budget.
                if not any(t.state==optuna.trial.TrialState.COMPLETE and t.params==safe for t in study.trials):
                    if not any(t.state==optuna.trial.TrialState.WAITING for t in study.trials):
                        study.enqueue_trial(safe)
                def objective(t):
                    p=suggest(t,family)
                    try:
                        pairs=inner_predictions(train,cols,p); score,mode=best_post(pairs)
                        t.set_user_attr('config',p); t.set_user_attr('post',mode); t.set_user_attr('raw_MAE',float(np.mean([np.abs(y-pr).mean() for y,pr in pairs])))
                        if not np.isfinite(score): raise ValueError('Nonfinite inner score')
                        return score
                    except (ValueError,FloatingPointError,OverflowError,BracketError) as e:
                        t.set_user_attr('failure',str(e)); raise optuna.TrialPruned(str(e))
                done=sum(t.state.is_finished() for t in study.trials)
                waiting=sum(t.state==optuna.trial.TrialState.WAITING for t in study.trials)
                study.optimize(objective,n_trials=max(waiting,trials_per_seed-done,0),n_jobs=1,gc_after_trial=False)
                # A database with exhausted invalid trials must not block recovery.
                if not any(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials):
                    study.enqueue_trial(safe_params(family))
                    study.optimize(objective,n_trials=1,n_jobs=1)
                counts=Counter(t.state.name for t in study.trials)
                failures=Counter(t.user_attrs.get('failure','not recorded') for t in study.trials if t.state==optuna.trial.TrialState.PRUNED)
                print(f'{study.study_name}: {dict(counts)}; rejected={dict(failures)}',flush=True)
                completed=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
                if not completed:
                    failures=Counter(t.user_attrs.get('failure','(no reason recorded)') for t in study.trials)
                    print(f'No valid trials: {tool} {family} {seed}; reasons: {dict(failures)}',flush=True)
                candidates.extend(completed)
                for t in study.trials:
                    search.append(dict(test_tool=tool,family=family,seed=seed,trial=t.number,state=t.state.name,inner_MAE=t.value,params=json.dumps(t.params),post=t.user_attrs.get('post'),raw_MAE=t.user_attrs.get('raw_MAE'),failure=t.user_attrs.get('failure')))
            pd.DataFrame(search).to_csv(out/'advanced_search.csv',index=False)
            if not candidates: raise RuntimeError(f'No valid trials for any seed: {tool} {family}; see failure reasons above')
            for b in sorted(candidates,key=lambda t:t.value):
                p=b.user_attrs['config']
                try:
                    pairs=inner_predictions(train,cols,p); score,mode=best_post(pairs)
                    fitted[family]=AdaptiveSVR(cols,p).fit(train)
                    break
                except (ValueError,FloatingPointError,OverflowError,BracketError) as e:
                    print(f'Candidate rejected during refit: {tool} {family}: {e}',flush=True)
            else:
                raise RuntimeError(f'No candidate converged on full training fold: {tool} {family}')
            chosen.append((score,family,p,mode,pairs))
            print(f'{tool} {family}: inner MAE={score:.3f}, {mode}',flush=True)
            pd.DataFrame(search).to_csv(out/'advanced_search.csv',index=False)
        chosen.sort(key=lambda z:z[0])
        raw={f:m.predict(test) for f,m in fitted.items()}
        def record(name,pr,score,params,models,mode):
            y=test.VB_max.to_numpy(float); err=pr-y; late=test.cut.to_numpy()>=253
            records.append(dict(model=name,test_tool=tool,MAE=np.abs(err).mean(),RMSE=np.sqrt(np.mean(err**2)),R2=r2_score(y,pr),Late_MAE=np.abs(err[late]).mean(),Late_Bias=err[late].mean(),inner_MAE=score,params=json.dumps(params),post=mode))
            predictions.append(pd.DataFrame(dict(model=name,tool=tool,cut=test.cut.to_numpy(),y_true=y,y_pred=pr)))
            joblib.dump(dict(models=models,post=mode,params=params,columns=cols,train_tools=sorted(train.tool.unique()),fingerprint=key),out/f'{name}_{tool}.joblib')
        for score,f,p,mode,pairs in chosen:
            rawscore=float(np.mean([np.abs(y-pr).mean() for y,pr in pairs]))
            record(f'{f}_raw',raw[f],rawscore,p,[fitted[f]],'raw')
            record(f'{f}_causal',postprocess(raw[f],mode),score,p,[fitted[f]],mode)
        top=chosen[:3]; ensemble_pairs=[(top[0][4][i][0],np.mean([z[4][i][1] for z in top],axis=0)) for i in range(2)]
        es,em=best_post(ensemble_pairs); ep=np.mean([raw[z[1]] for z in top],axis=0); emodels=[fitted[z[1]] for z in top]; eparams=[z[2] for z in top]
        record('ensemble',postprocess(ep,em),es,eparams,emodels,em)
        score,f,p,mode,_=chosen[0]
        if es<score: record('nested_selected',postprocess(ep,em),es,eparams,emodels,em)
        else: record('nested_selected',postprocess(raw[f],mode),score,p,[fitted[f]],mode)
        pd.DataFrame(records).to_csv(out/'advanced_metrics.csv',index=False); pd.concat(predictions,ignore_index=True).to_csv(out/'advanced_predictions.csv',index=False)
    return pd.DataFrame(records),pd.concat(predictions,ignore_index=True)
