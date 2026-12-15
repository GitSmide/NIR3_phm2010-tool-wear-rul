"""Causal RUL refinement using frozen wear predictions and training references."""
from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
from src.rul_prediction import (load, metrics, crossing_time, forecast_bank, candidates, TOOLS, THRESHOLD, HORIZON, require, sha)


def bank(z, refs):
    z=np.asarray(z,float); t=np.arange(1,len(z)+1); gap=np.maximum(0,THRESHOLD-z)
    reached=np.maximum.accumulate(z>=THRESHOLD)
    life=[crossing_time(r) for r in refs]
    age=np.maximum(0,np.median(life)-t)
    out={}
    def put(rule,v):
        out[rule]=np.where(reached,0,np.clip(v,0,HORIZON))
    for w in (15,35,70):
        def slope(a):
            return np.array([(a[i]-a[max(0,i-w)])/max(1,min(i,w)) for i in range(len(a))])
        s=slope(z)
        for align,vel,age_weight in product((0.,.5,1.),(0.,1.,3.),(0.,.5,2.)):
            estimates=[]; distances=[]
            for r,end in zip(refs,life):
                r=np.asarray(r[:end]); u=np.arange(1,end+1); rs=slope(r)
                # Alignment uses only first observed wear of each trajectory.
                a=z[:,None]-r[None,:]-align*(z[0]-r[0])
                d=(a/20)**2+vel*((s[:,None]-rs[None,:])/.5)**2+age_weight*((t[:,None]-u[None,:])/80)**2
                ids=np.argsort(d,axis=1,kind='stable')[:,:5]; dd=np.take_along_axis(d,ids,axis=1)
                weights=1/(1+dd); estimates.append((weights*(end-u[ids])).sum(1)/weights.sum(1)); distances.append(dd[:,0])
            e=np.array(estimates); d=np.array(distances); weights=1/(1+d)
            ref=(e*weights).sum(0)/weights.sum(0)
            family='Alignment' if align else 'Velocity'
            put((family,w,align,vel,age_weight),ref)
            for k in (.25,.5):
                trend=np.divide(gap,np.maximum(s,.05)); trend=np.minimum(trend,HORIZON)
                trend=np.where(t<5,age,trend)
                put(('Reference + Trend',w,align,vel,age_weight,k),(1-k)*ref+k*trend)
            for discount in (.75,.9):
                put(('Conservative',w,align,vel,age_weight,discount),ref*discount)
    # Compare two causal scales, with a fixed mean or minimum aggregation.
    for a,v,k in product((0.,.5,1.),(0.,1.,3.),(0.,.5,2.)):
        f='Alignment' if a else 'Velocity'; x=out[(f,15,a,v,k)]; y=out[(f,70,a,v,k)]
        for mode in ('mean','min'):
            put(('Multiscale',a,v,k,mode),(x+y)/2 if mode=='mean' else np.minimum(x,y))
    return out


def objective(z,y):
    m=metrics(z,y); end=crossing_time(y); actual=end-np.arange(1,end+1); e=z[:end]-actual
    return m['MAE']+.5*m['near_MAE']+.5*np.maximum(e,0).mean()+.5*np.maximum(e[actual<=50],0).mean()


def run(root):
    root=Path(root); old=root/'results/rul_prediction'; out=root/'results/rul_optimization'; out.mkdir(parents=True,exist_ok=True)
    folds,truth,hashes=load(root)
    previous=pd.read_csv(old/'predictions.csv'); manifest=json.loads((old/'manifest.json').read_text(encoding='utf-8'))
    require(manifest['source_hashes']==hashes,'Previous RUL input hashes differ')
    require(len(previous)==8505 and not previous.duplicated(['model','tool','cut']).any(),'Invalid previous RUL coverage')
    rows=[]; predictions=[]; search=[]; selections={}
    for t in TOOLS:
        z,iv=folds[t]; train=sorted(iv)
        inner={v:bank(iv[v][0],[iv[u][1] for u in train if u!=v]) for v in train}
        rules=list(inner[train[0]]); scores={r:float(np.mean([objective(inner[v][r],iv[v][1]) for v in train])) for r in rules}
        best={f:min((r for r in rules if r[0]==f),key=lambda r:(scores[r],r)) for f in sorted({r[0] for r in rules})}
        # Include the original Reference search in the same conservative inner objective.
        rr=[r for r in candidates() if r[0]=='Reference']
        ib={v:forecast_bank(iv[v][0],[iv[u][1] for u in train if u!=v],rr) for v in train}
        rs={r:float(np.mean([objective(ib[v][r],iv[v][1]) for v in train])) for r in rr}
        br=min(rr,key=lambda r:(rs[r],r)); scores.update(rs); best['Reference retuned']=br
        for r,s in scores.items(): search.append(dict(tool=t,rule=json.dumps(r),inner_score=s))
        refs=[iv[v][1] for v in train]; ob=bank(z,refs)
        plans={f:ob[r] for f,r in best.items() if f!='Reference retuned'}
        plans['Reference retuned']=forecast_bank(z,refs,[br])[br]
        chosen=min(best,key=lambda f:(scores[best[f]],f)); plans['Nested conservative']=plans[chosen]
        for f in ('Reference','Nested Selected','Age Baseline'):
            q=previous[(previous.tool==t)&(previous.model==f)].sort_values('cut')
            require(np.array_equal(q.cut,np.arange(1,316)) and np.allclose(q.wear_pred,z,atol=1e-8,rtol=0),'Previous predictions mismatch')
            plans['Previous '+f]=q.rul_pred.to_numpy(float)
        for n in (1,5,35,70,150,220,314):
            pb=bank(z[:n],refs)
            for f,r in best.items():
                a=forecast_bank(z[:n],refs,[r])[r] if f=='Reference retuned' else pb[r]
                require(np.allclose(a,plans[f][:n],atol=1e-8,rtol=0),'Causality failure')
        selections[t]=dict(selected=chosen,rules={f:list(r) for f,r in best.items()},inner_score=scores[best[chosen]])
        y=truth[t]; end=crossing_time(y)
        for f,p in plans.items():
            require(np.isfinite(p).all() and np.all((p>=0)&(p<=HORIZON)),'Invalid RUL')
            rows.append(dict(model=f,tool=t,**metrics(p,y)))
            predictions.extend(dict(model=f,tool=t,cut=i,wear_pred=float(z[i-1]),rul_true=max(0,end-i),rul_pred=float(a),evaluate=i<=end) for i,a in enumerate(p,1))
        print(t,chosen, 'rules:',len(scores),flush=True)
    m=pd.DataFrame(rows); p=pd.DataFrame(predictions)
    require(not p.duplicated(['model','tool','cut']).any(),'Duplicate predictions')
    s=m.groupby('model').agg(MAE=('MAE','mean'),RMSE=('RMSE','mean'),near_MAE=('near_MAE','mean'),bias=('bias','mean'),near_bias=('near_bias','mean'),worst_MAE=('MAE','max'),early_zero_rate=('early_zero_rate','mean')).reset_index().sort_values('MAE')
    for name,df in [('metrics',m),('predictions',p),('summary',s),('search',pd.DataFrame(search))]: df.to_csv(out/f'{name}.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(source_hashes=hashes,previous_sha=sha(old/'predictions.csv'),selected=selections,objective='MAE + .5 near MAE + .5 mean positive error + .5 near positive error',evaluation='exploratory; same three tools; prefix checks passed'),indent=2),encoding='utf-8')
    return m,p,s
