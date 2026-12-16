"""RUL to first 150 um crossing, using frozen Hybrid Hysteresis predictions.
No training of wear models. Outer labels used only for evaluation.
"""
from pathlib import Path
import hashlib
import json
from itertools import product
import numpy as np
import pandas as pd

TOOLS = ('c1', 'c4', 'c6')
THRESHOLD = 150.0
HORIZON = 315  # forecast horizon in additional cuts, not the end of the record
NEAR = 50
VERSION = '1.0.0'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_crossing(cuts, wear, threshold=THRESHOLD):
    hits = np.flatnonzero(np.asarray(wear) >= threshold)
    return int(np.asarray(cuts)[hits[0]]) if len(hits) else None


def load(root):
    from src.hybrid_advanced import gate
    root = Path(root)
    prior = root / 'results/hybrid_optimization'
    adv = root / 'results/hybrid_advanced_optimization'
    paths = [prior/'inner_predictions.csv', prior/'predictions.csv', prior/'manifest.json',
             adv/'predictions.csv', adv/'manifest.json']
    require(all(p.is_file() for p in paths), 'Missing files:\n' + '\n'.join(str(p) for p in paths if not p.is_file()))
    manifest = json.loads(paths[-1].read_text(encoding='utf-8'))
    for name, value in manifest['source_hashes'].items():
        require(sha(prior/name) == value, f'Changed source: {name}')
    inner = pd.read_csv(paths[0]); outer = pd.read_csv(paths[1]); hybrid = pd.read_csv(paths[3])
    expected = {(t,v,c) for t in TOOLS for v in TOOLS if t!=v for c in range(1,316)}
    require(len(inner)==1890 and set(zip(inner.test_tool,inner.tool,inner.cut))==expected,
            'Invalid inner splits')
    require(np.isfinite(inner[['y_true','tcn','svr']]).all().all(), 'Invalid inner values')
    reference = hybrid[hybrid.model=='Hybrid Hysteresis'].copy()
    require(len(reference)==945 and set(zip(reference.tool,reference.cut))=={(t,c) for t in TOOLS for c in range(1,316)}, 'Invalid outer coverage')
    require(np.isfinite(reference[['y_true','y_pred']]).all().all(),'Invalid outer values')
    def get(t, model):
        q=outer[(outer.tool==t)&(outer.model==model)].sort_values('cut')
        require(np.array_equal(q.cut,np.arange(1,316)),f'Invalid outer {t}/{model}')
        return q
    folds={}; truth={}
    for t in TOOLS:
        q=reference[reference.tool==t].sort_values('cut'); truth[t]=q.y_true.to_numpy(float)
        tcn=get(t,'TCN Fusion refit');svr=get(t,'SVR Final refit')
        rule=manifest['rules'][t]['Hybrid Hysteresis']['rule']
        require(rule[0]=='hysteresis','Unexpected hybrid rule')
        z=gate(tcn.y_pred,svr.y_pred,q.cut,rule)[0]
        require(np.allclose(z,q.y_pred,rtol=0,atol=1e-8),f'Hybrid reproduction failed: {t}')
        for a in (tcn,svr):
            require(np.allclose(a.y_true,q.y_true,rtol=0,atol=1e-4),'Outer label mismatch')
        iv={}
        for v in TOOLS:
            if v==t: continue
            a=inner[(inner.test_tool==t)&(inner.tool==v)].sort_values('cut')
            iv[v]=(gate(a.tcn,a.svr,a.cut,rule)[0],a.y_true.to_numpy(float))
        folds[t]=(q.y_pred.to_numpy(float),iv)
    for t,(_,iv) in folds.items():
        for v,(_,y) in iv.items():
            require(np.allclose(y,truth[v],rtol=0,atol=1e-4),f'Inner label mismatch: {t}/{v}')
    # Actual labels are separated from the predictor API below.
    return folds,truth,{str(p.relative_to(root)):sha(p) for p in paths}


def crossing_time(y):
    t=first_crossing(np.arange(1,len(y)+1),y)
    require(t is not None, 'Training or evaluation curve did not reach threshold')
    return t


def slope(y):
    if len(y)<2: return 0.
    x=np.arange(len(y),dtype=float); x-=x.mean()
    return float(x @ y / (x @ x))


def stats(z,w):
    """Compute causal local slope, robust slope, acceleration and log slope."""
    n=len(z); s=np.zeros(n); robust=s.copy(); acc=s.copy(); log=s.copy()
    for i in range(1,n):
        a=z[max(0,i-w+1):i+1]; s[i]=slope(a)
        ids=np.unique(np.linspace(0,len(a)-1,min(12,len(a))).round().astype(int))
        j,k=np.triu_indices(len(ids),1); robust[i]=np.median((a[ids[k]]-a[ids[j]])/(ids[k]-ids[j]))
        log[i]=slope(np.log(np.maximum(a,1.)))
        if len(a)>=5:
            x=np.linspace(-1,0,len(a)); coef=np.polynomial.polynomial.polyfit(x,a,2)
            acc[i]=max(0.,2*coef[2]/(len(a)-1)**2)
    return s,robust,acc,log


def candidates():
    # Parameter grid is fixed before any outer RUL results are seen.
    out=[('Age Baseline',0,0.,0.)]
    for w in (15,30,50,80,120):
        for a in (0.,.25,.5):
            out.extend((f,w,a,0.) for f in ('Linear','Robust','Exponential'))
            for k in (.25,1.): out.append(('Polynomial',w,a,k))
    for w in (15,30,50):
        for a,k in product((0.,.25,.5),(.25,.5,.75)):
            out.append(('Adaptive',w,a,k))
    for w,a,k in product((15,30,50),(0.,.25,.5),(0.,1.,3.)):
        out.append(('Reference',w,a,k))
    return out


def forecast_bank(wear, reference_curves, rules=None):
    """Only predicted wear prefix and training-tool reference curves enter here.
    Returns capped RUL in cuts. Zero is latched once predicted wear crosses 150.
    A prediction of 315 means the crossing is outside or at the forecast horizon.
    """
    wear=np.asarray(wear,dtype=float); refs=[np.asarray(r,dtype=float) for r in reference_curves]
    require(wear.ndim==1 and len(wear)>0 and np.isfinite(wear).all(),'Invalid wear history')
    require(bool(refs) and all(r.ndim==1 and np.isfinite(r).all() for r in refs),'Invalid reference history')
    rules=candidates() if rules is None else list(rules)
    cut=np.arange(1,len(wear)+1); life=[crossing_time(r) for r in refs]
    age=np.maximum(0.,np.median(life)-cut); gap=np.maximum(0.,THRESHOLD-wear)
    reached=np.maximum.accumulate(wear>=THRESHOLD)
    windows={w for f,w,_,_ in rules if w and f!='Reference'}
    windows|={2*w for f,w,_,_ in rules if f=='Adaptive'}
    cache={w:stats(wear,w) for w in windows}
    refcache={}
    def divide(d,v):
        return np.divide(d,v,out=np.full_like(d,float(HORIZON)),where=v>1e-8)
    def reference(w,k):
        key=(w,k)
        if key in refcache:return refcache[key]
        # Match current estimated wear and trailing slope to historical training states.
        ss=stats(wear,w)[0]; estimates=[]
        for r,end in zip(refs,life):
            a=r[:end]; cs=np.arange(1,end+1); rs=stats(a,w)[0]
            distance=((wear[:,None]-a[None,:])/20.)**2 + ((ss[:,None]-rs[None,:])/.5)**2
            distance+=k*((cut[:,None]-cs[None,:])/80.)**2
            # Weighted mean over 5 closest training states, not the test trajectory.
            idx=np.argsort(distance,axis=1,kind='stable')[:,:5]
            d=np.take_along_axis(distance,idx,axis=1); weights=1./(1.+d)
            estimates.append((weights*(end-cs[idx])).sum(axis=1)/weights.sum(axis=1))
        refcache[key]=np.mean(estimates,axis=0);return refcache[key]
    out={}
    for rule in rules:
        f,w,a,k=rule
        if f=='Age Baseline': raw=age.copy()
        elif f=='Reference': raw=reference(w,k).copy()
        else:
            s,robust,acc,log=cache[w]
            if f=='Linear': raw=divide(gap,s)
            elif f=='Robust': raw=divide(gap,robust)
            elif f=='Exponential': raw=divide(np.maximum(0.,np.log(THRESHOLD/np.maximum(wear,1.))),log)
            elif f=='Polynomial':
                # Monotone future trend: gap = v*h + (acc/2)*h^2.
                v=np.maximum(s,0.); q=k*acc
                raw=divide(2*gap,v+np.sqrt(v*v+2*q*gap))
            elif f=='Adaptive': raw=divide(gap,k*s+(1-k)*cache[2*w][0])
            else: raise ValueError(f)
            # In short histories there is not enough slope evidence.
            raw=np.where(cut<5,age,raw)
        raw=np.clip(raw,0,HORIZON)
        z=np.clip((1-a)*raw+a*age,0,HORIZON)
        if f!='Age Baseline': z=np.where(reached,0.,z)
        require(np.isfinite(z).all(),f'Non-finite RUL {rule}')
        out[rule]=z
    return out


def metrics(z,y):
    end=crossing_time(y); cut=np.arange(1,len(y)+1); actual=np.maximum(end-cut,0)
    valid=cut<=end; near=valid&(actual<=NEAR); before=cut<end
    e=z-actual; alarm=np.flatnonzero(z<=1e-8)
    first=int(cut[alarm[0]]) if len(alarm) else None
    return dict(MAE=float(np.mean(abs(e[valid]))),RMSE=float(np.sqrt(np.mean(e[valid]**2))),
                near_MAE=float(np.mean(abs(e[near]))),bias=float(np.mean(e[valid])),
                near_bias=float(np.mean(e[near])),early_zero_rate=float(np.mean(z[before]<=1e-8)),
                capped_rate=float(np.mean(z[valid]>=HORIZON-1e-8)),n=int(valid.sum()),n_near=int(near.sum()),
                true_crossing=end,first_zero=first,first_zero_error=None if first is None else first-end)


def objective(z,y):
    m=metrics(z,y);return m['MAE']+.5*m['near_MAE']


def run(root, out=None):
    root=Path(root); out=Path(out or root/'results/rul_prediction');out.mkdir(parents=True,exist_ok=True)
    folds,truth,hashes=load(root)
    rules=candidates(); families=list(dict.fromkeys(r[0] for r in rules))
    rows=[]; pred=[]; search=[]; selected={}; audit=[]
    for t in TOOLS:
        wear,iv=folds[t]; train=sorted(iv)
        # For each inner validation tool, the reference is ONLY the other inner training tool.
        banks={v:forecast_bank(iv[v][0],[iv[u][1] for u in train if u!=v],rules) for v in train}
        def score(vectors):return float(np.mean([objective(vectors[v],iv[v][1]) for v in train]))
        scores={r:score({v:banks[v][r] for v in train}) for r in rules}
        for r,s in scores.items():search.append(dict(test_tool=t,family=r[0],rule=json.dumps(r),inner_score=s))
        best={f:min((r for r in rules if r[0]==f),key=lambda r:(scores[r],r)) for f in families}
        # Fixed, equal-weight median over best non-age candidates; compare as an extra candidate.
        members=[best[f] for f in families if f!='Age Baseline']
        inner_ens={v:np.median([banks[v][r] for r in members],axis=0) for v in train}
        family_scores={f:scores[r] for f,r in best.items()};family_scores['Ensemble']=score(inner_ens)
        search.append(dict(test_tool=t,family='Ensemble',rule=json.dumps(members),inner_score=family_scores['Ensemble']))
        chosen=min(family_scores,key=lambda f:(family_scores[f],f))
        selected[t]={'train_tools':train,'family_rules':{f:list(r) for f,r in best.items()},
                     'ensemble_members':[list(r) for r in members],'inner_scores':family_scores,'selected_family':chosen}
        # The outer predictor receives only estimated wear and training-tool labels.
        references=[iv[v][1] for v in train]
        ob=forecast_bank(wear,references,list(best.values()))
        plans={f:ob[r] for f,r in best.items()};plans['Ensemble']=np.median([ob[r] for r in members],axis=0)
        plans['Nested Selected']=plans[chosen]
        # Check all selected family rules on 12 fixed prefixes (not chosen from labels).
        prefixes=[1,2,4,5,15,30,50,80,120,200,253,314]
        for n in prefixes:
            pb=forecast_bank(wear[:n],references,list(best.values()))
            for f,r in best.items():
                require(np.allclose(pb[r],plans[f][:n],rtol=0,atol=1e-8),f'Prefix mismatch {t}/{f}/{n}')
            require(np.allclose(np.median([pb[r] for r in members],axis=0),plans['Ensemble'][:n],rtol=0,atol=1e-8),f'Ensemble prefix mismatch {t}/{n}')
        audit.append(dict(tool=t,selected_family=chosen,prefix_checks=len(prefixes)*len(family_scores)))
        # Outer ground truth is first used for metric calculation here (apart from input consistency checks).
        y=truth[t]; end=crossing_time(y); cut=np.arange(1,len(y)+1)
        for f,z in plans.items():
            rows.append(dict(model=f,tool=t,**metrics(z,y)))
            pred.extend(dict(model=f,tool=t,cut=int(c),wear_true=float(yt),wear_pred=float(wp),
                             rul_true=max(end-int(c),0),rul_pred=float(p),evaluate=bool(c<=end),
                             capped=bool(p>=HORIZON-1e-8)) for c,yt,wp,p in zip(cut,y,wear,z))
        print(t,'selected:',chosen,'inner J:',round(family_scores[chosen],3),flush=True)
    m=pd.DataFrame(rows);p=pd.DataFrame(pred);s=pd.DataFrame(search)
    require(len(m)==27 and len(p)==8505 and not p.duplicated(['model','tool','cut']).any(),'Invalid output coverage')
    summary=m.groupby('model').agg(MAE=('MAE','mean'),RMSE=('RMSE','mean'),near_MAE=('near_MAE','mean'),
        bias=('bias','mean'),near_bias=('near_bias','mean'),MAE_std=('MAE','std'),worst_MAE=('MAE','max'),
        early_zero_rate=('early_zero_rate','mean'),capped_rate=('capped_rate','mean')).reset_index().sort_values('MAE')
    for name,frame in [('metrics',m),('predictions',p),('summary',summary),('search',s),('audit',pd.DataFrame(audit))]:
        frame.to_csv(out/f'{name}.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(version=VERSION,threshold=THRESHOLD,horizon=HORIZON,near=NEAR,
        candidate_count=len(rules)+1,objective='mean inner MAE + 0.5 * near MAE',source_hashes=hashes,selected=selected,
        evaluation='exploratory outer LOTO; upstream hybrid inner predictions reused for RUL selection',
        evaluation_window='cuts 1 through first observed threshold crossing inclusive; tool-macro average'),indent=2),encoding='utf-8')
    return m,p,summary
