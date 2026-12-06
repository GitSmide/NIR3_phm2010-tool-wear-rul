"""Causal gate search on saved nested predictions; no base-model training."""
from pathlib import Path
import json, hashlib, itertools
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
VERSION='1.0.0'
TOOLS=('c1','c4','c6')

def ema(x,a):
    z=np.array(x,dtype=float,copy=True)
    for i in range(1,len(z)): z[i]=a*z[i]+(1-a)*z[i-1]
    return z

def gate(t,s,c,r):
    t,s,c=map(lambda x:np.asarray(x,dtype=float),(t,s,c))
    k,a,b,d=r
    clip=lambda x:np.clip(x,0,1)
    if k=='fixed': w=np.full_like(t,a)
    elif k=='cut': w=clip((c-a)/b)
    elif k=='wear': w=clip((s-a)/b)
    elif k=='adaptive': w=clip((s-a)/b)*clip(.5+(s-t)/d)
    elif k=='residual': return t+a*ema(s-t,b),np.full_like(t,np.nan)
    elif k=='sigmoid': w=1/(1+np.exp(-np.clip((s-a)/b,-60,60)))
    elif k=='trend':
        i=np.arange(len(s)); j=np.maximum(0,i-int(d)); v=(s-s[j])/np.maximum(1,i-j)
        w=clip((s-a+20*np.clip(v,-2,2))/b)
    elif k=='hysteresis':
        w=np.empty_like(s); active=False
        for i,x in enumerate(s):
            if x>=a: active=True
            elif x<=a-b: active=False
            w[i]=1. if active else 0.
        w=ema(w,d)
    elif k=='monotonic': w=np.maximum.accumulate(clip((s-a)/b)*clip(.5+(s-t)/d))
    elif k=='smooth': w=ema(clip((s-a)/b),d)
    else: raise ValueError(k)
    return t+w*(s-t),w

def rules():
    prod=lambda k,A,B,D:[(k,*x) for x in itertools.product(A,B,D)]
    return {
        'Hybrid Fixed':prod('fixed',np.linspace(0,1,11).tolist(),[1],[1]),
        'Hybrid Late Cut':prod('cut',[100,150,200,225,250],[25,50,100],[1]),
        'Hybrid Late Wear':prod('wear',[80,100,120,140,160],[20,40,60],[1]),
        'Hybrid Adaptive':prod('adaptive',[80,100,120,140],[20,40,60],[10,30,60]),
        'Hybrid Residual':prod('residual',[.25,.5,.75,1.],[.1,.25,.5,1.],[1]),
        'Hybrid Sigmoid':prod('sigmoid',[90,110,130,150],[5,10,20,30],[1]),
        'Hybrid Trend':prod('trend',[80,100,120,140,160],[20,40,60],[5,15,30]),
        'Hybrid Hysteresis':prod('hysteresis',[90,110,130,150],[10,20,40],[.25,.5,1.]),
        'Hybrid Monotonic':prod('monotonic',[80,100,120,140],[20,40,60],[10,30,60]),
        'Hybrid Smooth Gate':prod('smooth',[80,100,120,140,160],[20,40,60],[.1,.25,.5])}

def validate(q):
    q=q.sort_values('cut'); assert np.array_equal(q.cut.to_numpy(),np.arange(1,316)), 'Missing/duplicate cuts'
    assert np.isfinite(q[['y_true','tcn','svr']].to_numpy()).all()
    return q

def evaluate(q,r):
    return gate(q.tcn,q.svr,q.cut,r)[0]

def scores(q,z):
    e=z-q.y_true.to_numpy(); late=q.cut.to_numpy()>=253
    return dict(MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),R2=float(r2_score(q.y_true,z)),late_MAE=float(np.abs(e[late]).mean()),late_bias=float(e[late].mean()))

def run(prior,out):
    prior,out=Path(prior),Path(out);out.mkdir(parents=True,exist_ok=True)
    files=['inner_predictions.csv','predictions.csv','manifest.json']; hashes={f:hashlib.sha256((prior/f).read_bytes()).hexdigest() for f in files}
    inner=pd.read_csv(prior/files[0]); outer=pd.read_csv(prior/files[1]); old=json.loads((prior/files[2]).read_text())
    assert len(inner)==1890 and not inner.duplicated(['test_tool','tool','cut']).any()
    assert set(inner.test_tool)==set(TOOLS) and set(inner.tool)==set(TOOLS) and (inner.test_tool!=inner.tool).all()
    assert len(outer)==7560 and not outer.duplicated(['model','tool','cut']).any()
    t=outer[outer.model=='TCN Fusion refit'][['tool','cut','y_true','y_pred']].rename(columns={'y_pred':'tcn'})
    s=outer[outer.model=='SVR Final refit'][['tool','cut','y_true','y_pred']].rename(columns={'y_pred':'svr','y_true':'ys'})
    q=t.merge(s,on=['tool','cut'],validate='one_to_one');assert len(q)==945 and np.allclose(q.y_true,q.ys,rtol=0,atol=1e-8)
    # All gate rules must be causal and finite, including every prefix boundary.
    rng=np.random.default_rng(1703); ss=rng.normal(130,30,315);tt=rng.normal(120,30,315);cc=np.arange(1,316)
    rr=rules()
    for r in itertools.chain.from_iterable(rr.values()):
        z,w=gate(tt,ss,cc,r);assert np.isfinite(z).all()
        for n in (1,5,30,100,253,314): assert np.allclose(z[:n],gate(tt[:n],ss[:n],cc[:n],r)[0],rtol=0,atol=1e-12)
    metrics=[]; predictions=[]; search=[]; manifest={}
    for test in TOOLS:
        v=[validate(inner[(inner.test_tool==test)&(inner.tool==g)]) for g in TOOLS if g!=test]
        x=validate(q[q.tool==test]); candidates=[]; manifest[test]={}
        # Outer labels are not accessed by selection. Only saved inner predictions/labels.
        for name,rs in rr.items():
            for i,r in enumerate(rs):
                m=[scores(a,evaluate(a,r)) for a in v]; ma=np.mean([a['MAE'] for a in m]); late=np.mean([a['late_MAE'] for a in m]);
                candidates.append((name,i,r,float(ma),float(late)))
                search.append(dict(test_tool=test,model=name,rule=json.dumps(r),inner_MAE=ma,inner_late_MAE=late,score=ma+.5*late,late_priority_score=ma+late))
        def choose(pool,weight): return min(pool,key=lambda a:(a[3]+weight*a[4],a[0],a[1]))
        selected={name:choose([a for a in candidates if a[0]==name],.5) for name in rr}
        selected['Hybrid Advanced Selected']=choose(candidates,.5)
        selected['Hybrid Late Priority']=choose(candidates,1.)
        plans={name:(a[2],a[0],a[3],a[4]) for name,a in selected.items()}
        plans['TCN Fusion refit']=(('fixed',0.,1,1),'baseline',None,None)
        plans['SVR Final refit']=(('fixed',1.,1,1),'baseline',None,None)
        plans['Hybrid Nested Selected (prior)']=(tuple(old[test]['rules']['Hybrid Nested Selected']),'prior',None,None)
        for name,(r,family,ma,late) in plans.items():
            z,w=gate(x.tcn,x.svr,x.cut,r)
            if name=='Hybrid Nested Selected (prior)':
                p=outer[(outer.tool==test)&(outer.model=='Hybrid Nested Selected')].sort_values('cut');assert np.allclose(z,p.y_pred,rtol=0,atol=1e-8),'Prior reproduction failed'
            manifest[test][name]=dict(rule=r,family=family,inner_MAE=ma,inner_late_MAE=late)
            metrics.append(dict(model=name,test_tool=test,**scores(x,z)))
            predictions.extend(dict(model=name,tool=test,cut=int(k),y_true=float(y),y_pred=float(p),svr_weight=float(wi)) for k,y,p,wi in zip(x.cut,x.y_true,z,w))
        print(test, 'selected:',manifest[test]['Hybrid Advanced Selected'],flush=True)
    m,p,s=pd.DataFrame(metrics),pd.DataFrame(predictions),pd.DataFrame(search)
    assert len(m)==45 and len(p)==14175 and not p.duplicated(['model','tool','cut']).any()
    assert np.isfinite(p[['y_true','y_pred']]).all().all()
    summary=m.groupby('model').agg(MAE_mean=('MAE','mean'),RMSE_mean=('RMSE','mean'),R2_mean=('R2','mean'),MAE_std=('MAE','std'),MAE_worst=('MAE','max'),late_MAE_mean=('late_MAE','mean'),late_bias_mean=('late_bias','mean')).sort_values('MAE_mean')
    for name,frame in [('metrics',m),('predictions',p),('search',s),('summary',summary.reset_index())]: frame.to_csv(out/(name+'.csv'),index=False)
    (out/'manifest.json').write_text(json.dumps(dict(version=VERSION,source_hashes=hashes,source_manifest=str((prior/'manifest.json').resolve()),rules=manifest),indent=2))
    return m,p,summary
