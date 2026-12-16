"""Nested LOTO causal fusion of the frozen SVR Final and TCN Fusion search procedures."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import r2_score
from src import tcn_final as tf, svr_final as sf

VERSION='1.0.0'

def fuse(t,s,c,r):
    kind,a,b,d=r
    t,s,c=map(lambda x:np.asarray(x,dtype=float),(t,s,c))
    if kind=='fixed': w=np.full_like(t,a)
    elif kind=='cut': w=np.clip((c-a)/b,0,1)
    elif kind=='wear': w=np.clip((s-a)/b,0,1)
    elif kind=='adaptive': w=np.clip((s-a)/b,0,1)*np.clip(.5+(s-t)/d,0,1)
    elif kind=='residual': return t+a*tf.smooth(s-t,b)
    else: raise ValueError(kind)
    return t+w*(s-t)

def rules():
    return {'Hybrid Fixed':[('fixed',w,1,1) for w in np.linspace(0,1,11).tolist()],
            'Hybrid Late Cut':[('cut',a,b,1) for a in (100,150,200,225,250) for b in (25,50,100)],
            'Hybrid Late Wear':[('wear',a,b,1) for a in (80,100,120,140,160) for b in (20,40,60)],
            'Hybrid Adaptive':[('adaptive',a,b,d) for a in (80,100,120,140) for b in (20,40,60) for d in (10,30,60)],
            'Hybrid Residual':[('residual',a,b,1) for a in (.25,.5,.75,1.) for b in (.1,.25,.5,1.)]}

def run(data, arrays, base, ysv, out, prior, device, seeds=tf.SEEDS, epochs=80, patience=12,batch=16,top=2,draws=72,configs=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); cache=out/'cache';cache.mkdir(exist_ok=True); prior=Path(prior)/'cache'
    y=data['y'];g=data['tool'];cuts=data['cut'];a=data['features'];base=np.asarray(base,dtype=float);ysv=np.asarray(ysv,dtype=float)
    assert np.allclose(y,ysv,atol=1e-4,rtol=0) and base.shape==(len(y),21) and a.shape==(len(y),94)
    assert sorted(set(g))==['c1','c4','c6'] and np.array_equal(np.lexsort((cuts,g)),np.arange(len(y)))
    for t in sorted(set(g)): assert np.array_equal(cuts[g==t],np.arange(1,1+sum(g==t)))
    for v in (a,y,base,ysv,*arrays.values()): assert np.isfinite(v).all()
    cs=configs or tf.candidates()['TCN Fusion']; seeds=tuple(seeds)
    # Identical fingerprint to tcn_final.run: reuse only matching data/code/environment.
    h=hashlib.sha256();h.update(Path(tf.__file__).read_bytes());h.update(Path(tf.__file__).with_name('dl_tcn.py').read_bytes())
    for k,v in sorted(arrays.items()): h.update(k.encode());h.update(memoryview(np.ascontiguousarray(v)).cast('B'))
    for v in (a,y,g,cuts):h.update(np.ascontiguousarray(v).tobytes())
    h.update(str((torch.__version__,np.__version__,str(device),torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',epochs,patience,batch)).encode());sig=h.hexdigest()
    hits=0;miss=0
    def cached(c,tr,te,seed,val,ep):
        nonlocal hits,miss
        key=hashlib.sha256(json.dumps([sig,c,tr.tolist(),te.tolist(),seed,val,ep],sort_keys=True).encode()).hexdigest()
        for folder in (prior,cache):
            p=folder/(key+'.json');w=folder/(key+'.pt')
            if p.exists() and (val or w.exists()):
                r=json.loads(p.read_text());z=np.asarray(r['pred']); assert z.shape==(len(te),) and np.isfinite(z).all();hits+=1
                return z,r['epoch'],str(w.resolve())
        miss+=1;z,e,hist,state=tf.fit(arrays[c['key']],a,y,tr,te,c,seed,device,ep,patience,val,batch)
        w=cache/(key+'.pt');p=cache/(key+'.json')
        if not val:
            tmp=w.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,w)
        tf.atomic_json(p,dict(pred=z.tolist(),epoch=e,history=hist));return z,e,str(w.resolve())
    metrics=[];preds=[];search=[];inner=[];manifest={}
    def score(z,ids,late_weight=0):
        return float(np.mean([np.abs(p-ysv[j]).mean()+late_weight*np.abs(p-ysv[j])[cuts[j]>=253].mean() for p,j in zip(z,ids)]))
    def save():
        for name,rows in [('metrics',metrics),('predictions',preds),('search',search),('inner_predictions',inner)]:
            p=out/(name+'.csv');tmp=p.with_suffix('.tmp');pd.DataFrame(rows).to_csv(tmp,index=False);os.replace(tmp,p)
        tf.atomic_json(out/'manifest.json',manifest)
    for test in sorted(set(g)):
        tr=np.flatnonzero(g!=test);te=np.flatnonzero(g==test);vals=[v for v in sorted(set(g)) if v!=test];ids=[np.flatnonzero(g==v) for v in vals];trains=[np.flatnonzero((g!=test)&(g!=v)) for v in vals]
        results={}
        def evaluate(ci,s):results[ci,s]=[cached(cs[ci],i,j,s,True,epochs)[:2] for i,j in zip(trains,ids)]
        def ti(ci,ss,alpha):return [tf.smooth(np.mean([results[ci,s][v][0] for s in ss],axis=0),alpha) for v in range(2)]
        def ts(ci,ss,alpha):return float(np.mean([np.abs(z-y[j]).mean() for z,j in zip(ti(ci,ss,alpha),ids)]))
        for ci in range(len(cs)):evaluate(ci,seeds[0])
        finalists=sorted(range(len(cs)),key=lambda ci:ts(ci,seeds[:1],1.))[:top]
        for ci in finalists:
            for s in seeds[1:]:evaluate(ci,s)
        _,ci,alpha=min((ts(ci,seeds,al),ci,al) for ci in finalists for al in (1.,.5,.25,.1))
        tinner=ti(ci,seeds,alpha);tz=[];paths=[];eps=[]
        for s in seeds:
            ep=max(1,round(float(np.median([r[1] for r in results[ci,s]]))));z,_,w=cached(cs[ci],tr,te,s,False,ep);tz.append(z);paths.append(w);eps.append(ep)
        tout=tf.smooth(np.mean(tz,axis=0),alpha)
        opts=[];sp=sf.candidates(21,False,draws)
        for i,p in enumerate(sp):
            zz=[sf.make_model(p).fit(base[t],ysv[t]).predict(base[j]) for t,j in zip(trains,ids)]
            for al in (1.,.5,.25,.1):opts.append((score([sf.smooth(z,al) for z in zz],ids),i,al,zz))
        _,i,sa,zz=min(opts,key=lambda x:x[:3]);sinner=[sf.smooth(z,sa) for z in zz];sm=sf.make_model(sp[i]).fit(base[tr],ysv[tr]);sout=sf.smooth(sm.predict(base[te]),sa)
        sw=out/f'svr_{test}.joblib';joblib.dump(dict(model=sm,alpha=sa,params=sp[i]),sw)
        manifest[test]=dict(tcn=dict(config=cs[ci],alpha=alpha,epochs=eps,weights=paths),svr=dict(alpha=sa,params=sp[i],weights=sw.name),rules={})
        def emit(name,z):
            assert np.isfinite(z).all();e=z-ysv[te];late=cuts[te]>=253
            metrics.append(dict(model=name,test_tool=test,MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),R2=float(r2_score(ysv[te],z)),late_MAE=float(np.abs(e[late]).mean()),late_bias=float(e[late].mean())))
            preds.extend(dict(model=name,tool=test,cut=int(k),y_true=float(yt),y_pred=float(yp)) for k,yt,yp in zip(cuts[te],ysv[te],z))
        emit('TCN Fusion refit',tout);emit('SVR Final refit',sout)
        for j,t,s in zip(ids,tinner,sinner):
            inner.extend(dict(test_tool=test,tool=str(g[k]),cut=int(cuts[k]),y_true=float(ysv[k]),tcn=float(u),svr=float(v)) for k,u,v in zip(j,t,s))
        best=[]
        # Fixed in advance: total MAE + 0.5 * late MAE, same for all gate families.
        for name,rr in rules().items():
            choices=[]
            for r in rr:
                z=[fuse(t,s,cuts[j],r) for t,s,j in zip(tinner,sinner,ids)];sc=score(z,ids,.5);choices.append((sc,r));search.append(dict(test_tool=test,model=name,rule=json.dumps(r),score=sc,inner_MAE=score(z,ids)))
            sc,r=min(choices);emit(name,fuse(tout,sout,cuts[te],r));manifest[test]['rules'][name]=r;best.append((sc,name,r))
        # Include standalone endpoints as candidates: combining is not mandatory.
        best.extend([(score(tinner,ids,.5),'TCN Fusion refit',('fixed',0.,1,1)),(score(sinner,ids,.5),'SVR Final refit',('fixed',1.,1,1))])
        _,name,r=min(best);emit('Hybrid Nested Selected',fuse(tout,sout,cuts[te],r));manifest[test]['rules']['Hybrid Nested Selected']=r;manifest[test]['selected_family']=name
        save();print(test,'complete; TCN cache hits',hits,'new trainings',miss,'selected',name,flush=True)
    m=pd.DataFrame(metrics);p=pd.DataFrame(preds);assert len(m)==24 and len(p)==8*len(y) and not p.duplicated(['model','tool','cut']).any()
    return m,p
