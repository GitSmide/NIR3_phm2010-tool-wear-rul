"""Frozen experts, causal learned gate and bounded residual. Outer LOTO."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from src.hybrid_advanced import gate, scores, validate, TOOLS

VERSION='1.0.0'
NAMES=('Hybrid Logistic Gate','Hybrid Neural Gate','Hybrid Residual Ridge','Hybrid Residual SVR','Hybrid Gate + Residual')

def features(q):
    s=q.svr.to_numpy(float); t=q.tcn.to_numpy(float); i=np.arange(len(q))
    def slope(a,k):
        j=np.maximum(i-k,0); return (a-a[j])/np.maximum(i-j,1)
    return np.column_stack([s,t,s-t,slope(s,5),slope(t,5),slope(s,20),slope(t,20)])

def fit_gate(X,t,s,y,neural=False):
    d=X.shape[1]; hidden=4
    def logits(p,x):
        if not neural:return x@p[:d]+p[d]
        return np.tanh(x@p[:d*hidden].reshape(d,hidden)+p[d*hidden:d*hidden+hidden])@p[-hidden-1:-1]+p[-1]
    def objective(p):
        e=(t+expit(logits(p,X))*(s-t)-y)/20
        return np.mean(np.sqrt(1+e*e)-1)+.05*np.sum(p*p)
    n=d+1 if not neural else d*hidden+2*hidden+1
    rng=np.random.default_rng(1703)
    starts=[np.zeros(n)] if not neural else [rng.normal(0,.15,n) for _ in range(3)]
    results=[minimize(objective,p,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10}) for p in starts]
    valid=[r for r in results if r.success and np.isfinite(r.fun) and np.isfinite(r.x).all()]
    if not valid:raise RuntimeError('Gate optimization failed: '+str([r.message for r in results]))
    return min(valid,key=lambda r:r.fun).x

def weights(X,p,neural):
    d=X.shape[1]; h=4
    z=np.tanh(X@p[:d*h].reshape(d,h)+p[d*h:d*h+h])@p[-h-1:-1]+p[-1] if neural else X@p[:d]+p[d]
    return expit(z)

def fit(groups,name):
    X=np.concatenate([features(q) for q in groups]); sc=StandardScaler().fit(X); X=np.clip(sc.transform(X),-5,5)
    t=np.concatenate([q.tcn.to_numpy(float) for q in groups]); s=np.concatenate([q.svr.to_numpy(float) for q in groups]); y=np.concatenate([q.y_true.to_numpy(float) for q in groups]); p=None; residual=None
    neural=name=='Hybrid Neural Gate'
    if name in (NAMES[0],NAMES[1],NAMES[4]): p=fit_gate(X,t,s,y,neural)
    base=t+(s-t)*(weights(X,p,neural) if p is not None else .5)
    if name in (NAMES[2],NAMES[3],NAMES[4]):
        residual=SVR(C=3,epsilon=.1,gamma='scale',max_iter=100000) if name==NAMES[3] else Ridge(alpha=100)
        residual.fit(X,(y-base)/20)
        if getattr(residual,'fit_status_',0)!=0:raise RuntimeError('Residual SVR did not converge')
    return dict(name=name,scaler=sc,p=p,neural=neural,residual=residual)

def predict(model,q):
    X=np.clip(model['scaler'].transform(features(q)),-5,5); t=q.tcn.to_numpy(float);s=q.svr.to_numpy(float)
    w=weights(X,model['p'],model['neural']) if model['p'] is not None else np.full(len(q),.5)
    correction=np.clip(20*model['residual'].predict(X),-20,20) if model['residual'] is not None else np.zeros(len(q))
    return np.maximum(0,t+w*(s-t)+correction),w,correction

def run(prior,advanced,out):
    prior,advanced,out=map(Path,(prior,advanced,out));out.mkdir(parents=True,exist_ok=True)
    inner=pd.read_csv(prior/'inner_predictions.csv');outer=pd.read_csv(prior/'predictions.csv'); old=json.loads((advanced/'manifest.json').read_text())
    assert len(inner)==1890 and not inner.duplicated(['test_tool','tool','cut']).any() and (inner.test_tool!=inner.tool).all()
    assert set(inner.test_tool)==set(TOOLS) and set(inner.tool)==set(TOOLS)
    assert len(outer)==7560 and not outer.duplicated(['model','tool','cut']).any()
    t=outer[outer.model=='TCN Fusion refit'][['tool','cut','y_true','y_pred']].rename(columns={'y_pred':'tcn'})
    s=outer[outer.model=='SVR Final refit'][['tool','cut','y_true','y_pred']].rename(columns={'y_pred':'svr','y_true':'ys'})
    x=t.merge(s,on=['tool','cut'],validate='one_to_one');assert len(x)==945 and np.allclose(x.y_true,x.ys,rtol=0,atol=1e-8)
    saved=pd.read_csv(advanced/'predictions.csv'); metrics=[]; predictions=[]; search=[]; manifest={}
    for test in TOOLS:
        v=[validate(inner[(inner.test_tool==test)&(inner.tool==g)]) for g in TOOLS if g!=test]
        q=validate(x[x.tool==test]); r=tuple(old['rules'][test]['Hybrid Hysteresis']['rule']); models={}; proxy={}
        # Cross-tool proxy, NOT independent meta-validation: base predictions have reciprocal training dependence.
        for name in NAMES:
            vals=[]
            for i in range(2):
                model=fit([v[1-i]],name); z,_,_=predict(model,v[i]); m=scores(v[i],z);vals.append(m['MAE']+.5*m['late_MAE'])
            proxy[name]=float(np.mean(vals));models[name]=fit(v,name)
        # Hysteresis parameters were already selected using both inner tools; do not compare its optimistic score to proxy.
        selected=min(proxy,key=lambda k:(proxy[k],k)); manifest[test]={'selected':selected,'proxy_scores':proxy,'hysteresis_rule':r}
        search.extend(dict(test_tool=test,model=k,proxy_score=val) for k,val in proxy.items())
        z,w=gate(q.tcn,q.svr,q.cut,r); expected=saved[(saved.model=='Hybrid Hysteresis')&(saved.tool==test)].sort_values('cut')
        assert len(expected)==315 and np.allclose(z,expected.y_pred,rtol=0,atol=1e-8)
        plans={'Hybrid Hysteresis':(z,w,np.zeros(len(q))),'TCN Fusion refit':(q.tcn.to_numpy(),np.zeros(len(q)),np.zeros(len(q))),'SVR Final refit':(q.svr.to_numpy(),np.ones(len(q)),np.zeros(len(q)))}
        for name,model in models.items():
            z,w,c=predict(model,q); plans[name]=(z,w,c)
            for n in (1,5,30,100,253,314):
                for full,short in zip((z,w,c),predict(model,q.iloc[:n])):np.testing.assert_allclose(full[:n],short,rtol=0,atol=1e-9)
            np.testing.assert_allclose(z,predict(model,q.drop(columns=['y_true','ys']))[0],rtol=0,atol=1e-9)
            joblib.dump(model,out/(test+'_'+name.replace(' ','_')+'.joblib'))
        plans['Hybrid Learned Selected']=plans[selected]
        for name,(z,w,c) in plans.items():
            metrics.append(dict(model=name,test_tool=test,**scores(q,z)))
            predictions.extend(dict(model=name,tool=test,cut=int(k),y_true=float(y),y_pred=float(p),svr_weight=float(a),correction=float(b)) for k,y,p,a,b in zip(q.cut,q.y_true,z,w,c))
        print(test,'proxy selected:',selected,flush=True)
    m,p,s=pd.DataFrame(metrics),pd.DataFrame(predictions),pd.DataFrame(search)
    assert len(m)==27 and len(p)==8505 and not p.duplicated(['model','tool','cut']).any() and np.isfinite(p[['y_true','y_pred','svr_weight','correction']]).all().all()
    summary=m.groupby('model').agg(MAE_mean=('MAE','mean'),RMSE_mean=('RMSE','mean'),R2_mean=('R2','mean'),MAE_std=('MAE','std'),MAE_worst=('MAE','max'),late_MAE_mean=('late_MAE','mean'),late_bias_mean=('late_bias','mean')).sort_values('MAE_mean')
    for name,frame in [('metrics',m),('predictions',p),('search',s),('summary',summary.reset_index())]:frame.to_csv(out/(name+'.csv'),index=False)
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (prior/'inner_predictions.csv',prior/'predictions.csv',advanced/'manifest.json',advanced/'predictions.csv',Path(__file__))}
    (out/'manifest.json').write_text(json.dumps(dict(version=VERSION,hashes=hashes,selection='reciprocal cross-tool proxy; not independent',folds=manifest),indent=2))
    return m,p,summary
