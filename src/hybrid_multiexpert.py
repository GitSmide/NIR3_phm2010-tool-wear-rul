"""Frozen experts; nested selection of causal convex mixing rules."""
from pathlib import Path
import hashlib, json, itertools
import numpy as np
import pandas as pd
from .hybrid_advanced import gate, rules, scores
TOOLS=('c1','c4','c6')
EXPERTS={'Fusion':'TCN Fusion refit','MT raw':'TCN Multi-Task raw','MT causal':'TCN Multi-Task causal','Delta':'TCN Delta causal','Trend':'TCN Trend causal','MT ensemble':'TCN Multi-Task Ensemble causal'}
VERSION='1.0.0'

def aligned(q, keys):
    q=q.sort_values(keys).reset_index(drop=True)
    assert not q.duplicated(keys).any(), 'Duplicate keys'
    assert np.isfinite(q[['y_true','y_pred']]).all().all()
    return q

def load(prior,mt):
    a=pd.read_csv(prior/'inner_predictions.csv').rename(columns={'tool':'val_tool'})
    b=pd.read_csv(prior/'predictions.csv')
    mi=pd.read_csv(mt/'inner_predictions.csv'); mo=pd.read_csv(mt/'predictions.csv')
    ik=['test_tool','val_tool','cut']; ok=['tool','cut']
    assert len(a)==1890 and not a.duplicated(ik).any()
    x=b[b.model==EXPERTS['Fusion']][ok+['y_true','y_pred']].rename(columns={'y_pred':'Fusion'})
    s=b[b.model=='SVR Final refit'][ok+['y_true','y_pred']].rename(columns={'y_pred':'svr','y_true':'ys'})
    x=x.merge(s,on=ok,validate='one_to_one'); assert len(x)==945 and np.allclose(x.y_true,x.ys,rtol=0,atol=1e-4)
    a=a.rename(columns={'tcn':'Fusion'})
    for key,name in list(EXPERTS.items())[1:]:
        for frame,source,keys in [(a,mi,ik),(x,mo,ok)]:
            q=aligned(source[source.model==name],keys)
            assert len(q)==len(frame), (name,len(q),len(frame))
            joined=frame[keys+['y_true']].merge(q[keys+['y_true','y_pred']],on=keys,validate='one_to_one',suffixes=('','_other'))
            assert len(joined)==len(frame) and np.allclose(joined.y_true,joined.y_true_other,rtol=0,atol=1e-4),name
            frame[key]=joined.y_pred.to_numpy()
    for frame,groups in [(a,['test_tool','val_tool']),(x,['tool'])]:
        assert np.isfinite(frame[['y_true','svr',*EXPERTS]].to_numpy()).all()
        for _,q in frame.groupby(groups): assert np.array_equal(np.sort(q.cut),np.arange(1,316))
    assert set(zip(a.test_tool,a.val_tool))=={(t,v) for t in TOOLS for v in TOOLS if t!=v}
    assert set(x.tool)==set(TOOLS)
    return a,x

def predict(q,plan):
    names,weights,r=plan
    t=q[list(names)].to_numpy()@np.array(weights)
    return gate(t,q.svr,q.cut,r)[0]

def candidates():
    h=rules()['Hybrid Hysteresis']; sig=rules()['Hybrid Sigmoid']; fixed=rules()['Hybrid Fixed']
    out={}
    for family,names in [('Hybrid Hysteresis',['Fusion']),('Hybrid MT Hysteresis',['MT raw','MT causal']),('Hybrid Delta Hysteresis',['Delta']),('Hybrid Trend Hysteresis',['Trend'])]:
        out[family]=[((n,),(1.,),r) for n in names for r in h]
    out['Hybrid TCN Ensemble']=[(ns,tuple([1/len(ns)]*len(ns)),r) for n in (2,3) for ns in itertools.combinations(EXPERTS,n) for r in h]
    out['Hybrid Multi-Expert']=[(( 'Fusion',n),(w,1-w),r) for n in list(EXPERTS)[1:] for w in (.25,.5,.75) for r in h+sig+fixed]
    return out

def select(v,plans):
    rows=[]
    for p in plans:
        m=[scores(q,predict(q,p)) for q in v]
        ma=float(np.mean([d['MAE'] for d in m])); la=float(np.mean([d['late_MAE'] for d in m]))
        rows.append((ma+.5*la,ma,la,p))
    return min(rows,key=lambda a:a[0]),rows

def run(prior,advanced,mt,out):
    prior,advanced,mt,out=map(Path,(prior,advanced,mt,out)); out.mkdir(parents=True,exist_ok=True)
    a,x=load(prior,mt); old=pd.read_csv(advanced/'predictions.csv'); oldmanifest=json.loads((advanced/'manifest.json').read_text())
    pools=candidates(); metrics=[]; predictions=[]; search=[]; manifest={}
    for test in TOOLS:
        v=[a[(a.test_tool==test)&(a.val_tool==g)].sort_values('cut') for g in TOOLS if g!=test]
        q=x[x.tool==test].sort_values('cut'); choices={}
        for name,plans in pools.items():
            best,rows=select(v,plans); choices[name]=best
            search.extend(dict(test_tool=test,model=name,score=r[0],inner_MAE=r[1],inner_late_MAE=r[2],plan=json.dumps(r[3])) for r in rows)
        choices['Hybrid Expert Selected']=min(choices.values(),key=lambda z:z[0])
        # Baselines are included in evaluation, not the new candidate pool.
        for name,r in [('SVR Final refit',('fixed',1.,1,1)),('TCN Fusion refit',('fixed',0.,1,1))]:
            choices[name]=select(v,[(('Fusion',),(1.,),r)])[0]
        manifest[test]={}
        for name,(obj,ma,la,p) in choices.items():
            z=predict(q,p); assert np.isfinite(z).all()
            for k in (1,5,50,253,314): np.testing.assert_allclose(z[:k],predict(q.iloc[:k],p),atol=1e-10,rtol=0)
            if name=='Hybrid Hysteresis':
                prev=old[(old.model==name)&(old.tool==test)].sort_values('cut'); assert len(prev)==315
                np.testing.assert_allclose(z,prev.y_pred,rtol=0,atol=1e-8)
                assert list(p[2])==oldmanifest['rules'][test][name]['rule']
            metrics.append(dict(model=name,test_tool=test,**scores(q,z)))
            predictions.extend(dict(model=name,tool=test,cut=int(k),y_true=float(y),y_pred=float(f)) for k,y,f in zip(q.cut,q.y_true,z))
            manifest[test][name]=dict(plan=p,inner_score=obj,inner_MAE=ma,inner_late_MAE=la)
        print(test,'selected',manifest[test]['Hybrid Expert Selected'],flush=True)
    m,p,s=map(pd.DataFrame,(metrics,predictions,search)); assert len(m)==27 and len(p)==8505 and not p.duplicated(['model','tool','cut']).any()
    summary=m.groupby('model').agg(MAE_mean=('MAE','mean'),RMSE_mean=('RMSE','mean'),R2_mean=('R2','mean'),MAE_std=('MAE','std'),MAE_worst=('MAE','max'),late_MAE_mean=('late_MAE','mean'),late_bias_mean=('late_bias','mean')).sort_values('MAE_mean')
    for name,f in [('metrics',m),('predictions',p),('search',s),('summary',summary.reset_index())]: f.to_csv(out/(name+'.csv'),index=False)
    sources=[prior/'inner_predictions.csv',prior/'predictions.csv',mt/'inner_predictions.csv',mt/'predictions.csv',advanced/'predictions.csv',advanced/'manifest.json']
    (out/'manifest.json').write_text(json.dumps(dict(version=VERSION,source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},rules=manifest),indent=2))
    return m,p,summary
