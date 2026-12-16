"""Synthetic end-to-end plumbing test; not experimental results."""
import tempfile, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from src import ablation_study as ab
from src.features import extract_extended_features, extract_base_features
from src.hybrid_advanced import gate

rng=np.random.default_rng(1703)
raw=rng.normal(size=(5000,7))
bc=list(extract_base_features(raw)); ec=list(extract_extended_features(raw))
assert len(bc)==21 and len(ec)==94
assert len(ab.mask_columns(bc,ab.CHANNELS[:3]))==9
assert len(ab.mask_columns(ec,ab.CHANNELS[:3]))==42
assert len(ab.mask_columns(ec,ab.CHANNELS[3:6]))==39
assert len(ab.mask_columns(ec,ab.CHANNELS[6:]))==13
p=rng.normal(size=315)
assert np.allclose(ab.undo_ema(ab.tf.smooth(p,.1),.1),p)
g=np.repeat(ab.TOOLS,315); c=np.tile(np.arange(1,316),3); y=45+c*.4+np.repeat([0,5,10],315); n=len(c)
x=rng.normal(size=(n,7,32)).astype(np.float32); a=rng.normal(size=(n,94)).astype(np.float32); b=rng.normal(size=(n,21))
f=pd.DataFrame(b,columns=bc).assign(tool=g,cut=c,VB_max=y); e=pd.DataFrame(a,columns=ec).assign(tool=g,cut=c,VB_max=y)
data=dict(X=x,tool=g,cut=c,y=y.astype(np.float32),features=a)
r=['hysteresis',110,10,.25]
params=dict(scale='standard',clip=None,k='all',C=10,gamma='scale',epsilon=1,window=1)
with tempfile.TemporaryDirectory() as td:
    root=Path(td); p1=root/'results/hybrid_optimization'; p2=root/'results/hybrid_advanced_optimization'; p1.mkdir(parents=True); p2.mkdir(parents=True)
    manifest={t:dict(tcn=dict(config=dict(key='8192'),alpha=.25,epochs=[1,1,1]),svr=dict(params=params,alpha=.1)) for t in ab.TOOLS}
    (p1/'manifest.json').write_text(json.dumps(manifest)); (p2/'manifest.json').write_text(json.dumps({'rules':{t:{'Hybrid Hysteresis':{'rule':r}} for t in ab.TOOLS}}))
    zz=[]; hh=[]
    for t in ab.TOOLS:
        idx=g==t; s=y[idx]+1.; z=y[idx]-2.
        for name,v in [('SVR Final refit',s),('TCN Fusion refit',z)]: zz.append(pd.DataFrame(dict(model=name,tool=t,cut=c[idx],y_true=y[idx],y_pred=v)))
        hh.append(pd.DataFrame(dict(model='Hybrid Hysteresis',tool=t,cut=c[idx],y_true=y[idx],y_pred=gate(z,s,c[idx],r)[0])))
    pd.concat(zz).to_csv(p1/'predictions.csv',index=False); pd.concat(hh).to_csv(p2/'predictions.csv',index=False)
    calls=[]
    def fake_fit(x,a,y,tr,te,cfg,seed,device,ep,validation,batch):
        assert not validation and not set(tr)&set(te)
        calls.append((len(tr),len(te),seed))
        return np.full(len(te),float(y[tr].mean())),1,[],{}
    with patch.object(ab,'load_dl_data',return_value=data),patch.object(ab.pd,'read_parquet',side_effect=lambda p:f if 'base' in str(p) else e),patch.object(ab,'load_raw',return_value=(a,b,{'8192':x})),patch.object(ab.tf,'fit',side_effect=fake_fit):
        m,p,s=ab.run(root,torch.device('cpu'))
    assert len(calls)==54 and len(m)==39 and len(p)==12285 and len(s)==13
print('Synthetic ablation plumbing: OK (TCN fit and full-pass I/O mocked)')
