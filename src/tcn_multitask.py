"""Nested LOTO multitask TCN. Auxiliary targets never enter inference."""
from pathlib import Path
import hashlib,json,os,random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import r2_score
from src.tcn_final import MultiTCN, preprocess, atomic_json, smooth
VERSION='1.0.0'
SEEDS=(1703,1704,1705)

def configs():
    controls=[dict(key=k,width=w,depth=d,dropout=p,attention=False,lr=lr,wd=wd,history=0,delta=0.,trend=0.,consistency=0.) for k,w,d,p,lr,wd in [('8192',32,4,.15,.001,.0001),('16384',48,5,.25,.0005,.001),('local',32,4,.15,.001,.0001)]]
    return {'TCN MT Control':controls,'TCN Delta':[{**c,'delta':v} for c in controls for v in (.2,.5)],'TCN Trend':[{**c,'trend':v} for c in controls for v in (.2,.5)],'TCN Multi-Task':[{**c,'delta':v,'trend':v} for c in controls for v in (.2,.5)],'TCN Temporal Multi-Task':[{**c,'delta':.2,'trend':.2,'history':h} for c in controls for h in (5,10,20)],'TCN Consistency':[{**c,'delta':.2,'trend':.2,'consistency':v} for c in controls for v in (.1,.3)]}

def lag_indices(groups,cuts,k):
    out=np.arange(len(groups))
    for t in np.unique(groups):
        idx=np.flatnonzero(groups==t); idx=idx[np.argsort(cuts[idx])]
        if not np.array_equal(cuts[idx],np.arange(1,len(idx)+1)): raise ValueError('Expected consecutive cuts beginning at 1')
        out[idx]=idx[np.maximum(np.arange(len(idx))-k,0)]
    return out

def history_features(a,g,cuts,h):
    if not h: return np.empty((len(a),0),np.float32)
    ids=np.stack([lag_indices(g,cuts,k) for k in range(h)],axis=1)
    z=a[ids]; return np.concatenate([z.mean(1),a-z[:,-1]],axis=1).astype(np.float32)

def targets(y,g,cuts):
    p=lag_indices(g,cuts,1); q=lag_indices(g,cuts,10)
    return np.stack([y,y-y[p],(y-y[q])/np.maximum(cuts-cuts[q],1)],axis=1).astype(np.float32),p

class Model(nn.Module):
    def __init__(self,c,nh):
        super().__init__(); self.local=c['key']=='local'; self.core=MultiTCN(c['width'],c['depth'],c['dropout'],c['attention'],True,self.local)
        n=self.core.head[0].in_features; self.core.head=nn.Identity()
        self.hist=nn.Sequential(nn.Linear(nh,32),nn.LayerNorm(32),nn.GELU()) if nh else None
        self.head=nn.Sequential(nn.Linear(n+(32 if nh else 0),64),nn.GELU(),nn.Dropout(c['dropout']))
        self.wear=nn.Linear(64,1); self.delta=nn.Linear(64,1); self.trend=nn.Linear(64,1)
    def forward(self,x,a,h):
        z=self.core(x,a)
        if self.hist is not None: z=torch.cat([z,self.hist(h)],1)
        z=self.head(z); return torch.cat([self.wear(z),self.delta(z),self.trend(z)],1)

def fit(x,a,y,g,cuts,tr,te,c,seed,device,epochs=80,patience=12,batch=16,validation=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    assert not set(g[tr]) & set(g[te]); h=history_features(a,g,cuts,c['history']); p=lag_indices(g,cuts,1)
    target=np.zeros((len(y),3),np.float32); target[tr],_=targets(y[tr],g[tr],cuts[tr])
    assert np.isin(p[tr],tr).all()
    norm=preprocess(x,a,y,tr); hm=h[tr].mean(0); hs=np.maximum(h[tr].std(0),1e-8); tm=target[tr].mean(0); ts=np.maximum(target[tr].std(0),1e-3)
    model=Model(c,h.shape[1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['wd']); rng=np.random.default_rng(seed)
    def tensor(z): return torch.as_tensor(np.ascontiguousarray(z,dtype=np.float32),device=device)
    def inputs(ids):
        z=(x[ids]-norm['mean'][:,None])/norm['sd'][:,None]; f=(a[ids]-norm['fm'])/norm['fs']; f[:,~norm['keep']]=0
        return tensor(z),tensor(np.clip(f,-5,5)),tensor(np.clip((h[ids]-hm)/hs,-5,5))
    def infer():
        model.eval()
        with torch.inference_mode(): return np.concatenate([model(*inputs(te[i:i+batch])).cpu().numpy() for i in range(0,len(te),batch)])*ts+tm
    best=np.inf; ep=0; state=None; hist=[]
    for e in range(1,epochs+1):
        model.train(); ids=rng.permutation(tr); total=0.
        for i in range(0,len(ids),batch):
            j=ids[i:i+batch]; opt.zero_grad(set_to_none=True); z=model(*inputs(j)); t=tensor((target[j]-tm)/ts)
            loss=F.smooth_l1_loss(z[:,0],t[:,0]); mask=tensor((cuts[j]>1).astype(np.float32)); denom=mask.sum().clamp_min(1)
            for k,name in [(1,'delta'),(2,'trend')]:
                loss=loss+c[name]*(F.smooth_l1_loss(z[:,k],t[:,k],reduction='none')*mask).sum()/denom
            if c['consistency']:
                prev=model(*inputs(p[j]))[:,0]; diff=(z[:,0]-prev)*float(ts[0]); aux=z[:,1]*float(ts[1])+float(tm[1]); loss=loss+c['consistency']*(F.smooth_l1_loss(diff/float(ts[1]),aux/float(ts[1]),reduction='none')*mask).sum()/denom
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); total+=float(loss.detach())*len(j)
        row=dict(epoch=e,train_loss=total/len(tr))
        if validation:
            err=float(np.abs(infer()[:,0]-y[te]).mean()); row['val_MAE']=err
            if err<best-1e-6: best=err; ep=e; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        hist.append(row)
        if validation and e-ep>=patience: break
    if validation:
        if state is None: raise FloatingPointError('No valid epoch')
        model.load_state_dict(state)
    else: ep=e
    pred=infer(); assert np.isfinite(pred).all()
    return pred,ep,hist,dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},config=c,norm=norm,hm=hm,hs=hs,tm=tm,ts=ts,seed=seed,epochs=ep)

def run(data,arrays,out,device,seeds=SEEDS,epochs=80,patience=12,batch=16,top=2,grid=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); cache=out/'cache'; cache.mkdir(exist_ok=True)
    a=np.asarray(data['features'],np.float32); y=np.asarray(data['y'],np.float32); g=np.asarray(data['tool']).astype(str); cuts=np.asarray(data['cut'],int); tools=sorted(set(g)); grid=grid or configs()
    assert len(tools)==3 and a.shape[1]==94 and len(seeds)>0
    assert np.array_equal(np.lexsort((cuts,g)),np.arange(len(g)))
    assert np.isfinite(a).all() and np.isfinite(y).all()
    h=hashlib.sha256()
    for name in ('tcn_multitask.py','tcn_final.py','dl_tcn.py'): h.update(Path(__file__).with_name(name).read_bytes())
    for k,v in sorted(arrays.items()): h.update(k.encode()); h.update(memoryview(np.ascontiguousarray(v)).cast('B'))
    for v in (a,y,g,cuts): h.update(v.tobytes())
    h.update(str((torch.__version__,np.__version__,str(device),torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',epochs,patience,batch)).encode()); sig=h.hexdigest()
    metrics=[]; predictions=[]; search=[]; inner=[]; manifest=[]
    def cached(c,tr,te,s,val,ep):
        key=hashlib.sha256(json.dumps([sig,c,tr.tolist(),te.tolist(),s,val,ep],sort_keys=True).encode()).hexdigest(); p=cache/(key+'.json'); w=cache/(key+'.pt')
        if p.exists() and (val or w.exists()):
            r=json.loads(p.read_text()); return np.asarray(r['pred']),r['epoch'],w
        z,e,hist,state=fit(arrays[c['key']],a,y,g,cuts,tr,te,c,s,device,ep,patience,batch,val)
        if not val:
            tmp=w.with_suffix('.tmp'); torch.save(state,tmp); os.replace(tmp,w)
        atomic_json(p,dict(pred=z.tolist(),epoch=e,history=hist)); return np.asarray(z,dtype=np.float64),e,w
    for test in tools:
        tr=np.flatnonzero(g!=test); te=np.flatnonzero(g==test); vals=[v for v in tools if v!=test]; selected=[]
        def late(j): return cuts[j]>=253 if cuts[j].max()>=253 else cuts[j]>=np.quantile(cuts[j],.8)
        def score(z,j): return float(np.abs(z-y[j]).mean())
        def emit(name,z,iz,details):
            e=z-y[te]; metrics.append(dict(model=name,test_tool=test,MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),R2=float(r2_score(y[te],z)),late_MAE=float(np.abs(e[late(te)]).mean()),late_bias=float(e[late(te)].mean()),**details))
            predictions.extend(dict(model=name,tool=test,cut=int(cuts[j]),y_true=float(y[j]),y_pred=float(v)) for j,v in zip(te,z))
            for v,(j,p) in iz.items(): inner.extend(dict(model=name,test_tool=test,val_tool=v,cut=int(cuts[k]),y_true=float(y[k]),y_pred=float(q)) for k,q in zip(j,p))
        for name,cs in grid.items():
            results={}
            def evaluate(ci,s):
                for v in vals:
                    i=np.flatnonzero((g!=test)&(g!=v)); j=np.flatnonzero(g==v); z,ep,_=cached(cs[ci],i,j,s,True,epochs); results[ci,s,v]=(z[:,0],ep,j)
                    search.append(dict(model=name,test_tool=test,candidate=ci,seed=s,val_tool=v,MAE=score(z[:,0],j),epoch=ep,config=json.dumps(cs[ci])))
                print(test,name,ci,s,flush=True)
            def get_inner(ci,ss,alpha):
                return {v:(results[ci,ss[0],v][2],smooth(np.mean([results[ci,s,v][0] for s in ss],0),alpha)) for v in vals}
            def objective(ci,ss,alpha): return float(np.mean([score(p,j) for j,p in get_inner(ci,ss,alpha).values()]))
            for ci in range(len(cs)): evaluate(ci,seeds[0])
            finalists=sorted(range(len(cs)),key=lambda ci:objective(ci,seeds[:1],1.))[:top]
            for ci in finalists:
                for s in seeds[1:]: evaluate(ci,s)
            obj,ci,alpha=min((objective(ci,seeds,al),ci,al) for ci in finalists for al in (1.,.5,.25,.1))
            zs=[]; paths=[]; eps=[]
            for s in seeds:
                ep=max(1,round(float(np.median([results[ci,s,v][1] for v in vals])))); z,_,w=cached(cs[ci],tr,te,s,False,ep); zs.append(z[:,0]); paths.append(str(w.relative_to(out))); eps.append(ep)
            raw=np.mean(zs,0); causal=smooth(raw,alpha); iz=get_inner(ci,seeds,alpha); details=dict(inner_MAE=obj,alpha=alpha,config=json.dumps(cs[ci]),weights=json.dumps(paths),epochs=json.dumps(eps))
            emit(name+' raw',raw,get_inner(ci,seeds,1.),{**details,'alpha':1.,'inner_MAE':objective(ci,seeds,1.)}); emit(name+' causal',causal,iz,details); selected.append((obj,name,raw,causal,get_inner(ci,seeds,1.),iz)); manifest.append(dict(test_tool=test,model=name,**details))
        best=sorted(selected,key=lambda z:z[0])[:min(3,len(selected))]
        for suffix,idx,ii in [('raw',2,4),('causal',3,5)]:
            iz={v:(best[0][ii][v][0],np.mean([r[ii][v][1] for r in best],0)) for v in vals}; emit('TCN Multi-Task Ensemble '+suffix,np.mean([r[idx] for r in best],0),iz,dict(inner_MAE=float(np.mean([score(p,j) for j,p in iz.values()])),config=json.dumps([r[1] for r in best]),alpha=np.nan))
        for filename,rows in [('metrics',metrics),('predictions',predictions),('inner_search',search),('inner_predictions',inner),('selected_models',manifest)]:
            path=out/(filename+'.csv'); tmp=path.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); os.replace(tmp,path)
    m=pd.DataFrame(metrics); p=pd.DataFrame(predictions); assert len(m)==(len(grid)+1)*6 and len(p)==(len(grid)+1)*2*len(y); assert not p.duplicated(['model','tool','cut']).any(); assert np.isfinite(p.y_pred).all(); return m,p
