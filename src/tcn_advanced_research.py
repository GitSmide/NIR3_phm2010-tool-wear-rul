"""TCN-only advanced research. All selection is inner LOTO."""
from pathlib import Path
import hashlib,json,os,random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import r2_score
import sklearn, scipy
from src.tcn_final import preprocess, atomic_json
from src.dl_tcn import Block,Gate
VERSION='2.0.0-tcn-only'
SEEDS=(1703,1704,1705)

class AdvancedTCN(nn.Module):
    def __init__(self,c,n_features):
        super().__init__(); self.local=c['key']=='local'; self.hybrid=c['features']>0
        w=c['width']; d=c['dropout']; self.gate=Gate(7) if c['attention'] else nn.Identity()
        self.stems=nn.ModuleList([nn.Sequential(nn.Conv1d(7,w//2,k,stride=4,padding=k//2),nn.GELU(),nn.AvgPool1d(4)) for k in (7,31)])
        layers=[]
        for i in range(c['depth']):
            layers.append(Block(w,3,2**i,d))
            if c['norm']: layers.append(nn.GroupNorm(8,w))
        self.blocks=nn.Sequential(*layers)
        self.tab=nn.Sequential(nn.Linear(n_features,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(d)) if self.hybrid else None
        self.head=nn.Sequential(nn.Linear((4 if self.local else 2)*w+(32 if self.hybrid else 0),64),nn.GELU(),nn.Dropout(d),nn.Linear(64,1))
    def forward(self,x,a):
        b=x.shape[0]
        if self.local: x=x.flatten(0,1)
        x=self.gate(x)
        h=self.blocks(torch.cat([s(x) for s in self.stems],dim=1))
        z=torch.cat([h.mean(-1),h.amax(-1)],dim=1)
        if self.local:
            z=z.reshape(b,-1,z.shape[-1]); z=torch.cat([z.mean(1),z.amax(1)],dim=1)
        if self.hybrid: z=torch.cat([z,self.tab(a)],dim=1)
        return self.head(z).squeeze(-1)

def configs():
    def c(key='8192',features=21,width=32,depth=4,dropout=.15,weight=0.,norm=False,aug=False,attention=False,lr=.001,wd=.0001): return locals()
    controls=[c('8192',94),c('16384',94,48,5,.25,lr=.0005,wd=.001),c('local',94)]
    return {
        'TCN Advanced Control':controls,
        'TCN Weighted':[{**v,'weight':w} for v in controls for w in (1.,3.)],
        'TCN Fusion 21':[{**v,'features':21} for v in controls],
        'TCN GroupNorm':[{**v,'norm':True} for v in controls],
        'TCN Augmented':[{**v,'aug':True} for v in controls],
        'TCN Advanced':[c(k,21,w,5,.2,weight=wt,norm=norm,aug=aug,lr=.0005,wd=.001) for k,w,wt,norm,aug in [('8192',48,1.,True,True),('16384',48,3.,True,False),('local',32,1.,False,True),('8192',32,3.,False,True)]]}

def fit_advanced(x,a,y,tr,te,c,seed,device,epochs=80,patience=12,validation=True,batch=16):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    p=preprocess(x,a,y,tr); model=AdvancedTCN(c,a.shape[1]).to(device); opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['wd']); rng=np.random.default_rng(seed)
    def inputs(ids):
        z=(x[ids]-p['mean'][:,None])/p['sd'][:,None]; f=(a[ids]-p['fm'])/p['fs']; f[:,~p['keep']]=0
        return torch.as_tensor(np.ascontiguousarray(z),device=device),torch.as_tensor(np.clip(f,-5,5),device=device)
    def infer():
        model.eval(); pred=[]
        with torch.inference_mode():
            for i in range(0,len(te),batch): pred.append(model(*inputs(te[i:i+batch])).cpu().numpy())
        return np.concatenate(pred)*p['ys']+p['ym']
    best=float('inf'); ep=0; state=None; hist=[]
    for e in range(1,epochs+1):
        model.train(); ids=rng.permutation(tr); total=0
        for i in range(0,len(ids),batch):
            j=ids[i:i+batch]; target=torch.as_tensor((y[j]-p['ym'])/p['ys'],device=device)
            opt.zero_grad(set_to_none=True); z,f=inputs(j)
            if c['aug']:
                z=z*(1+0.03*torch.randn((len(j),)+ (1,)*(z.ndim-3)+(7,1),device=device))+0.015*torch.randn_like(z)
            weight=1+c['weight']*torch.sigmoid((target-.5)*2)
            loss=(F.smooth_l1_loss(model(z,f),target,reduction='none')*weight).mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); total+=float(loss.detach())*len(j)
        row={'epoch':e,'train_loss':total/len(tr)}
        if validation:
            err=float(np.abs(infer()-y[te]).mean()); row['val_MAE']=err
            if err<best-1e-6: best=err; ep=e; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        hist.append(row)
        if validation and e-ep>=patience: break
    if validation:
        if state is None: raise FloatingPointError('No valid epoch')
        model.load_state_dict(state)
    else: ep=e
    pred=infer(); assert np.isfinite(pred).all()
    return pred,ep,hist,{'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'preprocessor':p,'config':c,'seed':seed,'epochs':ep}

def smooth_policy(z, policy):
    """Asymmetric causal EMA: faster rise, slower decline if selected."""
    up,down=policy
    z=np.asarray(z,dtype=float).copy()
    for i in range(1,len(z)):
        alpha=up if z[i]>=z[i-1] else down
        z[i]=alpha*z[i]+(1-alpha)*z[i-1]
    return z

POLICIES=((1.,1.),(.7,.7),(.4,.4),(.2,.2),(.1,.1),(1.,.4),(.7,.2),(1.,.1))

def run(data, arrays, base, out, device, seeds=SEEDS, epochs=100, patience=15, batch=16, top=2, families=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); cache=out/'cache'; cache.mkdir(exist_ok=True)
    y=np.asarray(data['y'],dtype=np.float32); g=np.asarray(data['tool']).astype(str); cuts=np.asarray(data['cut']); a=np.asarray(data['features'],dtype=np.float32); base=np.asarray(base,dtype=np.float64)
    assert base.shape==(len(y),21) and a.shape==(len(y),94)
    assert np.isfinite(base).all() and np.isfinite(a).all() and np.isfinite(y).all()
    assert np.array_equal(np.lexsort((cuts,g)),np.arange(len(y)))
    tools=sorted(set(g)); assert tools==['c1','c4','c6']
    for t in tools: assert np.array_equal(cuts[g==t],np.arange(1,1+sum(g==t)))
    families=families or configs(); seeds=tuple(seeds); assert seeds and top>=1 and epochs>=1 and batch>=1
    assert len(set(seeds))==len(seeds)
    for k,x in arrays.items():
        assert len(x)==len(y) and x.dtype==np.float32 and x.shape[-2]==7
        assert np.isfinite(x).all()
    atomic_json(out/'environment.json',dict(torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,device=str(device),seeds=list(seeds),epochs=epochs,patience=patience,batch=batch,top=top))
    h=hashlib.sha256()
    for name in (Path(__file__).name,'tcn_final.py','dl_tcn.py'): h.update(Path(__file__).with_name(name).read_bytes())
    for v in (y,g,cuts,a,base,*[arrays[k] for k in sorted(arrays)]): h.update(memoryview(np.ascontiguousarray(v)).cast('B'))
    h.update(str((torch.__version__,np.__version__,pd.__version__,sklearn.__version__,scipy.__version__,str(device),torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',epochs,patience,batch)).encode()); sig=h.hexdigest()
    metrics=[]; predictions=[]; search=[]; ensemble_search=[]
    def cached(c,tr,te,seed,val,ep):
        key=hashlib.sha256(json.dumps([sig,c,tr.tolist(),te.tolist(),seed,val,ep],sort_keys=True).encode()).hexdigest(); p=cache/(key+'.json'); w=cache/(key+'.pt')
        if p.exists() and (val or w.exists()):
            r=json.loads(p.read_text()); return np.asarray(r['pred']),r['epoch'],w
        f=base.astype(np.float32) if c['features']==21 else a
        z,e,hist,state=fit_advanced(arrays[c['key']],f,y,tr,te,c,seed,device,ep,patience,val,batch)
        if not val:
            tmp=w.with_suffix('.tmp'); torch.save(state,tmp); os.replace(tmp,w)
        atomic_json(p,dict(pred=z.tolist(),epoch=e,history=hist)); return z,e,w
    def emit(name,test,te,z,params):
        assert np.isfinite(z).all(); e=z-y[te]; late=cuts[te]>=253 if cuts[te].max()>=253 else cuts[te]>=np.quantile(cuts[te],.8)
        metrics.append(dict(model=name,test_tool=test,MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),R2=float(r2_score(y[te],z)),late_MAE=float(np.abs(e[late]).mean()),late_bias=float(e[late].mean()),params=json.dumps(params)))
        predictions.extend(dict(model=name,tool=test,cut=int(k),y_true=float(yt),y_pred=float(yp)) for k,yt,yp in zip(cuts[te],y[te],z))
    def save():
        for name,rows in [('metrics',metrics),('predictions',predictions),('inner_search',search),('ensemble_search',ensemble_search)]:
            p=out/f'tcn_advanced_{name}.csv'; tmp=p.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); os.replace(tmp,p)
    def objective(preds,ids,late_weight=0.,target=None):
        target=y if target is None else target
        errs=[]
        for z,j in zip(preds,ids):
            e=np.abs(z-target[j]); late=cuts[j]>=253 if cuts[j].max()>=253 else cuts[j]>=np.quantile(cuts[j],.8)
            errs.append(float(e.mean()+late_weight*e[late].mean()))
        return float(np.mean(errs))
    for test in tools:
        tr=np.flatnonzero(g!=test); te=np.flatnonzero(g==test); vals=[v for v in tools if v!=test]; ids=[np.flatnonzero(g==v) for v in vals]; trains=[np.flatnonzero((g!=test)&(g!=v)) for v in vals]
        bests=[]
        for name,cs in families.items():
            results={}
            def evaluate(ci,s):
                results[ci,s]=[cached(cs[ci],t,j,s,True,epochs)[:2] for t,j in zip(trains,ids)]
                print(test,name,ci,s,flush=True)
            def inner(ci,ss,policy): return [smooth_policy(np.mean([results[ci,s][v][0] for s in ss],axis=0),policy) for v in range(2)]
            for ci in range(len(cs)):
                evaluate(ci,seeds[0])
                search.append(dict(model=name,test_tool=test,candidate=ci,phase='screen',alpha_up=1.,alpha_down=1.,score=objective(inner(ci,seeds[:1],(1.,1.)),ids,.25),config=json.dumps(cs[ci])))
            finalists=sorted(range(len(cs)),key=lambda ci:objective(inner(ci,seeds[:1],(1.,1.)),ids,.25))[:top]
            for ci in finalists:
                for s in seeds[1:]: evaluate(ci,s)
            choices=[]
            for ci in finalists:
                for policy in POLICIES:
                    z=inner(ci,seeds,policy); score=objective(z,ids,.25); choices.append((score,ci,policy)); search.append(dict(model=name,test_tool=test,candidate=ci,phase="finalist",alpha_up=policy[0],alpha_down=policy[1],score=score,config=json.dumps(cs[ci])))
            score,ci,policy=min(choices); c=cs[ci]; inn=inner(ci,seeds,policy); zs=[]; paths=[]; eps=[]
            for s in seeds:
                ep=max(1,round(float(np.median([r[1] for r in results[ci,s]])))); z,_,w=cached(c,tr,te,s,False,ep); zs.append(z); paths.append(str(w.relative_to(out))); eps.append(ep)
            raw=np.mean(zs,axis=0); outer=smooth_policy(raw,policy); meta=dict(config=c,smoothing=policy,epochs=eps,weights=paths,inner_score=score)
            emit(name+' raw',test,te,raw,{**meta,'smoothing':(1.,1.)}); emit(name+' causal',test,te,outer,meta); bests.append((score,name,inn,outer,meta)); save()
        # Select a family and a distinct-family ensemble using inner predictions only.
        ranked=sorted(bests,key=lambda x:(x[0],x[1]))
        score,name,inn,outer,meta=ranked[0]
        emit('TCN Nested Selected',test,te,outer,{**meta,'family':name})
        # Equal weights; choose ensemble size on inner folds. Keep at least two members.
        choices=[]
        for k in range(2,len(ranked)+1):
            members=ranked[:k]
            z=[np.mean([v[2][i] for v in members],axis=0) for i in range(2)]
            score=objective(z,ids,.25)
            choices.append((score,k))
            ensemble_search.append(dict(test_tool=test,k=k,score=score,members=json.dumps([v[1] for v in members])))
        if choices:
            score,k=min(choices); members=ranked[:k]
            z=np.mean([v[3] for v in members],axis=0)
            emit('TCN Ensemble',test,te,z,dict(inner_score=score,k=k,members=[dict(family=v[1],**v[4]) for v in members]))
        save()
    m=pd.DataFrame(metrics); p=pd.DataFrame(predictions)
    count=2*len(families)+1+int(len(families)>1)
    assert len(m)==3*count and len(p)==len(y)*count
    assert not p.duplicated(['model','tool','cut']).any()
    return m,p
