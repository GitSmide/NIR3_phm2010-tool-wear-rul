"""Final TCN experiments: fixed-rate windows, multiscale stems, nested LOTO."""
from pathlib import Path
import hashlib, json, os, time, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import resample_poly
from sklearn.metrics import r2_score
from src.config import FS, TOOLS, N_CUTS, DATA_RAW_DIR, DATA_PROCESSED_DIR
from src.preprocessing import load_cut_signal, segment_steady_cutting
from src.dl_dataset import load_dl_data
from src.dl_tcn import Block, Gate, TCNRegressor

SEEDS=(1703, 1704, 1705)
VERSION='1.0.0'

def windows(seg, count=8, length=2048):
    # Fixed physical sampling rate: 10 kHz, anti-alias filtering before sampling.
    a=resample_poly(np.asarray(seg,dtype=np.float32),1,5,axis=0)
    if len(a)<length: raise ValueError('Segment shorter than window')
    starts=np.rint(np.linspace(0,len(a)-length,count)).astype(int)
    return np.stack([a[s:s+length].T for s in starts]).astype(np.float32)

def prepare_local(data, directory=DATA_PROCESSED_DIR, raw_dir=DATA_RAW_DIR):
    directory=Path(directory); path=directory/'dl_tcn_local_10khz.npy'; meta=path.with_suffix('.json')
    # Per-pass cache allows interrupted preprocessing to resume. Fingerprint raw file stats
    # and segmentation implementation; do not read unlabeled tools.
    raw_dir=Path(raw_dir); files=[]
    for t,c in zip(data['tool'],data['cut']):
        name=f'c_{t[1]}_{int(c):03d}.csv'
        p=next((p for p in (raw_dir/t/t/name,raw_dir/t/name) if p.exists()),None)
        if p is None: raise FileNotFoundError(name)
        st=p.stat(); files.append((str(t),int(c),st.st_size,st.st_mtime_ns))
    h=hashlib.sha256(json.dumps(files).encode()); h.update(Path(__file__).read_bytes()); h.update(Path(__file__).with_name('preprocessing.py').read_bytes()); sig=h.hexdigest()
    shape=(len(files),8,7,2048)
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get('signature')==sig:
        x=np.load(path,mmap_mode='r'); assert x.shape==shape and x.dtype==np.float32 and np.isfinite(x).all(); return x
    tmp=directory/'dl_tcn_local_10khz.partial.npy'; state=tmp.with_suffix('.json')
    start=0
    if tmp.exists() and state.exists():
        s=json.loads(state.read_text()); start=s['done'] if s['signature']==sig else 0
    x=np.lib.format.open_memmap(tmp,mode='r+' if start else 'w+',dtype=np.float32,shape=shape)
    for i in range(start,len(files)):
        t,c,*_=files[i]; raw=load_cut_signal(t,c,raw_dir); seg,_=segment_steady_cutting(raw)
        if not np.isfinite(seg).all(): raise ValueError(f'Invalid segment {t}/{c}')
        x[i]=windows(seg)
        if (i+1)%15==0 or i+1==len(files):
            x.flush(); atomic_json(state,dict(signature=sig,done=i+1)); print('Local windows',i+1,'/',len(files),flush=True)
    del x; os.replace(tmp,path); atomic_json(meta,dict(signature=sig,shape=shape,fs=10000)); state.unlink(missing_ok=True)
    return np.load(path,mmap_mode='r')

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,allow_nan=False),encoding='utf-8'); os.replace(tmp,path)

class MultiTCN(nn.Module):
    def __init__(self,width=32,depth=4,dropout=.15,attention=False,hybrid=False,local=False):
        super().__init__(); self.local=local; self.hybrid=hybrid
        self.gate=Gate(7) if attention else nn.Identity()
        self.stems=nn.ModuleList([nn.Sequential(nn.Conv1d(7,width//2,k,stride=4,padding=k//2),nn.GELU(),nn.AvgPool1d(4)) for k in (7,31)])
        self.blocks=nn.Sequential(*(Block(width,3,2**i,dropout) for i in range(depth)))
        self.tab=nn.Sequential(nn.Linear(94,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(dropout)) if hybrid else None
        self.head=nn.Sequential(nn.Linear((4 if local else 2)*width+(32 if hybrid else 0),64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,1))
    def forward(self,x,a):
        b=x.shape[0]
        if self.local: x=x.flatten(0,1)
        x=self.gate(x); h=self.blocks(torch.cat([s(x) for s in self.stems],dim=1))
        z=torch.cat([h.mean(-1),h.amax(-1)],dim=1)
        if self.local:
            z=z.reshape(b,-1,z.shape[-1]); z=torch.cat([z.mean(1),z.amax(1)],dim=1)
        if self.hybrid: z=torch.cat([z,self.tab(a)],dim=1)
        return self.head(z).squeeze(-1)

def config(key,width=32,depth=4,dropout=.15,attention=False,hybrid=False,lr=.001,wd=.0001,legacy=False):
    return dict(key=key,width=width,depth=depth,dropout=dropout,attention=attention,hybrid=hybrid,lr=lr,wd=wd,legacy=legacy)

def candidates():
    return {'TCN Control':[config('8192',legacy=True)],
            'TCN Multiscale':[config(k,w,d,p,a,lr=lr,wd=wd) for k,w,d,p,a,lr,wd in [('8192',32,4,.15,False,.001,.0001),('16384',32,4,.15,False,.001,.0001),('8192',48,5,.25,False,.0005,.001),('16384',48,5,.25,True,.0005,.001)]],
            'TCN Local':[config('local',w,d,p,a,lr=lr,wd=wd) for w,d,p,a,lr,wd in [(32,4,.15,False,.001,.0001),(48,4,.25,False,.0005,.001),(32,5,.15,True,.001,.0001),(48,5,.25,True,.0005,.001)]],
            'TCN Fusion':[config(k,w,d,p,a,True,lr,wd) for k,w,d,p,a,lr,wd in [('8192',32,4,.15,False,.001,.0001),('16384',48,5,.25,False,.0005,.001),('local',32,4,.15,False,.001,.0001),('local',48,5,.25,True,.0005,.001)]]}

def preprocess(x,a,y,tr):
    # Chunked statistics to bound RAM consumption. Channels are penultimate axis.
    sums=np.zeros(7); sq=np.zeros(7); n=0
    for ids in np.array_split(tr,max(1,(len(tr)+15)//16)):
        z=np.asarray(x[ids],dtype=np.float64); z=np.moveaxis(z,-2,0).reshape(7,-1)
        sums+=z.sum(1); sq+=(z*z).sum(1); n+=z.shape[1]
    mean=sums/n; sd=np.sqrt(np.maximum(sq/n-mean**2,1e-16)); f=a[tr].astype(np.float64); fs=f.std(0)
    return dict(mean=mean.astype(np.float32),sd=sd.astype(np.float32),fm=f.mean(0).astype(np.float32),fs=np.maximum(fs,1e-10).astype(np.float32),keep=fs>1e-10,ym=float(y[tr].mean()),ys=max(float(y[tr].std()),1e-6))

def model_for(c):
    if c['legacy']: return TCNRegressor(width=c['width'],depth=c['depth'],dropout=c['dropout'],attention=c['attention'],hybrid=c['hybrid'])
    return MultiTCN(c['width'],c['depth'],c['dropout'],c['attention'],c['hybrid'],c['key']=='local')

def fit(x,a,y,tr,te,c,seed,device,epochs=80,patience=12,validation=True,batch=16):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    p=preprocess(x,a,y,tr); model=model_for(c).to(device); opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['wd']); rng=np.random.default_rng(seed)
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
            opt.zero_grad(set_to_none=True); loss=F.smooth_l1_loss(model(*inputs(j)),target)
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

def smooth(z,alpha):
    z=np.asarray(z,dtype=float).copy()
    for i in range(1,len(z)): z[i]=alpha*z[i]+(1-alpha)*z[i-1]
    return z

def run(data, arrays, out, device, seeds=SEEDS, epochs=80, patience=12, batch=16, top=2, configs=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); cache=out/'cache'; cache.mkdir(exist_ok=True)
    a=data['features']; y=data['y']; g=data['tool']; cuts=data['cut']; tools=sorted(set(g)); configs=configs or candidates()
    assert len(tools)==3 and len(seeds)>=1
    h=hashlib.sha256(); h.update(Path(__file__).read_bytes()); h.update(Path(__file__).with_name('dl_tcn.py').read_bytes())
    for k,v in sorted(arrays.items()): h.update(k.encode()); h.update(memoryview(np.ascontiguousarray(v)).cast('B'))
    for v in (a,y,g,cuts): h.update(np.ascontiguousarray(v).tobytes())
    h.update(str((torch.__version__,np.__version__,str(device),torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',epochs,patience,batch)).encode()); sig=h.hexdigest()
    metrics=[]; predictions=[]; search=[]; histories=[]
    def cached(c,tr,te,seed,val,ep):
        key=hashlib.sha256(json.dumps([sig,c,tr.tolist(),te.tolist(),seed,val,ep],sort_keys=True).encode()).hexdigest(); p=cache/(key+'.json'); w=cache/(key+'.pt')
        if p.exists() and (val or w.exists()):
            r=json.loads(p.read_text()); return np.asarray(r['pred']),r['epoch'],r['history'],w
        z,e,hist,state=fit(arrays[c['key']],a,y,tr,te,c,seed,device,ep,patience,val,batch)
        if not val:
            tmp=w.with_suffix('.tmp'); torch.save(state,tmp); os.replace(tmp,w)
        atomic_json(p,dict(pred=z.tolist(),epoch=e,history=hist)); return z,e,hist,w
    for test in tools:
        tr=np.flatnonzero(g!=test); te=np.flatnonzero(g==test)
        for name,cs in configs.items():
            results={}
            def evaluate(ci,seed):
                c=cs[ci]
                for val in tools:
                    if val==test: continue
                    i=np.flatnonzero((g!=test)&(g!=val)); j=np.flatnonzero(g==val)
                    z,ep,hist,_=cached(c,i,j,seed,True,epochs); results[ci,seed,val]=(z,ep,j)
                    search.append(dict(model=name,test_tool=test,candidate=ci,seed=seed,val_tool=val,MAE=float(np.abs(z-y[j]).mean()),epoch=ep,config=json.dumps(c)))
                    histories.extend(dict(model=name,test_tool=test,candidate=ci,seed=seed,val_tool=val,**r) for r in hist)
                print(test,name,'candidate',ci,'seed',seed,flush=True)
            def score(ci,ss,alpha):
                errors=[]
                for val in tools:
                    if val==test: continue
                    zs=[results[ci,s,val][0] for s in ss]; j=results[ci,ss[0],val][2]; errors.append(float(np.abs(smooth(np.mean(zs,axis=0),alpha)-y[j]).mean()))
                return float(np.mean(errors))
            for ci in range(len(cs)): evaluate(ci,seeds[0])
            finalists=sorted(range(len(cs)),key=lambda ci:score(ci,seeds[:1],1.))[:top]
            for ci in finalists:
                for s in seeds[1:]: evaluate(ci,s)
            # Select preprocessing/postprocessing only with inner predictions.
            inner,ci,alpha=min((score(ci,seeds,alpha),ci,alpha) for ci in finalists for alpha in (1.,.5,.25,.1))
            zlist=[]; paths=[]; eps=[]
            for s in seeds:
                ep=max(1,round(float(np.median([results[ci,s,v][1] for v in tools if v!=test])))); z,_,hist,w=cached(cs[ci],tr,te,s,False,ep); zlist.append(z); paths.append(str(w.relative_to(out))); eps.append(ep)
                histories.extend(dict(model=name,test_tool=test,candidate=ci,seed=s,val_tool='refit',**r) for r in hist)
            raw=np.mean(zlist,axis=0); late=cuts[te]>=253 if cuts.max()>=253 else cuts[te]>=np.quantile(cuts[te],.8)
            for suffix,z in [(' raw',raw),(' causal',smooth(raw,alpha))]:
                e=z-y[te]; metrics.append(dict(model=name+suffix,test_tool=test,MAE=float(np.abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),R2=float(r2_score(y[te],z)),late_MAE=float(np.abs(e[late]).mean()),late_bias=float(e[late].mean()),inner_MAE=inner,alpha=1. if suffix==' raw' else alpha,config=json.dumps(cs[ci]),epochs=json.dumps(eps),weights=json.dumps(paths)))
                predictions.extend(dict(model=name+suffix,tool=test,cut=int(k),y_true=float(yt),y_pred=float(yp)) for k,yt,yp in zip(cuts[te],y[te],z))
            for filename,rows in [('metrics',metrics),('predictions',predictions),('inner_search',search),('learning_curves',histories)]:
                path=out/f'tcn_final_{filename}.csv'; tmp=path.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); os.replace(tmp,path)
    m=pd.DataFrame(metrics); p=pd.DataFrame(predictions); assert len(m)==len(configs)*6 and len(p)==len(configs)*2*len(y); assert not p.duplicated(['model','tool','cut']).any(); assert np.isfinite(p[['y_true','y_pred']]).all().all()
    return m,p
