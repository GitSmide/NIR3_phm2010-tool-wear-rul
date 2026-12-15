"""Fixed-configuration LOTO ablations of the selected wear estimator."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy.signal import detrend
from sklearn.metrics import r2_score
from src import tcn_final as tf, svr_final as sf
from src.hybrid_advanced import gate
from src.config import CHANNELS
from src.preprocessing import load_cut_signal
from src.features import extract_base_features, extract_extended_features
from src.dl_preprocessing import resample_segment
from src.dl_dataset import load_dl_data

GROUPS={'Без сил резания':CHANNELS[:3],'Без вибрации':CHANNELS[3:6],'Без акустической эмиссии':CHANNELS[6:]}
TOOLS=('c1','c4','c6')

def mask_columns(cols, channels):
    return [i for i,c in enumerate(cols) if any(c.startswith(ch+'_') for ch in channels) or (any(ch in CHANNELS[:3] for ch in channels) and c in ('Fy_Fx_ratio','Fz_Fx_ratio','F_resultant_rms'))]

def undo_ema(z,a):
    z=np.asarray(z,dtype=float); x=z.copy(); x[1:]=(z[1:]-(1-a)*z[:-1])/a; return x

def load_raw(root, data, keys, bc, ec):
    # Keep linear detrending; remove only active interval selection.
    raw_dir=root/'data/raw'; n=len(data['y']); a=np.empty((n,94),np.float32); b=np.empty((n,21),float)
    arr={k:np.empty((n,8,7,2048) if k=='local' else (n,7,int(k)),np.float32) for k in keys}
    for i,(t,c) in enumerate(zip(data['tool'],data['cut'])):
        raw = load_cut_signal(t, int(c), raw_dir).copy(); raw[:, :6] = detrend(raw[:, :6], axis=0, type='linear')
        f=extract_extended_features(raw); base=extract_base_features(raw)
        a[i]=[f[k] for k in ec]; b[i]=[base[k] for k in bc]
        for k in keys: arr[k][i]=tf.windows(raw) if k=='local' else resample_segment(raw,int(k))
        if (i+1)%50==0: print('Full-pass preparation',i+1,'/',n,flush=True)
    assert all(np.isfinite(v).all() for v in (a,b,*arr.values()))
    return a,b,arr

def run(root, device=None, batch=16):
    root=Path(root); out=root/'results/ablation_study'; out.mkdir(parents=True,exist_ok=True)
    device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prior=root/'results/hybrid_optimization'; adv=root/'results/hybrid_advanced_optimization'
    manifest=json.loads((prior/'manifest.json').read_text()); rules=json.loads((adv/'manifest.json').read_text())['rules']
    original=pd.read_csv(prior/'predictions.csv'); winner=pd.read_csv(adv/'predictions.csv'); data=load_dl_data(8192,root/'data/processed')
    f=pd.read_parquet(root/'data/processed/features_base.parquet').sort_values(['tool','cut']); e=pd.read_parquet(root/'data/processed/features_extended.parquet').sort_values(['tool','cut'])
    bc=[c for c in f if c not in ('tool','cut','VB_max')]; ec=[c for c in e if c not in ('tool','cut','VB_max')]
    g=data['tool']; cuts=data['cut']; y=f.VB_max.to_numpy(float); base=f[bc].to_numpy(float); ext=data['features']; yf=data['y']
    assert list(zip(g,cuts))==list(zip(f.tool,f.cut))==list(zip(e.tool,e.cut)); assert np.allclose(y,yf,atol=1e-4,rtol=0)
    keys={manifest[t]['tcn']['config']['key'] for t in TOOLS}; arr={'8192':data['X']}
    if '16384' in keys: arr['16384']=load_dl_data(16384,root/'data/processed')['X']
    if 'local' in keys: arr['local']=tf.prepare_local(data,root/'data/processed',root/'data/raw')
    rows=[]; metrics=[]
    def emit(name,t,z):
        idx=g==t; z=np.asarray(z); yy=y[idx]; c=cuts[idx]; er=z-yy; late=c>=253
        assert z.shape==yy.shape and np.isfinite(z).all()
        rows.extend(dict(model=name,tool=t,cut=int(k),y_true=float(a),y_pred=float(b)) for k,a,b in zip(c,yy,z))
        metrics.append(dict(model=name,tool=t,MAE=np.abs(er).mean(),RMSE=np.sqrt(np.mean(er**2)),R2=r2_score(yy,z),Late_MAE=np.abs(er[late]).mean(),Late_Bias=er[late].mean()))
    def saved(df,name,t):
        q=df[(df.model==name)&(df.tool==t)].sort_values('cut'); assert np.array_equal(q.cut,cuts[g==t]) and np.allclose(q.y_true,y[g==t],atol=1e-4,rtol=0); return q.y_pred.to_numpy()
    for t in TOOLS:
        m=manifest[t]; r=rules[t]['Hybrid Hysteresis']['rule']; c=cuts[g==t]; s=saved(original,'SVR Final refit',t); z=saved(original,'TCN Fusion refit',t); h=gate(z,s,c,r)[0]
        assert np.allclose(h,saved(winner,'Hybrid Hysteresis',t),atol=1e-8,rtol=0)
        emit('Контроль (сохранённый)',t,h); emit('Только SVR',t,s); emit('Только TCN',t,z)
        emit('Без сглаживания оценок',t,gate(undo_ema(z,m['tcn']['alpha']),undo_ema(s,m['svr']['alpha']),c,r)[0])
        emit('Без гистерезиса',t,gate(z,s,c,('hysteresis',r[1],0.,r[3]))[0]); emit('Равные веса',t,(s+z)/2)
        emit('Без сглаживания веса',t,gate(z,s,c,(*r[:3],1.))[0])
    def save():
        p=pd.DataFrame(rows); m=pd.DataFrame(metrics); p.to_csv(out/'predictions.csv',index=False); m.to_csv(out/'metrics.csv',index=False)
        return m,p
    save()
    # Refit with frozen fold-specific configurations, not a new hyperparameter search.
    def refit(name,a,b,arrays,channels=(),base_only=False):
        ai=mask_columns(ec,channels); bi=mask_columns(bc,channels); ci=[CHANNELS.index(ch) for ch in channels]
        if base_only: ai=[i for i,k in enumerate(ec) if k not in bc]
        aa=a.copy(); bb=b.copy(); aa[:,ai]=0; bb[:,bi]=0
        for t in TOOLS:
            m=manifest[t]; tm=m['tcn']; sm=m['svr']; cfg=tm['config']; tr=np.flatnonzero(g!=t); te=np.flatnonzero(g==t); x=arrays[cfg['key']]
            if ci:
                x=np.array(x,copy=True); x[...,ci,:]=0
            s=sf.smooth(sf.make_model(sm['params']).fit(bb[tr],y[tr]).predict(bb[te]),sm['alpha']); zs=[]
            assert len(tm['epochs'])==len(tf.SEEDS)
            for seed,ep in zip(tf.SEEDS,tm['epochs']):
                z,_,_,_=tf.fit(x,aa,yf,tr,te,cfg,seed,device,int(ep),validation=False,batch=batch); zs.append(z)
            z=tf.smooth(np.mean(zs,axis=0),tm['alpha']); r=rules[t]['Hybrid Hysteresis']['rule']; emit(name,t,gate(z,s,cuts[te],r)[0]); save(); print(name,t,'done',flush=True)
    refit('Контроль (повторное обучение)',ext,base,arr)
    for name,ch in GROUPS.items(): refit(name,ext,base,arr,ch)
    refit('Без расширенных признаков',ext,base,arr,base_only=True)
    a,b,raw=load_raw(root,data,keys,bc,ec); refit('Без сегментации',a,b,raw)
    m,p=save(); assert len(m)==39 and len(p)==13*945 and not p.duplicated(['model','tool','cut']).any()
    summary=m.groupby('model').agg(MAE=('MAE','mean'),RMSE=('RMSE','mean'),R2=('R2','mean'),Late_MAE=('Late_MAE','mean'),Worst_MAE=('MAE','max')).sort_values('MAE')
    summary['Delta_MAE']=summary.MAE-summary.loc['Контроль (сохранённый)','MAE']; summary.to_csv(out/'summary.csv')
    return m,p,summary
