"""Fit the deployment estimator and export six PHM examples. No new architecture search."""
from pathlib import Path
from collections import Counter
import json, shutil
import numpy as np
import pandas as pd
import torch
import joblib
from src import tcn_final as tf, svr_final as sf
from src.dl_dataset import load_dl_data
from src.dl_preprocessing import resample_segment
from src.preprocessing import load_cut_signal, segment_steady_cutting
from src.features import extract_base_features, extract_extended_features
from src.hybrid_advanced import gate, rules
from src.rul_optimization import bank, objective
from src.rul_prediction import load as load_rul, metrics, crossing_time

TOOLS=('c1','c4','c6')
ALL_TOOLS=tuple(f'c{i}' for i in range(1,7))

def check(ok,msg):
    if not ok: raise ValueError(msg)

def dump(path,obj):
    tf.atomic_json(path,obj)

def choose_tcn(manifest):
    # Most frequent outer-selected architecture, tie resolved by canonical JSON.
    configs=[json.dumps(manifest[t]['tcn']['config'],sort_keys=True) for t in TOOLS]
    counts=Counter(configs); selected=min(counts,key=lambda k:(-counts[k],k))
    matches=[manifest[t]['tcn'] for t,k in zip(TOOLS,configs) if k==selected]
    ep=np.asarray([m['epochs'] for m in matches],int)
    check(ep.shape[1]==len(tf.SEEDS),'Unexpected seed count')
    return json.loads(selected),[max(1,int(round(x))) for x in np.median(ep,axis=0)],float(np.median([m['alpha'] for m in matches]))

def predict_tcn(x,a,states,device,batch=16):
    results=[]
    for state in states:
        p=state['preprocessor']; model=tf.model_for(state['config']).to(device)
        model.load_state_dict(state['state_dict']); model.eval(); pred=[]
        with torch.inference_mode():
            for i in range(0,len(a),batch):
                z=(x[i:i+batch]-p['mean'][:,None])/p['sd'][:,None]
                f=(a[i:i+batch]-p['fm'])/p['fs']; f[:,~p['keep']]=0
                pred.append(model(torch.as_tensor(np.ascontiguousarray(z,dtype=np.float32),device=device),torch.as_tensor(np.clip(f,-5,5).astype(np.float32),device=device)).cpu().numpy())
        results.append(np.concatenate(pred)*p['ys']+p['ym']); del model
    return np.mean(results,axis=0)

def train(root,device=None,batch=16):
    root=Path(root); device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out=root/'results/final_training'; models=out/'models'; models.mkdir(parents=True,exist_ok=True)
    (out/'TRAINING_OK').unlink(missing_ok=True)
    old=root/'results/hybrid_optimization'; manifest=json.loads((old/'manifest.json').read_text(encoding='utf-8'))
    # Validate original nested wear forecasts and matching labels before export.
    _,truth,hashes=load_rul(root)
    cfg,epochs,ta=choose_tcn(manifest); print('TCN:',cfg,'epochs:',epochs,'EMA:',ta,flush=True)
    proc=root/'data/processed'; d=load_dl_data(8192 if cfg['key']=='local' else int(cfg['key']),proc)
    x=tf.prepare_local(d,proc,root/'data/raw') if cfg['key']=='local' else d['X']
    f=pd.read_parquet(proc/'features_base.parquet').sort_values(['tool','cut']); e=pd.read_parquet(proc/'features_extended.parquet').sort_values(['tool','cut'])
    bc=[c for c in f if c not in ('tool','cut','VB_max')]; ec=[c for c in e if c not in ('tool','cut','VB_max')]
    b=f[bc].to_numpy(float); a=d['features']; y=f.VB_max.to_numpy(float); yf=d['y']; g=d['tool']; c=d['cut']; ids=np.arange(len(y))
    check(b.shape==(945,21) and a.shape==(945,94),'Unexpected features'); check(list(zip(g,c))==list(zip(f.tool,f.cut))==list(zip(e.tool,e.cut)),'Key mismatch')
    check(np.allclose(y,yf,atol=1e-4,rtol=0) and all(np.allclose(y[g==t],truth[t],atol=1e-4,rtol=0) for t in TOOLS),'Label mismatch')
    split=[(ids[g!=t],ids[g==t]) for t in TOOLS]
    # SVR: compare only parameters previously selected in outer folds, no new search.
    params={json.dumps(manifest[t]['svr']['params'],sort_keys=True) for t in TOOLS}
    candidates=[]
    for pkey in sorted(params):
        p=json.loads(pkey); check(p['window']==1,'Expected current-pass SVR')
        raw=[sf.make_model(p).fit(b[tr],y[tr]).predict(b[te]) for tr,te in split]
        for sa in (0.1,0.25,0.5,1.0):
            z=[sf.smooth(v,sa) for v in raw]; score=float(np.mean([np.abs(v-y[te]).mean() for v,(_,te) in zip(z,split)]))
            candidates.append((score,pkey,sa,z))
    _,pk,sa,s_oof=min(candidates,key=lambda v:v[:3]); sp=json.loads(pk)
    t_oof=[]
    for t,(tr,te) in zip(TOOLS,split):
        zz=[]
        for seed,ep in zip(tf.SEEDS,epochs):
            z,_,_,_=tf.fit(x,a,yf,tr,te,cfg,seed,device,ep,validation=False,batch=batch); zz.append(z)
        t_oof.append(tf.smooth(np.mean(zz,axis=0),ta)); print('Calibration OOF',t,flush=True)
    def gate_score(r):
        errs=[np.abs(gate(t,s,c[te],r)[0]-y[te]) for t,s,(_,te) in zip(t_oof,s_oof,split)]
        return float(np.mean([er.mean()+.5*er[-63:].mean() for er in errs]))
    gr=min(rules()['Hybrid Hysteresis'],key=lambda r:(gate_score(r),r))
    wear={t:gate(z,s,c[te],gr)[0] for t,z,s,(_,te) in zip(TOOLS,t_oof,s_oof,split)}
    # Calibration only: same three labeled tools; reference curves exclude the query tool.
    banks={t:bank(wear[t],[truth[v] for v in TOOLS if v!=t]) for t in TOOLS}
    rr=[r for r in banks[TOOLS[0]] if r[0]=='Conservative']
    rscore=lambda r:float(np.mean([objective(banks[t][r],truth[t]) for t in TOOLS]))
    rule=min(rr,key=lambda r:(rscore(r),r)); print('Selected gate:',gr,'RUL:',rule,flush=True)
    rows=[]
    for t,z,s,(_,te) in zip(TOOLS,t_oof,s_oof,split):
        for i,k in enumerate(c[te]): rows.append(dict(tool=t,cut=int(k),y_true=float(y[te][i]),svr=float(s[i]),tcn=float(z[i]),hybrid=float(wear[t][i]),rul=float(banks[t][rule][i])))
    pd.DataFrame(rows).to_csv(out/'calibration_predictions.csv',index=False)
    # Fit all labeled tools, fixed epochs; training predictions are not test metrics.
    sm=sf.make_model(sp).fit(b,y); joblib.dump(sm,models/'svr.joblib')
    for seed,ep in zip(tf.SEEDS,epochs):
        _,_,_,state=tf.fit(x,a,yf,ids,ids,cfg,seed,device,ep,validation=False,batch=batch)
        torch.save(state,models/f'tcn_{seed}.pt'); print('Final TCN',seed,'saved',flush=True)
    np.savez_compressed(models/'references.npz',**truth)
    conf=dict(tcn_config=cfg,tcn_epochs=epochs,tcn_seeds=list(tf.SEEDS),tcn_alpha=ta,svr_params=sp,svr_alpha=sa,gate=list(gr),rul_rule=list(rule),threshold=150.,base_columns=bc,extended_columns=ec,training_tools=list(TOOLS),source_hashes=hashes,selection='Calibration on three tools; not independent test',versions=dict(torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=__import__('sklearn').__version__))
    dump(models/'config.json',conf); (out/'TRAINING_OK').write_text('OK',encoding='utf-8'); return conf

def prepare_tool(root,t,conf):
    root=Path(root); key=conf['tcn_config']['key']; proc=root/'data/processed'
    if t in TOOLS:
        d=load_dl_data(8192 if key=='local' else int(key),proc); mask=d['tool']==t
        x=(tf.prepare_local(d,proc,root/'data/raw') if key=='local' else d['X'])[mask]
        f=pd.read_parquet(proc/'features_base.parquet').sort_values(['tool','cut']); q=f[f.tool==t]
        check(np.array_equal(q.cut,np.arange(1,316)) and np.allclose(q.VB_max,d['y'][mask],atol=1e-4,rtol=0),'Example alignment')
        return x,q[conf['base_columns']].to_numpy(float),d['features'][mask],q.VB_max.to_numpy(float)
    shape=(315,8,7,2048) if key=='local' else (315,7,int(key))
    x=np.empty(shape,np.float32); b=np.empty((315,21),float); a=np.empty((315,94),np.float32)
    for i in range(315):
        raw=load_cut_signal(t,i+1,root/'data/raw'); seg,_=segment_steady_cutting(raw)
        f=extract_base_features(seg); e=extract_extended_features(seg)
        b[i]=[f[k] for k in conf['base_columns']]; a[i]=[e[k] for k in conf['extended_columns']]
        x[i]=tf.windows(seg) if key=='local' else resample_segment(seg,int(key))
        if (i+1)%50==0: print(t,'prepared',i+1,'/315',flush=True)
    check(all(np.isfinite(v).all() for v in (x,b,a)),f'Nonfinite example {t}')
    return x,b,a,None

def export(root,device=None,batch=16,save_signals=True):
    root=Path(root); out=root/'results/final_training'; models=out/'models'; examples=out/'examples'; examples.mkdir(exist_ok=True)
    (out/'EXPORT_OK').unlink(missing_ok=True)
    check((out/'TRAINING_OK').exists(),'Run final training first'); device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    conf=json.loads((models/'config.json').read_text(encoding='utf-8')); sm=joblib.load(models/'svr.joblib')
    # Only load locally generated trusted checkpoints (NumPy preprocessing state).
    states=[torch.load(models/f'tcn_{s}.pt',map_location='cpu',weights_only=False) for s in conf['tcn_seeds']]
    with np.load(models/'references.npz') as data: refs=[data[t].copy() for t in TOOLS]
    status=[]; cuts=np.arange(1,316)
    for t in ALL_TOOLS:
        try: x,b,a,y=prepare_tool(root,t,conf)
        except FileNotFoundError as ex:
            status.append(dict(tool=t,status='missing',detail=str(ex))); print(t,ex,flush=True); continue
        s=sf.smooth(sm.predict(b),conf['svr_alpha']); z=tf.smooth(predict_tcn(x,a,states,device,batch),conf['tcn_alpha'])
        h,w=gate(z,s,cuts,conf['gate']); r=bank(h,refs)[tuple(conf['rul_rule'])]
        check(all(np.isfinite(v).all() for v in (s,z,h,r)),f'Invalid prediction {t}')
        df=pd.DataFrame(dict(tool=t,cut=cuts,svr=s,tcn=z,hybrid=h,weight_svr=w,rul=r))
        if y is not None: df['y_true']=y
        df.to_csv(examples/f'{t}_final.csv',index=False)
        if save_signals: np.savez_compressed(examples/f'{t}_inputs.npz',X=x,base=b,extended=a,cut=cuts)
        status.append(dict(tool=t,status='ready',detail='training tool' if y is not None else 'unlabeled')); print(t,'exported',flush=True)
    # Separate historical LOTO evidence, not the fitted deployment estimator.
    for src,name in [('hybrid_optimization/predictions.csv','wear_loto_components.csv'),('hybrid_advanced_optimization/predictions.csv','wear_loto_hybrid.csv'),('rul_optimization/predictions.csv','rul_loto.csv')]:
        shutil.copy2(root/'results'/src,examples/name)
    # Preserve fold-specific settings for the future evaluation UI.
    for src,name in [('hybrid_optimization/manifest.json','wear_loto_components.json'),('hybrid_advanced_optimization/manifest.json','wear_loto_hybrid.json'),('rul_optimization/manifest.json','rul_loto.json')]:
        shutil.copy2(root/'results'/src,examples/name)
    df=pd.DataFrame(status); df.to_csv(out/'export_status.csv',index=False)
    if len(df)==6 and (df.status=='ready').all(): (out/'EXPORT_OK').write_text('OK',encoding='utf-8')
    return df
