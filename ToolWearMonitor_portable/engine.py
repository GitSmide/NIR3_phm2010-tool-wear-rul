"""Inference and causal postprocessing for the final NIR models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

TOOLS = tuple(f'c{i}' for i in range(1,7))
ROOT = Path(__file__).resolve().parent

def config(root=ROOT):
    return json.loads((root/'models/config.json').read_text(encoding='utf-8'))

def example(tool, root=ROOT):
    q = pd.read_csv(root/'data'/f'{tool}_final.csv').sort_values('cut')
    validate(q)
    return q

def validate(q):
    if not len(q) or not np.array_equal(q.cut.to_numpy(), np.arange(1,len(q)+1)):
        raise ValueError('Проходы должны идти без пропусков, начиная с 1.')
    if not np.isfinite(q[['svr','tcn']].to_numpy(float)).all():
        raise ValueError('Обнаружены некорректные прогнозы.')

def references(root=ROOT):
    with np.load(root/'models/references.npz',allow_pickle=False) as f:
        return [f[t].copy() for t in config(root)['training_tools']]

def rul(wear, refs, rule, threshold=150., horizon=315):
    """Single-rule implementation of rul_optimization.bank, no future query passes."""
    family, w, align, vel, age_weight, discount = rule
    if family != 'Conservative':
        raise ValueError('Ожидается конфигурация Conservative.')
    z=np.asarray(wear,float); t=np.arange(1,len(z)+1)
    def slope(a):
        i=np.arange(len(a)); j=np.maximum(0,i-int(w))
        return (a-a[j])/np.maximum(1,i-j)
    s=slope(z); estimates=[]; distances=[]
    for r in refs:
        r=np.asarray(r,float)
        hits=np.flatnonzero(r>=threshold)
        if not len(hits):
            raise ValueError('Эталонная кривая не достигает порога.')
        end=int(hits[0])+1; r=r[:end]; u=np.arange(1,end+1)
        a=z[:,None]-r[None,:]-align*(z[0]-r[0])
        d=(a/20)**2+vel*((s[:,None]-slope(r)[None,:])/.5)**2+age_weight*((t[:,None]-u[None,:])/80)**2
        ids=np.argsort(d,axis=1,kind='stable')[:,:5]
        dd=np.take_along_axis(d,ids,axis=1); weights=1/(1+dd)
        estimates.append((weights*(end-u[ids])).sum(1)/weights.sum(1)); distances.append(dd[:,0])
    weights=1/(1+np.asarray(distances))
    pred=(np.asarray(estimates)*weights).sum(0)/weights.sum(0)
    return np.where(np.maximum.accumulate(z>=threshold),0,np.clip(pred*discount,0,horizon))

def calculate(q, conf, refs, model='Hybrid Hysteresis', rule=None, discount=None):
    from src.hybrid_advanced import gate
    validate(q)
    q=q.copy()
    h,w=gate(q.tcn,q.svr,q.cut,rule or conf['gate'])
    q['hybrid']=h; q['weight_svr']=w
    q['wear']= {'Hybrid Hysteresis':q.hybrid,'SVR Final':q.svr,'TCN Fusion':q.tcn}[model]
    rr=list(conf['rul_rule'])
    if discount is not None: rr[-1]=discount
    q['rul']=rul(q.wear,refs,rr,conf['threshold'])
    return q

def history(tool,model,root=ROOT):
    p=pd.read_csv(root/'data/wear_loto_hybrid.csv')
    name={'Hybrid Hysteresis':'Hybrid Hysteresis','SVR Final':'SVR Final refit','TCN Fusion':'TCN Fusion refit'}[model]
    q=p[(p.tool==tool)&(p.model==name)].sort_values('cut').copy()
    if not len(q): raise ValueError('Нет результатов LOTO для этой модели.')
    q=q.rename(columns={'y_pred':'wear','svr_weight':'weight_svr'})
    if model=='Hybrid Hysteresis':
        r=pd.read_csv(root/'data/rul_loto.csv')
        r=r[(r.tool==tool)&(r.model=='Conservative')][['cut','rul_pred','rul_true','evaluate']]
        q=q.merge(r,on='cut',validate='one_to_one').rename(columns={'rul_pred':'rul'})
    return q

def infer(files, conf, root=ROOT, device_name='cpu'):
    import re, torch, joblib
    from src.final_training import predict_tcn
    from src.preprocessing import segment_steady_cutting
    from src.features import extract_base_features,extract_extended_features
    from src.dl_preprocessing import resample_segment
    from src import svr_final as sf,tcn_final as tf
    items=[]
    for f in files:
        match=re.search(r'(\d+)\.csv$',f.name,re.I)
        if not match: raise ValueError(f'В имени {f.name} нет номера прохода.')
        items.append((int(match.group(1)),f))
    items.sort(key=lambda i:i[0])
    if [i for i,f in items]!=list(range(1,len(items)+1)): raise ValueError('Загрузите проходы 001…N, без пропусков и дублей.')
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA недоступна.')
    sm=joblib.load(root/'models/svr.joblib')
    states=[torch.load(root/'models'/f'tcn_{s}.pt',map_location='cpu',weights_only=False) for s in conf['tcn_seeds']]
    # Chunk the signals: memory is bounded even when 315 passes are uploaded.
    sr=[]; tr=[]; x=[]; b=[]; a=[]
    key=conf['tcn_config']['key']
    def flush():
        if not x:return
        sr.extend(sm.predict(np.asarray(b)))
        tr.extend(predict_tcn(np.asarray(x),np.asarray(a),states,device,batch=8))
        x.clear(); b.clear(); a.clear()
    for i,f in items:
        f.seek(0)
        raw=pd.read_csv(f,header=None,dtype=np.float32).to_numpy(copy=True)
        if raw.ndim!=2 or raw.shape[1]!=7 or not np.isfinite(raw).all(): raise ValueError(f'{f.name}: требуется 7 числовых каналов.')
        seg,_=segment_steady_cutting(raw)
        fb=extract_base_features(seg); fa=extract_extended_features(seg)
        b.append([fb[k] for k in conf['base_columns']]); a.append([fa[k] for k in conf['extended_columns']])
        x.append(tf.windows(seg) if key=='local' else resample_segment(seg,int(key)))
        if len(x)==8:flush()
    flush()
    return pd.DataFrame({'cut':np.arange(1,len(items)+1),'svr':sf.smooth(np.asarray(sr),conf['svr_alpha']),'tcn':tf.smooth(np.asarray(tr),conf['tcn_alpha'])})
