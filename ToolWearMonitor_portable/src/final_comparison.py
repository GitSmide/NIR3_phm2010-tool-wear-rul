"""Read-only aggregation of external predictions; no fitting or tuning."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

TOOLS=('c1','c4','c6')
# Hash normalized source text, ignoring Windows versus Unix line endings.
REVIEWED_SOURCE_HASHES={'preprocessing.py': '7d3d14153423cc29b2f7c250aa25080e3b88a561f5a9bbcc914ac10731c22b76', 'features.py': '66c080a57c0762b61b9300e04064896aca044ddb3850f2511ad8235c9e507f68', 'dl_dataset.py': '89145022e42171df47ec1adb7eeecd68de80fe27d8e144c61e1ecbeb670418fe', 'svr_final.py': 'e5ba1a3d49abdffe03943773fd6b005a3c84b3399f22bea4ebd372f861105170', 'tcn_final.py': '23d1b634fef057cca51335ed22734e0fa1d794adff8b7d22e18e4d8b40d934b6', 'hybrid_final.py': '2cf025e6cc3b80171b69074e3793cb328309f99c6a96687590a393cf9e3f4714', 'hybrid_advanced.py': '67ff7d06c7ad8184274edd4b7786b6ae812c93ba8e44b4a6e739855b10aa3ff2', 'dl_tcn.py': 'e928da9ab9641faa5dbd3cb6f5aa8127a4d77dacf8bc748f607ed0e454f8904f'}
KEY=['stage','family','version','dataset','model']
SOURCES=[
 ('Benchmark','model_comparison/all_predictions.csv',63,None),
 ('SVR Final','svr_final_optimization/svr_final_predictions.csv',8,'SVR'),
 ('SVR Advanced','svr_advanced_optimization/advanced_predictions.csv',10,'SVR'),
 ('SVR Robust','svr_robust_optimization/robust_predictions.csv',6,'SVR'),
 ('TCN Final','tcn_final_optimization/tcn_final_predictions.csv',8,'TCN'),
 ('TCN Research','tcn_advanced_research/tcn_advanced_predictions.csv',14,'TCN'),
 ('TCN Multi-task','tcn_multitask_optimization/predictions.csv',14,'TCN'),
 ('Hybrid','hybrid_optimization/predictions.csv',8,'Hybrid'),
 ('Hybrid Advanced','hybrid_advanced_optimization/predictions.csv',15,'Hybrid'),
 ('Hybrid Learned','hybrid_learned_optimization/predictions.csv',9,'Hybrid'),
 ('Hybrid Multi-expert','hybrid_multiexpert_optimization/predictions.csv',9,'Hybrid')]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)

def coverage(q,keys):
    require(not q.duplicated(keys+['tool','cut']).any(),'Duplicate prediction keys')
    expected={(t,c) for t in TOOLS for c in range(1,316)}
    for key,g in q.groupby(keys,dropna=False):
        require(len(g)==945 and set(zip(g.tool,g.cut))==expected,f'Incomplete coverage: {key}')

def collect(root,labels):
    root=Path(root); r=root/'results'; missing=[str(r/p) for _,p,_,_ in SOURCES if not (r/p).is_file()]
    if missing: raise FileNotFoundError('Missing source files:\n'+'\n'.join(missing))
    labels=labels[['tool','cut','VB_max']].copy()
    require(len(labels)==945 and not labels.duplicated(['tool','cut']).any(),'Invalid reference labels')
    require(set(zip(labels.tool,labels.cut))=={(t,c) for t in TOOLS for c in range(1,316)},'Invalid label coverage')
    require(np.isfinite(labels.VB_max).all(),'Invalid reference values')
    parts=[]; sources=[]
    for stage,path,n,family in SOURCES:
        f=r/path; q=pd.read_csv(f,keep_default_na=False)
        q['stage']=stage
        if family is not None: q['family']=family
        for k in ['version','dataset']:
            if k not in q: q[k]='—'
        if family=='Hybrid':
            q.loc[q.model=='SVR Final refit','family']='SVR'
            q.loc[q.model=='TCN Fusion refit','family']='TCN'
        q=q[KEY+['tool','cut','y_true','y_pred']].copy()
        for k in ['cut','y_true','y_pred']: q[k]=pd.to_numeric(q[k],errors='raise')
        require(np.isfinite(q[['cut','y_true','y_pred']]).all().all(),f'Non-finite: {path}')
        require((q.cut==q.cut.astype(int)).all(),f'Noninteger cut: {path}')
        q['cut']=q.cut.astype(int)
        require(len(q)==n*945 and len(q[KEY].drop_duplicates())==n,f'Unexpected size: {path}')
        coverage(q,KEY)
        check=q.merge(labels,on=['tool','cut'],how='left',validate='many_to_one')
        require(np.allclose(check.y_true,check.VB_max,rtol=0,atol=1e-4),f'Label mismatch: {path}')
        parts.append(q); sources.append(dict(stage=stage,path=path,configurations=n,rows=len(q),sha256=sha(f)))
    return pd.concat(parts,ignore_index=True),pd.DataFrame(sources)

def summarize(pred):
    rows=[]
    for key,q in pred.groupby(KEY+['tool'],sort=False):
        q=q.sort_values('cut'); y=q.y_true.to_numpy(float); z=q.y_pred.to_numpy(float); e=z-y; late=e[q.cut.to_numpy()>=253]
        rows.append(dict(zip(KEY+['tool'],key),MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),R2=r2_score(y,z),bias=e.mean(),late_MAE=np.abs(late).mean(),late_RMSE=np.sqrt(np.mean(late**2)),late_bias=late.mean(),n=len(q),n_late=len(late)))
    fold=pd.DataFrame(rows)
    s=fold.groupby(KEY,sort=False).agg(MAE_mean=('MAE','mean'),RMSE_mean=('RMSE','mean'),R2_mean=('R2','mean'),MAE_std=('MAE','std'),MAE_worst=('MAE','max'),late_MAE_mean=('late_MAE','mean'),late_MAE_worst=('late_MAE','max'),late_bias_mean=('late_bias','mean')).reset_index()
    s['label']=s.model+np.where(s.dataset.isin(['base','extended']),' / '+s.dataset,'')
    s=s.sort_values(['MAE_mean','late_MAE_mean',*KEY]).reset_index(drop=True)
    a=s[['MAE_mean','late_MAE_mean']].to_numpy(); s['pareto']=[not np.any(np.all(a<=v,axis=1)&np.any(a<v,axis=1)) for v in a]
    return fold,s

def audit_winner(root,pred,labels):
    from src.hybrid_advanced import gate,rules
    r=Path(root)/'results'; prior=r/'hybrid_optimization'; adv=r/'hybrid_advanced_optimization'
    manifest=json.loads((adv/'manifest.json').read_text()); old=json.loads((prior/'manifest.json').read_text())
    for f,h in manifest['source_hashes'].items(): require(sha(prior/f)==h,f'Source hash changed: {f}')
    inner=pd.read_csv(prior/'inner_predictions.csv'); require(len(inner)==1890 and not inner.duplicated(['test_tool','tool','cut']).any(),'Invalid inner keys')
    expected={(t,v,c) for t in TOOLS for v in TOOLS if v!=t for c in range(1,316)}
    require(set(zip(inner.test_tool,inner.tool,inner.cut))==expected,'Invalid inner split')
    require(np.isfinite(inner[['y_true','tcn','svr']]).all().all(),'Nonfinite inner predictions')
    check=inner.merge(labels[['tool','cut','VB_max']],on=['tool','cut'],validate='many_to_one')
    require(np.allclose(check.y_true,check.VB_max,rtol=0,atol=1e-4),'Inner labels mismatch')
    def get(stage,model,tool,dataset=None):
        q=pred[(pred.stage==stage)&(pred.model==model)&(pred.tool==tool)]
        if dataset is not None: q=q[q.dataset==dataset]
        require(len(q)==315,f'Missing/ambiguous reference {stage}/{model}/{tool}')
        return q.sort_values('cut').y_pred.to_numpy(float)
    out=[]; rr=rules()['Hybrid Hysteresis']; weights=[]
    for tool in TOOLS:
        candidates=[]
        v=[inner[(inner.test_tool==tool)&(inner.tool==t)].sort_values('cut') for t in TOOLS if t!=tool]
        for i,rule in enumerate(rr):
            ma=[]; late=[]
            for q in v:
                z,_=gate(q.tcn,q.svr,q.cut,rule); e=np.abs(z-q.y_true.to_numpy()); ma.append(e.mean()); late.append(e[q.cut.to_numpy()>=253].mean())
            candidates.append((float(np.mean(ma))+.5*float(np.mean(late)),i,rule))
        score,_,rule=min(candidates); saved=manifest['rules'][tool]['Hybrid Hysteresis']['rule']
        require(tuple(saved)==tuple(rule),f'Rule selection mismatch: {tool}')
        t=get('Hybrid','TCN Fusion refit',tool); s=get('Hybrid','SVR Final refit',tool); cuts=np.arange(1,316)
        z,w=gate(t,s,cuts,rule); target=get('Hybrid Advanced','Hybrid Hysteresis',tool)
        d=float(np.max(np.abs(z-target))); require(d<=1e-8,f'Winner reproduction failed: {tool}')
        for n in range(1,316): require(np.allclose(z[:n],gate(t[:n],s[:n],cuts[:n],rule)[0],rtol=0,atol=1e-10),f'Noncausal gate {tool}/{n}')
        ds=float(np.max(np.abs(s-get('SVR Final','SVR Final Current causal',tool,'base')))); dt=float(np.max(np.abs(t-get('TCN Final','TCN Fusion causal',tool))))
        require(ds<=1e-4 and dt<=1e-4,f'Refit mismatch: {tool}')
        for stage in ['Hybrid Learned','Hybrid Multi-expert']:
            require(np.allclose(z,get(stage,'Hybrid Hysteresis',tool),rtol=0,atol=1e-8),f'Copied winner mismatch {stage}/{tool}')
        out.append(dict(tool=tool,train_tools=','.join(t for t in TOOLS if t!=tool),rule=json.dumps(rule),inner_objective=score,max_reproduction_error=d,svr_refit_difference=ds,tcn_refit_difference=dt,prefix_checks=315,svr_alpha=old[tool]['svr']['alpha'],tcn_alpha=old[tool]['tcn']['alpha']))
        weights.extend(dict(tool=tool,cut=int(c),svr_weight=float(wi),tcn=float(ti),svr=float(si),hybrid=float(zi)) for c,wi,ti,si,zi in zip(cuts,w,t,s,z))
    return pd.DataFrame(out),pd.DataFrame(weights)

def run(root,labels=None):
    root=Path(root); out=root/'results'/'final_comparison'; out.mkdir(parents=True,exist_ok=True)
    if labels is None: labels=pd.read_parquet(root/'data'/'processed'/'features_base.parquet')
    p,sources=collect(root,labels); f,s=summarize(p); audit,w=audit_winner(root,p,labels)
    src=[]
    for name,expected in REVIEWED_SOURCE_HASHES.items():
        path=root/'src'/name
        actual=hashlib.sha256(path.read_text(encoding='utf-8-sig').encode('utf-8')).hexdigest() if path.is_file() else None
        src.append(dict(file=name,reviewed_hash=expected,local_hash=actual,match=actual==expected))
    source_code=pd.DataFrame(src); source_code.to_csv(out/'source_code_audit.csv',index=False)
    if not source_code.match.all(): print('WARNING: local sources differ from reviewed archives or are missing; static audit does not establish equivalence.')
    require(len(s)==164 and len(f)==492 and len(p)==154980,'Unexpected total')
    # Keep every recorded configuration; separately mark exact repeated prediction vectors.
    fingerprints=[]
    for key,q in p.groupby(KEY,sort=False):
        z=q.sort_values(['tool','cut']).y_pred.to_numpy(dtype='<f8'); fingerprints.append(dict(zip(KEY,key),prediction_sha256=hashlib.sha256(z.tobytes()).hexdigest()))
    s=s.merge(pd.DataFrame(fingerprints),on=KEY,validate='one_to_one'); s['exact_duplicate']=s.duplicated('prediction_sha256')
    winner=s[(s.stage=='Hybrid Advanced')&(s.model=='Hybrid Hysteresis')]
    require(len(winner)==1,'Missing fixed winner')
    canonical=~s.model.isin(['SVR Final refit','TCN Fusion refit','Hybrid Nested Selected (prior)']) & ((s.model!='Hybrid Hysteresis')|(s.stage=='Hybrid Advanced'))
    best=s[canonical].groupby('family',sort=False).head(1); stages=s.groupby('stage',sort=False).head(1)
    # Exclude copied standalone models and copied prior hybrid when reporting stage-specific progress.
    progress=s[~s.model.isin(['SVR Final refit','TCN Fusion refit','Hybrid Hysteresis','Hybrid Nested Selected (prior)']) | ((s.stage=='Hybrid Advanced')&(s.model=='Hybrid Hysteresis'))].groupby('stage',sort=False).head(1)
    for name,q in [('all_predictions',p),('fold_metrics',f),('all_configurations',s),('source_inventory',sources),('best_by_family',best),('best_by_stage',stages),('best_new_by_stage',progress),('pareto_front',s[s.pareto]),('winner_fold_metrics',f[(f.stage=='Hybrid Advanced')&(f.model=='Hybrid Hysteresis')]),('winner_audit',audit),('winner_weights',w),('winner_predictions',p[(p.stage=='Hybrid Advanced')&(p.model=='Hybrid Hysteresis')])]: q.to_csv(out/f'{name}.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(recorded_configurations=len(s),exact_unique_prediction_vectors=int(s.prediction_sha256.nunique()),folds=len(f),rows=len(p),late_cut=253,winner={'stage':'Hybrid Advanced','model':'Hybrid Hysteresis'},source_code_matches_reviewed=bool(source_code.match.all()),evaluation='exploratory outer LOTO; not independent model-selection validation'),indent=2),encoding='utf-8')
    return p,f,s,best,progress,audit,w
