"""Synthetic end-to-end regression test; does not touch project data."""
from pathlib import Path
import sys,tempfile,json,shutil
import numpy as np,pandas as pd
from src.final_comparison import SOURCES,TOOLS,run,sha
from src.hybrid_advanced import gate,rules

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); r=root/'results'; cuts=np.arange(1,316)
        labels=pd.concat([pd.DataFrame({'tool':t,'cut':cuts,'VB_max':35+cuts*.5+i*5}) for i,t in enumerate(TOOLS)],ignore_index=True)
        def make(name,family=None,dataset='—',pred=None):
            q=labels.rename(columns={'VB_max':'y_true'}).copy(); q['model']=name; q['family']=family or 'TCN'; q['dataset']=dataset; q['version']='—'; q['y_pred']=q.y_true+5 if pred is None else pred; return q
        sv=labels.VB_max.to_numpy()+np.sin(np.tile(cuts,3)); tc=labels.VB_max.to_numpy()-8
        inner=[]; saved={}; old={}; hy=[]
        for test in TOOLS:
            v=labels[labels.tool!=test].rename(columns={'VB_max':'y_true'}).copy(); v['test_tool']=test; v['tcn']=v.y_true-8; v['svr']=v.y_true+np.sin(v.cut); inner.append(v)
            opt=[]
            for i,rule in enumerate(rules()['Hybrid Hysteresis']):
                ma=[];late=[]
                for _,q in v.groupby('tool'):
                    z,_=gate(q.tcn,q.svr,q.cut,rule); e=np.abs(z-q.y_true.to_numpy()); ma.append(e.mean());late.append(e[q.cut>=253].mean())
                opt.append((np.mean(ma)+.5*np.mean(late),i,rule))
            _,_,rule=min(opt); saved[test]={'Hybrid Hysteresis':{'rule':rule}}; old[test]={'svr':{'alpha':.1},'tcn':{'alpha':.25}}
            m=labels.tool==test; hy.extend(gate(tc[m],sv[m],cuts,rule)[0])
        for stage,path,n,family in SOURCES:
            p=r/path;p.parent.mkdir(parents=True,exist_ok=True); parts=[]
            if stage=='SVR Final':parts.append(make('SVR Final Current causal','SVR','base',sv))
            if stage=='TCN Final':parts.append(make('TCN Fusion causal','TCN',pred=tc))
            if stage.startswith('Hybrid'):
                parts.extend([make('SVR Final refit','SVR',pred=sv),make('TCN Fusion refit','TCN',pred=tc)])
                if stage!='Hybrid':parts.append(make('Hybrid Hysteresis','Hybrid',pred=hy))
            for i in range(n-len(parts)):parts.append(make(f'Candidate {i}',family))
            pd.concat(parts).to_csv(p,index=False)
        prior=r/'hybrid_optimization'; pd.concat(inner).to_csv(prior/'inner_predictions.csv',index=False); (prior/'manifest.json').write_text(json.dumps(old))
        adv=r/'hybrid_advanced_optimization'; (adv/'manifest.json').write_text(json.dumps({'source_hashes':{f:sha(prior/f) for f in ['inner_predictions.csv','predictions.csv','manifest.json']},'rules':saved}))
        p,f,s,b,prog,a,w=run(root,labels); assert (len(p),len(f),len(s),len(w))==(154980,492,164,945)
        assert a.prefix_checks.sum()==945
        # Deliberately corrupt a source to verify the audit fails rather than quietly continuing.
        p0=prior/'inner_predictions.csv'; x=pd.read_csv(p0); x.loc[0,'y_true']+=1; x.to_csv(p0,index=False)
        try:run(root,labels)
        except ValueError as e: assert 'Source hash changed' in str(e),str(e)
        else: raise AssertionError('Corruption was not detected')
        print('SYNTHETIC FINAL COMPARISON: OK')
if __name__=='__main__':main()
