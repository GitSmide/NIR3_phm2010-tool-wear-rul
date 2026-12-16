import numpy as np
import engine as e
c=e.config(); refs=e.references()
for t in e.TOOLS:
    q=e.example(t)
    assert len(q)==315 and (('y_true' in q)==(t in c['training_tools']))
    z=e.calculate(q,c,refs)
    for k in ('hybrid','weight_svr','rul'):
        assert np.allclose(z[k],q[k],rtol=0,atol=1e-6),(t,k,float(np.max(abs(z[k]-q[k]))))
    for n in (1,35,150,314):
        a=e.calculate(q.iloc[:n],c,refs)
        assert np.allclose(a[['wear','rul']],z.iloc[:n][['wear','rul']],rtol=0,atol=1e-9)
for t in c['training_tools']:
    for model in ('Hybrid Hysteresis','SVR Final','TCN Fusion'):
        assert len(e.history(t,model))==315
print('RELEASE OK: 6 примеров, совпадение экспортированных прогнозов, причинность, LOTO.')
