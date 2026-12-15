"""Lightweight standalone test; no real model weights or prediction files required."""
import numpy as np
from src.rul_prediction import candidates, forecast_bank, metrics, HORIZON

def main():
    rng=np.random.default_rng(1703)
    x=np.arange(1,316)
    refs=[40+.45*x, 60+.38*x]
    y=50+.4*x
    wear=y+rng.normal(0,2,len(x))
    rules=candidates();bank=forecast_bank(wear,refs,rules)
    assert len(bank)==len(set(rules))
    for n in (1,2,5,30,100,250,314):
        short=forecast_bank(wear[:n],refs,rules)
        for r,z in short.items():
            assert np.allclose(z,bank[r][:n],rtol=0,atol=1e-8),r
            assert np.isfinite(z).all() and ((z>=0)&(z<=HORIZON)).all()
    for z in bank.values():
        assert metrics(z,y)['n']==250
    print('RUL synthetic tests: OK',len(rules),'rules')
if __name__=='__main__':main()
