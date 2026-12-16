"""Aligned PHM arrays and fold-local preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import DATA_PROCESSED_DIR, TOOLS, N_CUTS


def load_dl_data(length, directory=DATA_PROCESSED_DIR, trusted_legacy=False):
    directory = Path(directory)
    path = directory / ('dl_signals.npz' if length == 2048 else f'dl_signals_{length}.npz')
    # The original notebook stored tool identifiers as an object array.
    with np.load(path, allow_pickle=(length == 2048 and trusted_legacy)) as d:
        x = d['X'].astype(np.float32, copy=False)
        tool = d['tool'].astype(str)
        cut = d['cut'].astype(int)
        y = d['VB_max'].astype(np.float32)
    order = np.lexsort((cut, tool))
    x, tool, cut, y = x[order], tool[order], cut[order], y[order]
    expected = [(t,c) for t in sorted(TOOLS) for c in range(1,N_CUTS+1)]
    if list(zip(tool,cut)) != expected or x.shape != (len(expected),7,length):
        raise ValueError('Unexpected DL dataset coverage or shape')
    f = pd.read_parquet(directory/'features_extended.parquet').sort_values(['tool','cut'])
    if list(zip(f.tool,f.cut)) != expected or not np.allclose(f.VB_max,y,atol=1e-4,rtol=0):
        raise ValueError('Signal and feature labels differ')
    a = f.drop(columns=['tool','cut','VB_max']).to_numpy(dtype=np.float32)
    if a.shape[1] != 94 or not all(np.isfinite(v).all() for v in (x,y,a)):
        raise ValueError('Invalid data')
    return dict(X=x, tool=tool, cut=cut, y=y, features=a)


def fit_preprocessor(data, train):
    x = data['X'][train]
    mu = x.mean(axis=(0,2),dtype=np.float64)
    sd = x.std(axis=(0,2),dtype=np.float64)
    a = data['features'][train].astype(np.float64)
    # Ignore effectively constant engineered features, e.g. detrended means.
    am, ast = a.mean(0), a.std(0)
    keep = ast > 1e-10
    y = data['y'][train]
    return dict(x_mean=mu.astype(np.float32),x_scale=np.maximum(sd,1e-8).astype(np.float32),
                f_mean=am.astype(np.float32),f_scale=np.maximum(ast,1e-10).astype(np.float32),
                f_keep=keep,y_mean=float(y.mean()),y_scale=max(float(y.std()),1e-6))


def transform(data, indices, p):
    x = (data['X'][indices]-p['x_mean'][None,:,None])/p['x_scale'][None,:,None]
    a = (data['features'][indices]-p['f_mean'])/p['f_scale']
    a[:,~p['f_keep']] = 0
    return np.ascontiguousarray(x,dtype=np.float32), np.clip(a,-5,5).astype(np.float32)
