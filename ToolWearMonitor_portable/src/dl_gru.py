"""GRU models and causal pass histories; compatible with dl_training.fit_predict."""
import numpy as np
import torch
from torch import nn


def causal_history(features, tool, cut, window):
    """Return N x F x W; left-pad by repeating the first available pass."""
    features=np.asarray(features,dtype=np.float32)
    tool=np.asarray(tool); cut=np.asarray(cut)
    if features.ndim!=2 or len(features)!=len(tool) or len(tool)!=len(cut) or window<1:
        raise ValueError('Invalid history input')
    x=np.empty((len(tool),features.shape[1],window),dtype=np.float32)
    for t in np.unique(tool):
        idx=np.flatnonzero(tool==t); idx=idx[np.argsort(cut[idx])]
        if not np.array_equal(cut[idx],np.arange(1,len(idx)+1)):
            raise ValueError('Missing or duplicated cuts')
        positions=np.maximum(0,np.arange(len(idx))[:,None]+np.arange(1-window,1)[None,:])
        x[idx]=features[idx[positions]].transpose(0,2,1)
    return x


class GRURegressor(nn.Module):
    def __init__(self, mode='signal', input_channels=7, hidden=48, layers=1, dropout=.15, kernel=9):
        super().__init__()
        if mode not in ('signal','history'): raise ValueError(mode)
        self.mode=mode
        if mode=='signal':
            blocks=[]; inp=input_channels
            for width in (16,32,48):
                blocks.extend([nn.Conv1d(inp,width,kernel,stride=4,padding=kernel//2,bias=False),nn.BatchNorm1d(width),nn.GELU()]); inp=width
            self.encoder=nn.Sequential(*blocks); dim=inp
        else:
            self.encoder=nn.Sequential(nn.Linear(input_channels,48),nn.LayerNorm(48),nn.GELU()); dim=48
        self.gru=nn.GRU(dim,hidden,num_layers=layers,batch_first=True,dropout=dropout if layers>1 else 0)
        self.head=nn.Sequential(nn.Linear(hidden,48),nn.GELU(),nn.Dropout(dropout),nn.Linear(48,1))
    def forward(self,x,features=None):
        if self.mode=='signal': h=self.encoder(x).transpose(1,2).contiguous()
        else: h=self.encoder(x.transpose(1,2).clamp(-5,5))
        h,_=self.gru(h)
        return self.head(h[:,-1]).squeeze(-1)
