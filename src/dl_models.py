"""Reusable neural architectures for pass-level wear regression."""
import torch
from torch import nn

class CNNRegressor(nn.Module):
    def __init__(self, widths=(16,32,64), kernel=9, dropout=0.15, hybrid=False, n_features=94):
        super().__init__()
        blocks=[]; inp=7
        for i,w in enumerate(widths):
            blocks.extend([nn.Conv1d(inp,w,kernel,padding=kernel//2,stride=2,bias=False),
                           nn.BatchNorm1d(w),nn.GELU(),nn.MaxPool1d(2)])
            inp=w
        self.encoder=nn.Sequential(*blocks)
        self.hybrid=hybrid
        self.tabular=nn.Sequential(nn.Linear(n_features,32),nn.GELU(),nn.Dropout(dropout)) if hybrid else None
        self.head=nn.Sequential(nn.Linear(2*inp+(32 if hybrid else 0),64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,1))
    def forward(self,x,features=None):
        h=self.encoder(x)
        h=torch.cat([h.mean(-1),h.amax(-1)],dim=1)
        if self.hybrid:
            h=torch.cat([h,self.tabular(features)],dim=1)
        return self.head(h).squeeze(-1)
