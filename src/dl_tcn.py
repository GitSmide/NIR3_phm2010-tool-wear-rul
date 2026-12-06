"""Causal residual TCN with optional channel gates and tabular fusion."""
import torch
from torch import nn
from torch.nn import functional as F

class CausalConv(nn.Conv1d):
    def forward(self,x):
        return super().forward(F.pad(x,((self.kernel_size[0]-1)*self.dilation[0],0)))

class Block(nn.Module):
    def __init__(self,width,k,d,dropout):
        super().__init__()
        self.net=nn.Sequential(CausalConv(width,width,k,dilation=d),nn.GELU(),nn.Dropout(dropout),CausalConv(width,width,k,dilation=d),nn.GELU(),nn.Dropout(dropout))
    def forward(self,x): return x+self.net(x)

class Gate(nn.Module):
    def __init__(self,c):
        super().__init__(); h=max(4,c//4)
        self.net=nn.Sequential(nn.Linear(2*c,h),nn.GELU(),nn.Linear(h,c),nn.Sigmoid())
    def forward(self,x):
        s=torch.cat([x.mean(-1),x.abs().mean(-1)],dim=1)
        return x*(2*self.net(s).unsqueeze(-1))

class TCNRegressor(nn.Module):
    def __init__(self,mode='signal',input_channels=7,width=32,depth=4,kernel=3,dropout=.15,attention=True,hybrid=False):
        super().__init__()
        if mode not in ('signal','history'): raise ValueError(mode)
        self.mode=mode; self.hybrid=hybrid
        self.gate=Gate(input_channels) if attention else nn.Identity()
        if mode=='signal':
            self.stem=nn.Sequential(nn.Conv1d(input_channels,16,15,stride=4,padding=7),nn.GELU(),nn.Conv1d(16,width,9,stride=4,padding=4),nn.GELU())
        else: self.stem=nn.Conv1d(input_channels,width,1)
        self.blocks=nn.Sequential(*(Block(width,kernel,2**i,dropout) for i in range(depth)))
        self.tab=nn.Sequential(nn.Linear(94,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(dropout)) if hybrid else None
        self.head=nn.Sequential(nn.Linear(2*width+(32 if hybrid else 0),48),nn.GELU(),nn.Dropout(dropout),nn.Linear(48,1))
    def forward(self,x,features=None):
        # Whole input window is observed at prediction time, including current pass.
        if self.mode=='history': x=x.clamp(-5,5)
        h=self.blocks(self.stem(self.gate(x)))
        z=torch.cat([h.mean(-1),h.amax(-1) if self.mode=='signal' else h[:,:,-1]],dim=1)
        if self.hybrid: z=torch.cat([z,self.tab(features)],dim=1)
        return self.head(z).squeeze(-1)
