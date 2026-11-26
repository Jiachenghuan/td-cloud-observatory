"""One fixed scratch spatial IR residual; final heads exactly zero at initialization."""
import torch
from torch import nn

class DilatedResidual(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(48,48,3,padding=dilation,dilation=dilation,groups=48),nn.GELU(),nn.Conv2d(48,48,1),nn.GroupNorm(6,48,eps=1e-5,affine=True))
    def forward(self,x):return x+self.branch(x)

class SpatialResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(22,24,4,stride=2,padding=1),nn.GroupNorm(4,24),nn.GELU(),nn.Conv2d(24,32,4,stride=2,padding=1),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,48,4,stride=2,padding=1),nn.GroupNorm(6,48),nn.GELU(),DilatedResidual(2),DilatedResidual(4))
        self.local_head=nn.Conv2d(48,4,1)
        self.global_head=nn.Sequential(nn.Linear(48,16),nn.GELU(),nn.Linear(16,4))
        nn.init.zeros_(self.local_head.weight);nn.init.zeros_(self.local_head.bias)
        nn.init.zeros_(self.global_head[-1].weight);nn.init.zeros_(self.global_head[-1].bias)
    def forward(self,x):
        z=self.encoder(x[:,:,:520,:520]);assert z.shape[-2:]==(65,65)
        return self.local_head(z).float()+self.global_head(z.mean((-2,-1))).float()[:,:,None,None]

def base_mlp():
    return nn.Sequential(nn.Linear(28,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,4))
