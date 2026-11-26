"""Official GPROF-IR small backbone components, adapted task head and input.

Encoder/decoder stage widths/depths/factories are loaded from the official
commit-pinned TOML. Official pytorch_retrieve 0.1.6 convolution modules are used
unchanged; its optional Lightning configuration/training entry point is skipped.
This is a same-input/task adaptation, not an exact reproduction of published
single-channel quantile rain-rate scores or weights.
"""
from pathlib import Path
import math
import sys,types,tomllib
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'prior_code/runtime/pytorch_retrieve'
if 'pytorch_retrieve' not in sys.modules:
    pkg=types.ModuleType('pytorch_retrieve');pkg.__path__=[str(RUNTIME)];sys.modules['pytorch_retrieve']=pkg
from pytorch_retrieve.modules.conv.blocks import InvertedBottleneck
from pytorch_retrieve.modules.conv.encoders import Encoder
from pytorch_retrieve.modules.conv.decoders import Decoder
from pytorch_retrieve.modules.conv.stems import BasicConv as Stem
from pytorch_retrieve.modules.conv.heads import BasicConv as Head
from pytorch_retrieve.modules.normalization import LayerNormFirst

def log_mean_probabilities(logits,cell_size=4):
    """Stable log of area-mean class probabilities, without clipping gradients."""
    b,c,h,w=logits.shape;assert h%cell_size==0 and w%cell_size==0
    z=F.log_softmax(logits,dim=1).reshape(b,c,h//cell_size,cell_size,w//cell_size,cell_size)
    z=z.permute(0,1,2,4,3,5).reshape(b,c,h//cell_size,w//cell_size,cell_size**2)
    return torch.logsumexp(z,dim=-1)-math.log(cell_size**2)

class GprofComposition(nn.Module):
    def __init__(self,cin):
        super().__init__()
        cfg=tomllib.loads((HERE/'prior_code/gprof_ir_source/models/gprof_ir_cmb_1/model.toml').read_text())['architecture']
        e=cfg['encoder'];d=cfg['decoder']
        self.stem=Stem(cin,e['channels'][0],kernel_size=3)
        self.encoder=Encoder(channels=e['channels'],stage_depths=e['stage_depths'],downsampling_factors=e['downsampling_factors'],block_factory=[InvertedBottleneck(**k) for k in e['block_factory_args']],skip_connections=True)
        self.decoder=Decoder(channels=[e['channels'][-1]]+d['channels'],stage_depths=d['stage_depths'],upsampling_factors=d['upsampling_factors'],block_factory=[InvertedBottleneck(**k) for k in d['block_factory_args']],skip_connections=self.encoder.skip_connections)
        self.head=Head(d['channels'][-1],4,depth=3,activation_factory=nn.GELU,normalization_factory=LayerNormFirst)
    def forward(self,x,return_log_probs=False):
        x=F.pad(x[:,:,:520,:520],(0,24,0,24))
        logits=self.head(self.decoder(self.encoder(self.stem(x)))).float()
        if return_log_probs:return log_mean_probabilities(logits[:,:,:260,:260],4)
        p=logits.softmax(1)
        assert p.shape[-2:]==(272,272),p.shape
        return F.avg_pool2d(p[:,:,:260,:260],4)

if __name__=='__main__':
    net=GprofComposition(20)
    with torch.no_grad():p=net(torch.randn(1,20,528,528))
    assert p.shape==(1,4,65,65)
    torch.testing.assert_close(p.sum(1),torch.ones_like(p[:,0]),atol=2e-6,rtol=0)
    print('Official backbone forward passed; parameters',sum(v.numel() for v in net.parameters()))
