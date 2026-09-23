import platform
import subprocess
import time
import torch
import torchvision
from .common import ROOT, ART, save_json


def main():
    assert torch.cuda.is_available(), 'CUDA must work; do not silently fall back to CPU training.'
    start=time.time()
    x=torch.randn(4,3,224,224,device='cuda')
    model=torch.nn.Sequential(torch.nn.Conv2d(3,16,3,padding=1),torch.nn.GELU(),torch.nn.AdaptiveAvgPool2d(1)).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(x).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    boxes=torch.tensor([[0.,0.,10.,10.],[1.,1.,11.,11.]],device='cuda')
    assert len(torchvision.ops.nms(boxes,torch.tensor([.9,.8],device='cuda'),.5))==1
    info=dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
        total_memory_gib=torch.cuda.get_device_properties(0).total_memory/2**30,bf16_backward_and_cuda_nms='passed',seconds=time.time()-start)
    save_json(ART/'environment.json',info)
    import sys
    frozen=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    lines=[f'torch=={torch.__version__}' if line.startswith('torch @ ') else line for line in frozen.splitlines()]
    (ROOT/'requirements-lock.txt').write_text('--extra-index-url https://download.pytorch.org/whl/cu128\n'+'\n'.join(lines)+'\n',encoding='utf-8')
    print(info,flush=True)


if __name__=='__main__':main()
