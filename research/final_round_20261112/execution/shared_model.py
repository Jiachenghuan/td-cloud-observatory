"""Final-round shared GPROF and numerically stable observation operators.

Support and native IDs belong only to supervision/evaluation, never model input.
Fine logits are 4 km; repeating each value 2x2 maps to existing 2 km queries.
"""
from pathlib import Path
import sys, math
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
V6 = ROOT / 'research/problem_research_20261029/control/research_v6_10h'
sys.path.insert(0, str(V6))
from gprof_backbone import GprofComposition, log_mean_probabilities


class SharedGprof(GprofComposition):
    def __init__(self, cin=22):
        super().__init__(cin)

    def fine_logits(self, x):
        x = F.pad(x[:, :, :520, :520], (0, 24, 0, 24))
        return self.head(self.decoder(self.encoder(self.stem(x)))).float()[:, :, :260, :260]

    def forward(self, x, return_log_probs=False, return_fine=False):
        z = self.fine_logits(x)
        if return_fine:
            return z
        p = log_mean_probabilities(z, 4)
        return p if return_log_probs else p.exp()


def query_log_probs(logits):
    return logits.log_softmax(1).repeat_interleave(2, -2).repeat_interleave(2, -1)


def supported_log_mean(logits, known):
    """Return cell log probabilities and nonempty-cell mask; empty cells use full means.

    Replacing empty masks before logsumexp prevents undefined all-minus-inf gradients.
    """
    q = query_log_probs(logits)
    b, c, _, _ = q.shape
    q = q.reshape(b, c, 65, 8, 65, 8).permute(0, 1, 2, 4, 3, 5).reshape(b, c, 65, 65, 64)
    m = known.reshape(b, 65, 8, 65, 8).permute(0, 1, 3, 2, 4).reshape(b, 65, 65, 64)
    n = m.sum(-1)
    safe = m | (n == 0)[..., None]
    result = torch.logsumexp(q.masked_fill(~safe[:, None], -torch.inf), -1) - safe.sum(-1).log()[:, None]
    return result, n > 0


def footprint_losses(logits, classes, native_ids):
    """Per-pass equal-footprint pooled NLL (F), query NLL (P), Jensen gap.

    IDs have pass-local scope. All repeated queries for one ID must agree in class.
    Stable segment logsumexp keeps gradients finite for logits differing by thousands.
    """
    q = query_log_probs(logits)
    pooled, individual = [], []
    for i in range(len(q)):
        valid = (classes[i] < 4) & (native_ids[i] >= 0)
        ids, inv, counts = torch.unique(native_ids[i][valid], return_inverse=True, return_counts=True)
        if not len(ids):
            raise ValueError('Pass has no matched native footprints')
        y = classes[i][valid].long()
        lp = q[i].permute(1, 2, 0)[valid].gather(1, y[:, None])[:, 0]
        maxes = torch.full((len(ids),), -torch.inf, device=q.device, dtype=q.dtype)
        maxes.scatter_reduce_(0, inv, lp.detach(), reduce='amax', include_self=True)
        totals = torch.zeros_like(maxes).scatter_add_(0, inv, (lp - maxes[inv]).exp())
        logpool = maxes + totals.log() - counts.log()
        meanlog = torch.zeros_like(maxes).scatter_add_(0, inv, lp) / counts
        pooled.append(-logpool.mean())
        individual.append(-meanlog.mean())
    f, p = torch.stack(pooled), torch.stack(individual)
    return f, p, p - f


def rotate_geometry(x, k, flip):
    """D4 transform with the same vector-component rotation as prior geometry trainer."""
    x = torch.rot90(x[:, :, :520, :520], k, (-2, -1)).clone()
    gx, gy = x[:, -2].clone(), x[:, -1].clone()
    if k == 1: x[:, -2], x[:, -1] = gy, -gx
    elif k == 2: x[:, -2], x[:, -1] = -gx, -gy
    elif k == 3: x[:, -2], x[:, -1] = -gy, gx
    if flip:
        x = x.flip(-1)
        x[:, -2] = -x[:, -2]
    return F.pad(x, (0, 8, 0, 8))


def organization_loss(observed_logp, targets, eligible):
    """Five fixed radial means, equal eligible-cell then ring/class(1,2) averaging."""
    coords = torch.arange(-32,33,device=targets.device,dtype=torch.float32)*16
    radius = torch.sqrt(coords[:,None]**2 + coords[None,:]**2)
    rings = torch.stack([(radius>=lo)&((radius<lo+100) if lo<400 else (radius<=500)) for lo in range(0,500,100)])
    w = eligible[:,None] * rings[None]
    count = w.sum((-1,-2))
    active = count>=10
    pred = torch.einsum('bchw,brhw->brc', observed_logp[:,1:3].exp(), w)/count.clamp_min(1)[...,None]
    truth = torch.einsum('bchw,brhw->brc', targets[:,1:3], w)/count.clamp_min(1)[...,None]
    return ((pred-truth).abs().mean(-1)*active).sum(-1)/active.sum(-1).clamp_min(1)


def objective(logits, targets, eligible, classes, native_ids, config):
    """Frozen six-config per-pass loss; all added terms have coefficient one."""
    full=log_mean_probabilities(logits,4)
    b0=(-(targets*full).sum(1)*eligible).sum((1,2))/eligible.sum((1,2))
    if config=='B0':return b0
    observed,_=supported_log_mean(logits,classes<4)
    s=(-(targets*observed).sum(1)*eligible).sum((1,2))/eligible.sum((1,2))
    if config=='S':return s
    if config=='L':return b0+organization_loss(observed,targets,eligible)
    f,p,_=footprint_losses(logits,classes,native_ids)
    if config=='P':return s+p
    if config=='F':return s+f
    if config=='O':return s+f+organization_loss(observed,targets,eligible)
    raise ValueError(config)
