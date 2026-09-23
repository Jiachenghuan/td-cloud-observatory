"""Verify exported backbone changed only the authorized trainable blocks."""
import torch
from safetensors import safe_open
from .common import ROOT, read_json, save_json
from .features import local_model_hashes


def main():
    out=ROOT/'runs/finetune_dinov3/transformer_seed42'
    cfg=read_json(out/'config.json')
    assert local_model_hashes(cfg['source'])==cfg['source_hashes'],'Original pretrained files changed'
    rows=[]
    with safe_open(str(ROOT/cfg['source']/'model.safetensors'),framework='pt') as original, safe_open(str(out/'backbone/model.safetensors'),framework='pt') as tuned:
        assert set(original.keys())==set(tuned.keys())
        for key in original.keys():
            a=original.get_tensor(key);b=tuned.get_tensor(key)
            expected=key.startswith('norm.') or any(key.startswith(f'layer.{i}.') for i in range(12-cfg['last_blocks'],12))
            delta=float((a-b).abs().max())
            assert expected or torch.equal(a,b),key
            rows.append(dict(name=key,trainable=expected,changed=not torch.equal(a,b),max_abs_change=delta))
    changed=sum(r['changed'] for r in rows)
    assert changed>0
    save_json(out/'parameter_audit.json',dict(passed=True,original_files_unchanged=True,
        frozen_tensors_unchanged=all(not r['changed'] for r in rows if not r['trainable']),
        changed_tensor_count=changed,tensors=rows))
    print('Parameter audit passed, changed tensors:',changed,flush=True)


if __name__=='__main__':main()
