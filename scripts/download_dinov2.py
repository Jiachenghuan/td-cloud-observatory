"""Download an immutable official DINOv2 snapshot and verify model SHA256."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    repo='facebook/dinov2-small'
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}?blobs=true',timeout=30) as r:meta=json.load(r)
    commit=meta['sha'];out=ROOT/'weights/dinov2-small';out.mkdir(parents=True,exist_ok=True)
    expected=next(f['lfs']['sha256'] for f in meta['siblings'] if f['rfilename']=='model.safetensors')
    for name in ['config.json','model.safetensors']:
        path=out/name
        if name=='model.safetensors' and path.exists():
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==expected:continue
        with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{commit}/{name}',timeout=90) as r,path.open('wb') as f:
            while block:=r.read(1024*1024):f.write(block)
        print('Downloaded',name,flush=True)
    with (out/'model.safetensors').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    (out/'provenance.json').write_text(json.dumps(dict(repo=repo,commit=commit,sha256=expected),indent=2),encoding='utf-8')
    print('Verified official DINOv2-S snapshot',commit,flush=True)


if __name__=='__main__':main()
