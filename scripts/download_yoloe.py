"""Download official YOLOE assets and verify GitHub release digests."""
import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    with urllib.request.urlopen('https://api.github.com/repos/ultralytics/assets/releases/tags/v8.4.0',timeout=30) as f:
        release=json.load(f)
    names=('yoloe-26s-seg.pt','mobileclip2_b.ts')
    assets=[a for a in release['assets'] if a['name'] in names]
    assert len(assets)==len(names)
    out=ROOT/'weights/yoloe';out.mkdir(parents=True,exist_ok=True)
    def fetch(a):
        path=out/a['name'];expected=a['digest'].removeprefix('sha256:')
        if path.exists():
            with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual==expected:return
            raise ValueError(f'Existing asset has wrong digest: {path}')
        temp=path.with_suffix(path.suffix+'.part')
        with urllib.request.urlopen(a['browser_download_url'],timeout=90) as r,temp.open('wb') as f:
            while block:=r.read(1024*1024):f.write(block)
        with temp.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        assert actual==expected
        temp.replace(path);print('Verified',path.name,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fetch,assets))
    (out/'provenance.json').write_text(json.dumps({a['name']:dict(url=a['browser_download_url'],sha256=a['digest'],size=a['size']) for a in assets},indent=2),encoding='utf-8')


if __name__=='__main__':main()
