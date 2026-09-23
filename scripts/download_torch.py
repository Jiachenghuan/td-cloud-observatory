"""Range-download the official CUDA wheel, verifying the hash in the official index."""
import concurrent.futures
import hashlib
import html
import re
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
NAME='torch-2.10.0+cu128-cp311-cp311-win_amd64.whl'
URL='https://download.pytorch.org/whl/cu128/'+NAME.replace('+','%2B')
SIZE=2867372330
CHUNK=16*1024*1024


def main():
    out=ROOT/'weights/packages';out.mkdir(parents=True,exist_ok=True)
    page=urllib.request.urlopen('https://download.pytorch.org/whl/cu128/torch/',timeout=30).read().decode()
    link=next(html.unescape(h) for h in re.findall(r'href="([^"]+)"',page) if NAME.replace('+','%2B') in h)
    expected=link.split('#sha256=')[1]
    wheel=out/NAME
    if wheel.exists() and hashlib.file_digest(wheel.open('rb'),'sha256').hexdigest()==expected:
        print('Verified existing wheel',flush=True);return
    parts=out/'torch_parts';parts.mkdir(exist_ok=True)
    def fetch(i):
        start=i*CHUNK;end=min(SIZE,start+CHUNK)-1;p=parts/f'{i:04d}.part'
        if p.exists() and p.stat().st_size==end-start+1:return i
        for attempt in range(5):
            try:
                req=urllib.request.Request(URL+f'?chunk={i}',headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=60) as r:
                    assert r.status==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{SIZE}'
                    data=r.read()
                assert len(data)==end-start+1
                p.write_bytes(data);return i
            except Exception:
                if attempt==4:raise
                time.sleep(1+attempt)
    n=(SIZE+CHUNK-1)//CHUNK;start_time=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for done,_ in enumerate(concurrent.futures.as_completed([pool.submit(fetch,i) for i in range(n)]),1):
            if done%10==0 or done==n:print(f'{done}/{n} chunks; {time.time()-start_time:.1f}s',flush=True)
    with wheel.open('wb') as f:
        for i in range(n):
            f.write((parts/f'{i:04d}.part').read_bytes())
    with wheel.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert actual==expected,(actual,expected)
    print('SHA256 verified:',actual,flush=True)
    # Delete only exact chunk filenames created here after verifying final wheel.
    for i in range(n):(parts/f'{i:04d}.part').unlink()
    parts.rmdir()


if __name__=='__main__':main()
