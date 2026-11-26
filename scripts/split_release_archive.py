"""Rechunk the exact verified archive without changing any research content."""
from pathlib import Path
import argparse, hashlib, json

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--assets-dir',type=Path,required=True)
    p.add_argument('--chunk-mib',type=int,default=64)
    a=p.parse_args()
    if not 1<=a.chunk_mib<=256:raise ValueError('chunk-mib must be 1..256')
    m=json.loads(a.manifest.read_text(encoding='utf8'))
    if a.archive.stat().st_size!=m['archive']['bytes'] or sha(a.archive)!=m['archive']['sha256']:raise ValueError('Archive differs from frozen release')
    a.assets_dir.mkdir(parents=True,exist_ok=True)
    backup=a.assets_dir/f'assets_before_{a.chunk_mib}m.json'
    if not backup.exists():backup.write_bytes(a.manifest.read_bytes())
    parts=[]
    with a.archive.open('rb') as source:
        index=1
        while data:=source.read(a.chunk_mib*1024**2):
            name=f'research-project-{a.chunk_mib}m.zip.part{index:03d}'
            path=a.assets_dir/name;digest=hashlib.sha256(data).hexdigest()
            if path.exists():
                if path.stat().st_size!=len(data) or sha(path)!=digest:raise ValueError('Existing chunk differs: '+name)
            else:
                temporary=path.with_suffix(path.suffix+'.partial');temporary.write_bytes(data);temporary.replace(path)
            parts.append(dict(name=name,bytes=len(data),sha256=digest));index+=1
    combined=hashlib.sha256();size=0
    for part in parts:
        file=a.assets_dir/part['name'];single=hashlib.sha256()
        with file.open('rb') as f:
            while block:=f.read(8*1024**2):combined.update(block);single.update(block);size+=len(block)
        if single.hexdigest()!=part['sha256']:raise ValueError('Written chunk mismatch')
    if combined.hexdigest()!=m['archive']['sha256'] or size!=m['archive']['bytes']:raise ValueError('Recombined archive mismatch')
    m['parts']=parts;m['chunk_mib']=a.chunk_mib
    a.manifest.write_text(json.dumps(m,indent=2)+'\n',encoding='utf8')
    (a.assets_dir/'assets.json').write_bytes(a.manifest.read_bytes())
    report=dict(status='PASS',parts=len(parts),max_chunk_bytes=max(x['bytes'] for x in parts),combined_bytes=size,
                combined_sha256=combined.hexdigest(),unchanged_original_archive=True)
    (a.assets_dir/'CHUNK_VALIDATION.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
