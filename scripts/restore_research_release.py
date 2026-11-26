"""Download, verify and restore the frozen research package using Python stdlib."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, json, os, shutil, subprocess, urllib.request, zipfile

REPO=Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST=REPO/'release/research-2026-11-26/assets.json'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(path,entry):
    if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
        raise ValueError('Size or SHA-256 mismatch: '+str(path))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument('--assets-dir',type=Path,help='Use already downloaded parts; no network access')
    parser.add_argument('--cache',type=Path,default=REPO/'.release-cache')
    parser.add_argument('--destination',type=Path,default=REPO/'reproduced_project')
    parser.add_argument('--use-gh',action='store_true',help='Download using an authenticated GitHub CLI; needed for private repositories')
    args=parser.parse_args();manifest=json.loads(args.manifest.read_text(encoding='utf8'))
    destination=args.destination.resolve()
    if destination.exists():raise FileExistsError('Choose a new destination: '+str(destination))
    cache=args.cache.resolve();cache.mkdir(parents=True,exist_ok=True)
    assets=args.assets_dir.resolve() if args.assets_dir else cache
    for entry in manifest['parts']:
        name=entry['name']
        if Path(name).name!=name:raise ValueError('Invalid asset basename')
        path=assets/name
        if not path.exists():
            if args.assets_dir:raise FileNotFoundError(path)
            print('DOWNLOADING',name,flush=True)
            if args.use_gh:
                subprocess.run(['gh','release','download',manifest['tag'],'--repo',manifest['repository'],'--pattern',name,'--dir',str(cache)],check=True)
            else:
                url=f"https://github.com/{manifest['repository']}/releases/download/{manifest['tag']}/{name}"
                temporary=path.with_suffix(path.suffix+'.partial')
                request=urllib.request.Request(url,headers={'User-Agent':'td-cloud-observatory-reproduction'})
                try:
                    with urllib.request.urlopen(request,timeout=120) as response, temporary.open('wb') as f:
                        shutil.copyfileobj(response,f,length=8*1024**2)
                except Exception as error:
                    raise RuntimeError('Download failed. For a private repository, authenticate gh and retry with --use-gh.') from error
                verify(temporary,entry);temporary.replace(path)
        verify(path,entry);print('VERIFIED',name,flush=True)
    archive=cache/manifest['archive']['name']
    if not archive.exists():
        temporary=archive.with_suffix('.assembling')
        with temporary.open('wb') as output:
            for entry in manifest['parts']:
                with (assets/entry['name']).open('rb') as source:shutil.copyfileobj(source,output,length=8*1024**2)
        verify(temporary,manifest['archive']);temporary.replace(archive)
    verify(archive,manifest['archive'])
    with zipfile.ZipFile(archive) as z:
        names=set()
        for entry in z.infolist():
            name=entry.filename;parts=PurePosixPath(name).parts
            if name in names or not parts or parts[0]!='Project' or '..' in parts or '\\' in name or ':' in name or name.startswith('/'):
                raise ValueError('Unsafe or duplicate archive path: '+name)
            if (entry.external_attr>>16)&0o170000==0o120000:raise ValueError('Archive symlinks are not supported')
            names.add(name)
        payload=z.read('Project/PROJECT_CONTENTS.json')
        if hashlib.sha256(payload).hexdigest()!=manifest['inventory_sha256']:raise ValueError('Inventory hash mismatch')
        inventory=json.loads(payload)
        expected={'Project/'+row['path'] for row in inventory['members']}|{'Project/PROJECT_CONTENTS.json'}
        if names!=expected:raise ValueError('Archive contents differ from inventory')
        destination.mkdir(parents=True)
        z.extractall(destination)
    project=destination/'Project'
    for i,entry in enumerate(inventory['members']):
        verify(project/entry['path'],entry)
        if i%1000==0:print('CHECKED',i+1,len(inventory['members']),flush=True)
    # Latest paper files accompany the immutable original research package.
    latest=REPO/'docs/research_20261126'
    if latest.is_dir():shutil.copytree(latest,project/'output/ieee_revision_20261126_v2')
    receipt=dict(status='PASS_RESTORED_RELEASE',archive_sha256=manifest['archive']['sha256'],
        inventory_sha256=manifest['inventory_sha256'],verified_members=len(inventory['members']),
        project=str(project),latest_paper_copied=latest.is_dir())
    (destination/'RESTORE_VERIFIED.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':main()
