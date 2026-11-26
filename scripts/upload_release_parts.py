"""Serial, restartable uploads with remote verification after ambiguous failures."""
from pathlib import Path
import argparse, datetime, hashlib, json, subprocess, time

class Publisher:
    def __init__(self, repository, tag, release_id, attempts=6, log=None, runner=None, sleeper=None):
        self.repository, self.tag, self.release_id = repository, tag, str(release_id)
        self.attempts, self.log = attempts, log
        self.run = runner or subprocess.run
        self.sleep = sleeper or time.sleep

    def message(self, text):
        line=f'[{datetime.datetime.now().astimezone().isoformat(timespec="seconds")}] {text}'
        print(line, flush=True)
        if self.log:
            with self.log.open('a',encoding='utf8') as f:f.write(line+'\n')

    def api(self, endpoint, method='GET'):
        last=''
        for attempt in range(self.attempts):
            try:
                result=self.run(['gh','api',endpoint,'--method',method],capture_output=True,text=True,encoding='utf8',errors='replace',timeout=90)
                if result.returncode==0:return json.loads(result.stdout) if result.stdout.strip() else None
                last=result.stderr[-1000:]
            except subprocess.TimeoutExpired:last='GitHub API request timed out'
            if method=='DELETE':break  # Reinspect remote state before retrying a mutation.
            if attempt+1<self.attempts:
                self.message(f'API temporarily unavailable; retry {attempt+2}/{self.attempts}')
                self.sleep(min(2**(attempt+1),30))
        raise RuntimeError(last)

    def release(self):
        result=self.api(f'repos/{self.repository}/releases/{self.release_id}')
        if result.get('tag_name')!=self.tag:raise RuntimeError('Release tag mismatch')
        if not result.get('draft'):raise RuntimeError('Upload changes require the intended draft release')
        return result

    @staticmethod
    def matches(asset, part):
        return asset.get('state')=='uploaded' and asset.get('size')==part['bytes'] and asset.get('digest')=='sha256:'+part['sha256']

    def upload(self, part, path):
        for attempt in range(self.attempts):
            release=self.release()
            matches=[a for a in release['assets'] if a['name']==part['name']]
            if len(matches)>1:raise RuntimeError('Duplicate remote asset name')
            if matches:
                asset=matches[0]
                if self.matches(asset,part):
                    self.message('Verified; reuse '+part['name']);return
                if asset.get('state')=='starter':
                    self.message('Removing incomplete upload placeholder: '+part['name'])
                    self.api(f"repos/{self.repository}/releases/assets/{asset['id']}",method='DELETE')
                else:
                    raise RuntimeError('Existing completed asset differs or has no SHA-256; preserved: '+part['name'])
            self.message(f"Uploading {part['name']} ({part['bytes']/2**20:.1f} MiB), attempt {attempt+1}/{self.attempts}")
            try:
                # Inherit terminal streams so gh can display live transfer progress.
                result=self.run(['gh','release','upload',self.tag,str(path),'--repo',self.repository],timeout=900)
                code=result.returncode
            except subprocess.TimeoutExpired:code='timeout'
            # A lost response does not prove the upload failed; always inspect first.
            current=[a for a in self.release()['assets'] if a['name']==part['name']]
            if len(current)==1 and self.matches(current[0],part):
                self.message('Uploaded and SHA-256 verified: '+part['name']);return
            self.message(f'Upload not yet verified (exit {code}); completed parts remain intact')
            if attempt+1<self.attempts:self.sleep(min(2**(attempt+1),30))
        raise RuntimeError('Retry budget reached for '+part['name']+'; rerun to continue from verified parts')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--assets-dir',type=Path,required=True)
    p.add_argument('--release-id',required=True)
    p.add_argument('--attempts',type=int,default=6)
    args=p.parse_args()
    if not 1<=args.attempts<=20:raise ValueError('attempts must be 1..20')
    m=json.loads(args.manifest.read_text(encoding='utf8'))
    client=Publisher(m['repository'],m['tag'],args.release_id,args.attempts,args.assets_dir/'UPLOAD_PROGRESS.log')
    for index,part in enumerate(m['parts'],1):
        if Path(part['name']).name!=part['name']:raise ValueError('Unsafe part name')
        file=args.assets_dir/part['name']
        with file.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if file.stat().st_size!=part['bytes'] or digest!=part['sha256']:raise ValueError('Local part changed: '+part['name'])
        client.message(f'PART {index}/{len(m["parts"])}')
        client.upload(part,file)
    remote=client.release()
    for part in m['parts']:
        assets=[a for a in remote['assets'] if a['name']==part['name']]
        if len(assets)!=1 or not client.matches(assets[0],part):raise RuntimeError('Final remote check failed')
    client.message('ALL PARTS VERIFIED')

if __name__=='__main__':main()
