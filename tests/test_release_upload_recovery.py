"""Network failure simulations; no real GitHub calls or credentials are used."""
import importlib.util, json, subprocess, unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('uploader',Path(__file__).resolve().parents[1]/'scripts/upload_release_parts.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
PART=dict(name='chunk001',bytes=64,sha256='a'*64)

class Remote:
    def __init__(self,mode):self.mode=mode;self.assets=[];self.uploads=0;self.deletes=0;self.read_failures=0
    def run(self,command,**kwargs):
        if command[:2]==['gh','api']:
            if command[-1]=='DELETE':self.deletes+=1;self.assets=[];return subprocess.CompletedProcess(command,0,'','')
            if self.read_failures:
                self.read_failures-=1;return subprocess.CompletedProcess(command,1,'','temporary network failure')
            return subprocess.CompletedProcess(command,0,json.dumps(dict(tag_name='test',draft=True,assets=self.assets)),'')
        self.uploads+=1
        if self.mode=='disconnect' and self.uploads==1:
            self.assets=[dict(id=1,name=PART['name'],size=0,state='starter')]
            return subprocess.CompletedProcess(command,1)
        self.assets=[dict(id=2,name=PART['name'],size=PART['bytes'],state='uploaded',digest='sha256:'+PART['sha256'])]
        if self.mode=='timeout_after_success':raise subprocess.TimeoutExpired(command,900)
        return subprocess.CompletedProcess(command,1 if self.mode=='lost_response' else 0)

class RecoveryTests(unittest.TestCase):
    def client(self,remote):return module.Publisher('owner/repo','test',1,attempts=3,runner=remote.run,sleeper=lambda _:None)
    def test_disconnect_removes_only_starter_then_retries(self):
        r=Remote('disconnect');self.client(r).upload(PART,Path('chunk'));self.assertEqual((r.uploads,r.deletes),(2,1))
    def test_lost_response_reuses_successful_upload(self):
        r=Remote('lost_response');c=self.client(r);c.upload(PART,Path('chunk'));c.upload(PART,Path('chunk'));self.assertEqual(r.uploads,1)
    def test_completed_conflicting_asset_is_preserved(self):
        r=Remote('ok');r.assets=[dict(id=3,name='chunk001',size=99,state='uploaded',digest='sha256:other')]
        with self.assertRaises(RuntimeError):self.client(r).upload(PART,Path('chunk'))
        self.assertEqual((r.uploads,r.deletes),(0,0))
    def test_read_recovers_without_uploading_twice(self):
        r=Remote('ok');r.read_failures=2;self.client(r).upload(PART,Path('chunk'));self.assertEqual(r.uploads,1)
    def test_timeout_after_server_success_is_verified(self):
        r=Remote('timeout_after_success');self.client(r).upload(PART,Path('chunk'));self.assertEqual((r.uploads,r.deletes),(1,0))

if __name__=='__main__':unittest.main()
