"""Sample total dedicated GPU use during a long job, without reading credentials."""
import argparse,json,subprocess,time
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--log',required=True)
p.add_argument('--output',required=True)
p.add_argument('--max-seconds',type=int,default=10800)
a=p.parse_args()
start=time.time();samples=[]
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
while time.time()-start<a.max_seconds:
    value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits'],text=True).strip()
    used,total,util=[float(v.strip()) for v in value.splitlines()[0].split(',')]
    samples.append(dict(elapsed_seconds=round(time.time()-start,1),dedicated_used_mib=used,total_mib=total,utilization=util))
    if len(samples)%6==0:
        out.write_text(json.dumps(dict(sample_interval_seconds=5,peak_total_gpu_mib=max(s['dedicated_used_mib'] for s in samples),
            note='Total GPU use includes desktop and other processes; discrete samples may miss short peaks.',samples=samples)),encoding='utf-8')
    if Path(a.log).exists() and 'All requested SAM jobs completed' in Path(a.log).read_text(encoding='utf-8',errors='replace')[-1000:]:
        break
    time.sleep(5)
out.write_text(json.dumps(dict(sample_interval_seconds=5,peak_total_gpu_mib=max(s['dedicated_used_mib'] for s in samples),
    note='Total GPU use includes desktop and other processes; discrete samples may miss short peaks.',samples=samples)),encoding='utf-8')
