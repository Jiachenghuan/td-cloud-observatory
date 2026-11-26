"""Single engineering comparison of batch2/4; no model selection or saved checkpoint."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import json,time,shutil
import numpy as np
import torch
from shared_model import SharedGprof,objective,rotate_geometry
from smoke_run import load_fixed_passes,HERE

def main():
    assert shutil.disk_usage('C:/').free>=50*2**30 and shutil.disk_usage('F:/').free>=15*2**30
    arrays,records,_=load_fixed_passes();cpu=[a.cpu() for a in arrays];del arrays
    results=[]
    for batch in [2,4]:
        torch.cuda.empty_cache();torch.manual_seed(2026111202);net=SharedGprof().cuda();opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.001)
        torch.cuda.reset_peak_memory_stats();times=[]
        try:
            for step in range(16):
                torch.cuda.synchronize();start=time.perf_counter()
                x,y,m,c,n=[a[:batch].to('cuda') for a in cpu]
                k=step%4;flip=bool(step%2);x=rotate_geometry(x.float(),k,flip)
                y,m,c,n=[torch.rot90(a,k,(-2,-1)) for a in [y,m,c,n]]
                if flip:y,m,c,n=[a.flip(-1) for a in [y,m,c,n]]
                with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x,return_fine=True)
                loss=objective(z,y,m,c,n,'O').mean();opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),5);assert torch.isfinite(gn);opt.step()
                torch.cuda.synchronize();times.append(time.perf_counter()-start)
            net.eval();torch.cuda.synchronize();start=time.perf_counter()
            with torch.no_grad():
                for k in range(4):
                    for flip in [False,True]:
                        xx=rotate_geometry(cpu[0][:batch].to('cuda').float(),k,flip)
                        with torch.autocast('cuda',dtype=torch.bfloat16):pp=net(xx)
            torch.cuda.synchronize();tta=time.perf_counter()-start
            result=dict(batch=batch,status='PASS',warm_seconds_per_step=float(np.mean(times[4:])),warm_seconds_per_pass=float(np.mean(times[4:])/batch),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),tta8_seconds_per_pass=tta/batch,includes_cpu_gpu_copy_geometry_augmentation_and_O_loss=True,steps=16,all_gradient_norms_finite=True)
        except torch.cuda.OutOfMemoryError as e:result=dict(batch=batch,status='OOM',error=str(e))
        results.append(result);print(json.dumps(result),flush=True)
        del net,opt
        for key in ['x','y','m','c','n','z','loss','gn','xx','pp']:
            if key in locals():pass
    good=[r for r in results if r['status']=='PASS'];selected=min(good,key=lambda r:r['warm_seconds_per_pass'])['batch']
    report=dict(status='COMPLETE',results=results,fastest_batch=selected,engineering_only=True,formal_training_started=False)
    (HERE/'BATCH_BENCHMARK.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':main()
