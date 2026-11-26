"""CPU only, fit-scene only shape and zero-head replay; no optimization or GPU access."""
import os,sys,time,json,hashlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2');sys.dont_write_bytecode=True
import numpy as np,torch
from spatial_teacher_model import SpatialResidual,base_mlp
torch.set_num_threads(2)
HERE=Path(__file__).resolve().parent;ROOT=Path.cwd();OUT=HERE/'teacher_spatial_probe';OUT.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    protocol=HERE.parent/'design/SPATIAL_RESIDUAL_TEACHER_PROTOCOL.json';assert sha(protocol)=='92654f2ea3f24a0601b84d7c07f7b537c9f62e0a70faebd1f38809c2b4202d94'
    part=json.loads((HERE/'teacher/TEACHER_fold0.json').read_text());basefile=HERE/'teacher/TEACHER_fold0.pt';checkpoint=torch.load(basefile,map_location='cpu',weights_only=False)
    with np.load(HERE/'teacher/FEATURES.npz') as z:
        i=next(i for i,s in enumerate(z['storm']) if s in part['fit_storms']);features=z['features'][i].reshape(4225,28).copy();valid=z['feature_valid'][i].copy();sid=str(z['storm'][i]);pid=str(z['pass_id'][i])
    X=np.load(ROOT/'research/final_round_20261112/execution/bank_local/X.npy',mmap_mode='r');x=torch.from_numpy(np.array(X[i:i+1],dtype=np.float32))
    torch.manual_seed(2026112521);residual=SpatialResidual().eval();base=base_mlp().eval();base.load_state_dict(checkpoint['model']);base.requires_grad_(False);t=time.perf_counter()
    with torch.no_grad():
        delta=residual(x);logits=base(torch.from_numpy(((features-checkpoint['mean'])/checkpoint['std']).astype(np.float32))).T.reshape(1,4,65,65);joint=logits+delta
        assert delta.shape==(1,4,65,65);assert torch.isfinite(delta).all();assert torch.count_nonzero(delta)==0;assert torch.equal(logits,joint)
        raw=float((logits.softmax(1)-joint.softmax(1)).abs().max());cal=float(((logits/checkpoint['temperature']).softmax(1)-(joint/checkpoint['temperature']).softmax(1)).abs().max());assert raw<=2e-6 and cal<=2e-6
    result=dict(status='PASS_CPU_FIT_SCENE_ZERO_RESIDUAL',protocol_sha256=sha(protocol),model_code_sha256=sha(HERE/'spatial_teacher_model.py'),check_code_sha256=sha(Path(__file__)),parameters=sum(p.numel() for p in residual.parameters()),input_shape=list(x.shape),output_shape=list(delta.shape),scene_index=i,storm=sid,pass_id=pid,scene_is_fold0_fit=True,base_checkpoint_sha256=sha(basefile),base_logits_bitwise_equal_at_zero=True,raw_probability_max_abs=raw,original_temperature_probability_max_abs=cal,CPU_forward_seconds=time.perf_counter()-t,convolutional_path_receptive_field_pixels=118,global_dependence=True,optimizer_steps=0,GPU_used=False,new_confirmation_labels_read=False)
    (OUT/'CPU_ENGINEERING_CHECK.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
