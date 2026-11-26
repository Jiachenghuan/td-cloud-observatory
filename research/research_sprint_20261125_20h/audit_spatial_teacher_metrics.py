"""Independent descriptive metric replay of all five frozen spatial-teacher versions."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
import numpy as np
from replay_project import measures
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    path=HERE/'execution/teacher_spatial_probe/PSEUDO.npz';decision=read(HERE/'design/SPATIAL_EXPLORATION_DECISION.json')
    assert read(path.parent/'PSEUDO_LOCK.json')['file_sha256']==sha(path)
    with np.load(path) as z:data={k:z[k].copy() for k in z.files}
    with np.load(HERE/'execution/teacher/PSEUDO.npz') as z:
        for key in ['D','extension','feature_valid','teacher_target','storm','pass_id','class_order']:np.testing.assert_array_equal(data[key],z[key])
    mask=data['D'];ids=np.nonzero(mask)[0]
    coords=np.stack(np.meshgrid(np.arange(-32,33)*16,np.arange(-32,33)*16),-1)
    xy=np.broadcast_to(coords,(len(mask),65,65,2))[mask]
    y=np.moveaxis(data['teacher_target'],1,-1)[mask].astype(float);y/=y.sum(1,keepdims=True)
    mapping={'PMW_raw':'pmw_raw_prob','PMW_originalT':'pmw_originalT_prob','joint_raw':'joint_raw_prob','joint_originalT':'joint_originalT_prob','joint_newT':'prob'}
    results={}
    for label,key in mapping.items():
        prob=np.moveaxis(data[key],1,-1)[mask].astype(float);prob/=prob.sum(1,keepdims=True)
        values=measures(y,prob,data['storm'][ids],data['pass_id'][ids],xy)
        published=decision['probability_versions'][label]['metrics'];expected={r['storm']:np.array([r['radial_G'],r['cell_MSE'],r['soft_CE']]) for r in published['perstorm']}
        assert set(values)==set(expected)
        maximum=max(float(np.max(np.abs(values[s]-expected[s]))) for s in values);assert maximum<1e-12
        macro=np.mean(list(values.values()),axis=0)
        results[label]=dict(G=macro[0],MSE=macro[1],CE=macro[2],storms=len(values),maximum_perstorm_replay_difference=maximum)
    result=dict(status='PASS_INDEPENDENT_SPATIAL_TEACHER_METRIC_REPLAY',decision_sha256=sha(HERE/'design/SPATIAL_EXPLORATION_DECISION.json'),pseudo_sha256=sha(path),code_sha256=sha(Path(__file__)),independent_evaluator_sha256=sha(HERE/'replay_project.py'),results=results,new_confirmation_read=False,new_fit_or_selection=False,scope='Descriptive reuse of107trainingstorms. No additional statistical test, transfer guarantee or new student result.')
    output=HERE/'ROOT_SPATIAL_TEACHER_METRIC_REPLAY.json';assert not output.exists();output.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
