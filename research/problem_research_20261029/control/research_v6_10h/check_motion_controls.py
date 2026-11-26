import torch,numpy as np,json,datetime,hashlib
import train_multiscale as b
import expanded_data as data
from flow_augmentation import components
torch.set_num_threads(2);torch.manual_seed(2026110629);raw=torch.randn(1,46,520,520);original=b.pool_inputs(raw);errors=[]
for k in range(4):
 for flip in [False,True]:
  spatial=torch.rot90(raw,k,(-2,-1)).clone();pooled=torch.rot90(original,k,(-2,-1)).clone()
  if flip:spatial=spatial.flip(-1);pooled=pooled.flip(-1)
  for px,py in [(27,28),(37,38)]:
   x,y=spatial[:,px].clone(),spatial[:,py].clone()
   if k==1:spatial[:,px],spatial[:,py]=y,-x
   elif k==2:spatial[:,px],spatial[:,py]=-x,-y
   elif k==3:spatial[:,px],spatial[:,py]=-y,x
   if flip:spatial[:,px]=-spatial[:,px]
  expected=b.pool_inputs(spatial);actual=components(pooled,k,flip);torch.testing.assert_close(actual,expected,rtol=2e-5,atol=3e-6);errors.append(float((actual-expected).abs().max()))
with np.load(b.HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/passes'/next((b.HERE.parent/'research_v5_temporal/wv_temporal_inputs_v1/passes').glob('*.npz')).name) as z:x=z['motion'].copy()
eu=data.motion_control(x,'wv_eulerian_motion');rep=data.motion_control(x,'wv_repeat_motion');np.testing.assert_array_equal(eu[:20],x[:20]);np.testing.assert_array_equal(eu[[27,28,29,37,38,39]],x[[27,28,29,37,38,39]]);np.testing.assert_array_equal(rep[:4],rep[8:12]);np.testing.assert_array_equal(rep[4:8],rep[8:12]);assert (rep[[27,28,37,38,24,25,26,34,35,36,41,44]]==0).all();np.testing.assert_array_equal(rep[18:20],x[18:20])
b.save(b.HERE/'MOTION_CONTROLS_IMPLEMENTATION_CHECK.json',dict(status='PASS',D4_raw_vs_pooled_flow_max_abs_error=max(errors),input_controls='Same46channels; Eulerian keepsall20raw channels andsameflow/confidence; repeatcurrent copieshistory signals andmasks andhaszero flow/differences; coordinatesretained',fresh_external_labels_read=False))
b.save(b.HERE/'FLOW_VECTOR_REPAIR_AMENDMENT.json',dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),discovery='Original pooled motion augmentation spatially moved flow arrays but did not rotate vector components. All completed legacy outputs are retained.',repair='Separate context_motion_vector model rotates flow means, exchangesstdcomponents, and sign-swaps min/max; matchedEulerian/currentcontrols use same corrected transformation. Earlier context_motion remains a disclosedlegacybaseline, never silently overwritten.',compatibility='Defaultflow_vectors0 preserves previous training/inference behavior; existingPLANmissingdefaultzero is interpreted aszero. Only newly named correctvector model enablesfix. No newexternal labels accessed.',source_hashes={f:hashlib.sha256((b.HERE/f).read_bytes()).hexdigest() for f in ['expanded_data.py','train_multiscale.py','train_expanded.py','flow_augmentation.py','run_motion_confirmation_controls.py']},fresh_external_labels_read=False));print(max(errors),flush=True)
