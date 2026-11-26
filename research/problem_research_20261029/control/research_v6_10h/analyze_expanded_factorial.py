"""Common-checkpoint supervision/alignment attribution using completed OOF results."""
from pathlib import Path
import json,hashlib,numpy as np
HERE=Path(__file__).resolve().parent;MODELS=HERE/'expanded_v1/formal87/models'
NAMES={'C0':'aligned_coarse_none','Ch':'aligned_coarse_learned','N0':'aligned_native_none','Nh':'aligned_native_learned'}

def main():
 records={};hashes={};rng=np.random.default_rng(2026110628)
 for cell,name in NAMES.items():
  path=MODELS/name/'RESULT.json';records[cell]={r['key']:r for r in json.loads(path.read_text())['results']};hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
 rows={}
 for setting in ['40','40_tta','80','80_tta','160','160_tta']:
  metrics={}
  for metric in ['radial_G','cell_MSE']:
   maps={cell:{r['storm']:r[metric] for r in v[setting]['perstorm']} for cell,v in records.items()};ss=sorted(maps['C0']);assert len(ss)==40 and all(sorted(v)==ss for v in maps.values());arrays={cell:np.array([v[s] for s in ss]) for cell,v in maps.items()};ix=rng.integers(0,40,(20000,40));contrasts={}
   for label,delta in {'native_without_alignment':arrays['N0']-arrays['C0'],'alignment_without_native':arrays['Ch']-arrays['C0'],'joint_vs_coarse_none':arrays['Nh']-arrays['C0'],'alignment_gain_interaction':(arrays['N0']-arrays['Nh'])-(arrays['C0']-arrays['Ch'])}.items():
    contrasts[label]=dict(mean=float(delta.mean()),CI95=np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist())
   metrics[metric]=dict(cells={k:float(v.mean()) for k,v in arrays.items()},contrasts=contrasts)
  rows[setting]=metrics
 result=dict(status='COMPLETE_EXPANDED_COMMON_CHECKPOINT_FACTORIAL',source_result_sha256=hashes,levels=NAMES,validation_storms=40,training_storms_per_fold=79,results=rows,interpretation='Exploratory OOF attribution. Within each row both epochs and TTA setting are identical. First3contrasts are error differences; negative favors addedmechanism. Interaction=(N0-Nh)-(C0-Ch); positive indicates a larger alignmentgain undernative supervision, but doesnot itself establish thatjoint beatsC0. No new fresh-data hypothesis or selection.')
 (HERE/'EXPANDED_FACTORIAL_INTERACTIONS.json').write_text(json.dumps(result,indent=2),encoding='utf8');return result

if __name__=='__main__':print(json.dumps(main()))
