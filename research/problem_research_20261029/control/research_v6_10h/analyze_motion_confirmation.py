from pathlib import Path
import json,numpy as np
import train_multiscale as b
import expanded_data as data
from evaluate_fresh import compare
HERE=Path(__file__).resolve().parent

def sign_p(delta):
 n=len(delta);assert n<=22;observed=abs(delta.sum());extreme=0;total=2**n
 for start in range(0,total,16384):
  codes=np.arange(start,min(start+16384,total),dtype=np.uint32);signs=((codes[:,None]>>np.arange(n,dtype=np.uint32))&1).astype(np.float64)*2-1;sums=signs@delta;extreme+=int((abs(sums)>=observed-1e-12).sum())
 return extreme/total

def main():
 path=HERE/'MOTION_SECONDARY_LOCK.json';lock=json.loads(path.read_text());fresh=json.loads((HERE/'fresh_confirmation_v1/RESULT.json').read_text());assert lock['primary_lock_sha256']==fresh['lock_sha256'];rows=[]
 for r in lock['contrasts']:
  aa=fresh['evaluations'][r['candidate']];cc=fresh['evaluations'][r['comparator']];result=compare(aa,cc);a={v['storm']:v['radial_G'] for v in aa['composition']['perstorm']};c={v['storm']:v['radial_G'] for v in cc['composition']['perstorm']};delta=np.array([a[s]-c[s] for s in sorted(a)]);rows.append(dict(**r,comparison=result,paired_sign_permutation_p=sign_p(delta)))
 order=np.argsort([r['paired_sign_permutation_p'] for r in rows]);previous=0
 for rank,i in enumerate(order):
  q=rows[i];previous=max(previous,min(1.,(len(rows)-rank)*q['paired_sign_permutation_p']));q['Holm_adjusted_p']=previous;g=q['comparison']['radial_G'];m=q['comparison']['cell_MSE'];t=lock['effect_gate'];gate=dict(relative_G=g['relative_reduction']>=t['relative_G_reduction_at_least'],absolute_G=-g['difference']>=t['absolute_G_reduction_at_least'],MSE=m['candidate']<=t['MSE_ratio_at_most']*m['comparator'],CI=g['CI95'][1]<0,Holm_p=previous<.05);gate['all']=all(gate.values());q['gate']=gate
 b.save(HERE/'fresh_confirmation_v1/MOTION_SECONDARY_RESULT.json',dict(status='COMPLETE_PREREGISTERED_SECONDARY_FAMILY',lock_sha256=data.sha(path),contrasts=rows,primary_result_replaced=False,interpretation='Development-motivated, preregistered before20freshstorm labels. Strong effects require both magnitude and Holmcorrected statistical evidence. Motionfeatures/opticalflow alone are not claimed novel.'));print(json.dumps(rows),flush=True)

if __name__=='__main__':main()
