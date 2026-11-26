"""Preserve primary test; register motion-family scientific contrasts separately."""
from pathlib import Path
import json,datetime
import train_multiscale as b
import expanded_data as data
HERE=Path(__file__).resolve().parent

def main():
 assert not (HERE/'fresh_confirmation_v1/UNSEAL_RECEIPT.json').exists()
 main=HERE/'CONFIRMATION_LOCK.json';spec=json.loads(main.read_text());standard={'local144','context64','gprof_ce','HGB','CatBoost'};eligible=[n for n,r in spec['recipes'].items() if set(r['members'])<=standard]
 baseline=min(eligible,key=lambda n:(spec['recipes'][n]['development']['macro']['radial_G'],spec['recipes'][n]['development']['macro']['cell_MSE'],n));contrasts=[dict(name='motion_vs_eulerian',candidate='context_motion_vector',comparator='context_eulerian'),dict(name='motion_vs_repeated_current',candidate='context_motion_vector',comparator='context_repeat_current'),dict(name='motion_vs_strong_standard',candidate='context_motion_vector',comparator=baseline)]
 distributional=['aligned_coarse_none','aligned_coarse_learned','aligned_native_none','aligned_native_learned','aligned_coarse_pointmatched'];selected=min(distributional,key=lambda n:(spec['records'][n]['metrics']['macro']['radial_G'],spec['records'][n]['metrics']['macro']['cell_MSE'],n))
 contrasts.extend([dict(name='distributional_vs_strong_standard',candidate=selected,comparator=baseline),dict(name='fine_neighborhood_vs_pointmatched',candidate='aligned_coarse_none',comparator='aligned_coarse_pointmatched')])
 information=json.loads((HERE/'INFORMATION_ABLATION_SELECTION.json').read_text());assert information['selected_distributional']==selected
 contrasts.extend([dict(name='final_backbone_extra_WV_information',candidate=selected,comparator='distributional_noextra_wv'),dict(name='final_backbone_history_information',candidate=selected,comparator='distributional_current_repeat')])
 contrasts.extend([dict(name='raw_motion_vs_eulerian_backbone',candidate='aligned_coarse_motionraw',comparator='aligned_coarse_none'),dict(name='raw_motion_vs_strong_standard',candidate='aligned_coarse_motionraw',comparator=baseline)])
 b.save(HERE/'MOTION_SECONDARY_LOCK.json',dict(status='FROZEN_BEFORE_FRESH_LABELS',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary_lock_sha256=data.sha(main),contrasts=contrasts,standard_baseline_pool=sorted(standard),distributional_pool=distributional,selected_distributional=selected,baseline_selection='Best development single orfixed50/50 pair among sourced/standardbaselinepool. HGB andCatBoost retain allmotion-derived features. Excludes the task-specific family beingtested, not opticalflow information generally.',hypothesis='Do matchedmotion andarea-averaged fineprobability representations help beyond standardmodels? Doesfine neighborhood addvalue over parameterandMACmatched pointwise encoding? Do extraWVcontrast andhistory addvalue onthe finalselectedbackbone?',multiplicity='Nine secondaryG contrasts formone family; exactpairedstorm signpermutationtwo-sidedp, Holm adjusted across9. Primarycomparison remainsunchanged andreported even ifnegative.',effect_gate=spec['confirmatory_gate'],fresh_external_labels_read=False));print(baseline,selected,flush=True)

if __name__=='__main__':main()
