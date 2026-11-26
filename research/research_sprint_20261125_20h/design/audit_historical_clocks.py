"""Source/metadata provenance only; no raw or new-reference arrays are read."""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib

ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;BASE=ROOT/'research/problem_research_20261029'
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    bankpath=ROOT/'research/final_round_20261112/execution/bank_local/READY.json';bank=read(bankpath)['records']
    membershippath=BASE/'control/research_v6_10h/expanded_v1/formal87/MEMBERSHIP.json';membership=read(membershippath)
    original={r['pass_id'] for r in bank if r['group']=='original40'}
    reused={r['pass_id'] for r in membership['additional_training'] if r.get('allocation')=='prior_exposed_training'}
    newer={r['pass_id'] for r in membership['additional_training']+membership['external_features_only'] if r.get('allocation')!='prior_exposed_training'}
    catalogs=[('original_C20',BASE/'execution/sprint5h_v1/C_spectral_data_v1/processed_v1/COHORT_COMPLETE.json',original),
              ('original_sprint3h20',BASE/'execution/sprint3h_v2/independent_source_cohort_v1/sealed_reference/COHORT_ROOT_READY_v1.json',original),
              ('reused35',BASE/'execution/research_v3/independent_source_cohort_v1/sealed_reference/COHORT_ROOT_READY_v1.json',reused)]
    groups=[];seen=set()
    for name,path,allowed in catalogs:
        rows=[r for r in read(path)['passes'] if r['pass_id'] in allowed]
        assert rows
        for r in rows:
            assert r['pass_id'] not in seen;seen.add(r['pass_id'])
            assert [b['band'] for b in r['bands']]==[8,13,15]
            assert r['row_time_name']=='approximate_HSD_row_observation_UTC via line-table interpolation'
            assert r['candidate_cells']>=100 and r['retained_support_ratio']>=.8
        groups.append(dict(group=name,storms=len({r['ATCF_ID'] for r in rows}),passes=len(rows),bands=[8,13,15],source=str(path.relative_to(ROOT)),sha256=sha(path),pass_ids=[r['pass_id'] for r in rows],timing='All three original current-band approximate HSD row clocks within900s of matched DPR ScanTime; original label support preserved after later input expansion.'))
    path=BASE/'execution/research_v6_10h/READY_FINAL_STORMS.json';rows=[r for r in read(path)['rows'] if r['pass_id'] in newer]
    assert {r['pass_id'] for r in rows}==newer
    for r in rows:
        assert 'all4 current clocks within900s' in r['reference_rule'] and r['rows']>=100 and r['retained_support_ratio']>=.8
        assert r['pass_id'] not in seen;seen.add(r['pass_id'])
    groups.append(dict(group='v6_new12_plus_old20_now_training',storms=len({r['storm'] for r in rows}),passes=len(rows),bands=[8,10,13,15],source=str(path.relative_to(ROOT)),sha256=sha(path),pass_ids=[r['pass_id'] for r in rows],timing='All four current-band source-derived approximate pixel clocks within900s of matched DPR ScanTime.'))
    assert seen=={r['pass_id'] for r in bank} and len(seen)==177
    files=[ROOT/'research/final_round_20261112/execution/build_exposed_bank.py',BASE/'control/research_v6_10h/build_profile_queries.py',BASE/'control/research_v6_10h/build_reused_training.py',BASE/'control/research_v5_temporal/build_wv_temporal.py',BASE/'execution/sprint5h_v1/C_spectral_data_v1/process_inputs.py',BASE/'execution/sprint3h_v2/independent_source_cohort_v1/process_inputs.py',BASE/'execution/research_v3/independent_source_cohort_v1/process_inputs.py',BASE/'execution/research_v6_10h/acquire_pairs.py',ROOT/'research/research_sprint_20261125_20h/execution/source/acquire_pairs.py',ROOT/'research/research_sprint_20261125_20h/execution/source/original_band.py',ROOT/'research/research_sprint_20261125_20h/execution/build_teacher_features.py']
    out=dict(status='COMPLETE_SOURCE_AND_METADATA_CLOCK_PROVENANCE_AUDIT',UTC=datetime.now(timezone.utc).isoformat(),bank_ready_sha256=sha(bankpath),membership_sha256=sha(membershippath),groups=groups,source_code_hashes={str(p.relative_to(ROOT)):sha(p) for p in files},
             totals=dict(training_storms=107,training_passes=177,original_threeband_reference_storms=75,original_threeband_reference_passes=121,fourband_reference_storms=32,fourband_reference_passes=56),
             conclusion='All inherited training-label pipelines use a source-derived approximate current-row/pixel timing gate of900s for their original label-construction bands, not a nominal-only900s gate. They are not uniformly four-band:75storms/121passes are three-band labels,32storms/56passes are four-band labels.',
             preserved_targets='build_exposed_bank preserves original Y/NC support and checks class-fraction reproduction. Later B10/temporal input construction does not retroactively re-pair historical three-band labels.',
             timing_precision='HSD line-table UTC interpolation at fractional native image rows, including documented scan-boundary handling; these are source-derived approximate pixel observation times, not exact detector instants.',
             current_confirmation='Current four bands B08/B10/B13/B15 each within900s of matched DPR ScanTime; applies to retained current-frame queries. Past -20/-10minute frames have separate IR coverage/order QC and are not all required to lie within900s of DPR.',
             PMW_teacher='Separate matching operator: S1/S2 PMW vs nearest10minute nominal AHI epoch <=900s uniformly; teacher-D also S1/S2 vs matched DPR actual ScanTime <=180s. Do not confuse this nominal proxy with supervised-reference HSD rowtime gates.',
             limits='Existing source and retained metadata audit; no re-extraction or new raw/label reading. It establishes implemented provenance and bank preservation, not a fresh per-query timing remeasurement.',new_confirmation_labels_read=False,raw_reference_arrays_read=False)
    (HERE/'HISTORICAL_CLOCK_PROVENANCE.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in out.items() if k not in ['groups','source_code_hashes']},indent=2))

if __name__=='__main__':main()
