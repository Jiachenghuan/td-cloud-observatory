"""Independent metadata-only audit before fresh reference unsealing."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / 'execution/source'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    manifest_path = SOURCE / 'FINAL_MANIFEST.json'
    manifest = read(manifest_path)
    assert manifest['data_state'] == 'COMPLETE'
    plan = read(SOURCE / 'PLAN.json')
    prior = read(SOURCE / 'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json')
    old_orbits = set(map(int, prior['GPM_orbits']))
    old_objects = set(prior['HSD_object_basenames'])
    bank_path = ROOT / 'research/final_round_20261112/execution/bank_local/READY.json'
    development_path = HERE / 'execution/development_bank/READY.json'
    training_storms = {record['storm'] for record in read(bank_path)['records']}
    development_storms = {record['storm'] for record in read(development_path)['records']}
    excluded = set(plan['excluded_storms']) | set(plan['excluded_this_round'])
    rows = manifest['rows']
    members = {row['storm'] for row in rows}
    assert 0 < len(members) <= 40 and len(training_storms) == 107 and len(development_storms) == 20
    assert not (members & training_storms or members & development_storms or members & excluded)
    order = [row['ATCF_ID'] for row in plan['candidates']]
    assert len(order) == len(set(order)) == 44
    assert members <= set(order)
    ready_order = list(dict.fromkeys(row['storm'] for row in rows))
    assert ready_order == sorted(members, key=order.index)
    assert manifest['source_plan_sha256'] == sha(SOURCE / 'PLAN.json')
    candidate_accounting=[]
    for sid in order:
        path=SOURCE/'storm_results'/(sid+'.json')
        if path.exists():
            receipt=read(path)
            assert receipt['storm']==sid and receipt['status'] in ['READY','NO_ELIGIBLE_SOURCE']
            assert (receipt['status']=='READY')==(sid in members)
            assert {r['pass_id'] for r in receipt['passes']}=={r['pass_id'] for r in rows if r['storm']==sid}
            candidate_accounting.append(dict(storm=sid,status=receipt['status'],passes=len(receipt['passes']),issues=len(receipt.get('issues',[])),receipt_sha256=sha(path)))
        else:candidate_accounting.append(dict(storm=sid,status='NOT_REACHED'))
    last_ready=max(order.index(sid) for sid in members)
    assert all(r['status']!='NOT_REACHED' for r in candidate_accounting[:last_ready+1]),'Skipped earlier candidate without terminal receipt'
    if len(members)==40:
        stop_reason='TARGET_40_REACHED'
        assert all(r['status']=='NOT_REACHED' for r in candidate_accounting[last_ready+1:])
    elif all(r['status']!='NOT_REACHED' for r in candidate_accounting):stop_reason='ALL_44_CANDIDATES_EXHAUSTED'
    else:
        stopped=read(SOURCE/'STOPPED.json')
        assert stopped['status']=='RESOURCE_OR_DEADLINE_STOP'
        stop_reason='RETAINED_EXPLICIT_STOP: '+stopped['reason']
    assert len({row['pass_id'] for row in rows}) == len(rows)
    orbit_owner, object_owner, receipts = {}, {}, []
    by_storm = {}
    for row in rows:
        orbit, storm = int(row['orbit']), row['storm']
        assert orbit not in old_orbits and orbit not in orbit_owner
        orbit_owner[orbit] = storm
        by_storm.setdefault(storm, []).append(row['overpass_epoch'])
        assert row['metadata']['eligible_metadata'] and 10 <= row['metadata']['wind_kt'] <= 45
        assert row['metadata']['development_level'] in ['TD','TS']
        assert row['input_sealed_before_label_read'] and not row['class_statistics_disclosed']
        path = SOURCE / row['source_receipt']
        source = read(path)
        assert source['pass_id'] == row['pass_id'] and source['storm'] == storm
        assert source['all_histories_strictly_past']
        assert source['label_datasets_read'] in (False, 0, [])
        frames = {frame['offset_minutes']: frame for frame in source['observations']}
        assert set(frames) == {-20, -10, 0}
        epochs = {offset: datetime.fromisoformat(frame['nominal_UTC']).timestamp() for offset, frame in frames.items()}
        assert abs(epochs[0] - row['overpass_epoch']) <= 300.001
        for offset, frame in frames.items():
            assert abs(epochs[offset] - epochs[0] - offset * 60) < .001
            for obj in frame['objects']:
                name = obj['key'].replace('\\', '/').split('/')[-1]
                assert name not in old_objects
                assert name not in object_owner or object_owner[name] == storm
                object_owner[name] = storm
        receipts.append(dict(pass_id=row['pass_id'], source_receipt_sha256=sha(path)))
    for storm, epochs in by_storm.items():
        assert 1 <= len(epochs) <= 2
        if len(epochs) == 2:
            assert abs(epochs[1] - epochs[0]) >= 21600
    result = dict(
        status='PASS_INDEPENDENT_JSON_ONLY_SOURCE_AND_MEMBERSHIP_AUDIT',
        UTC=datetime.now(timezone.utc).isoformat(), storms=len(members), passes=len(rows),
        eligible_cells_attested=sum(row['rows'] for row in rows),
        distinct_new_orbits=len(orbit_owner), distinct_new_HSD_objects=len(object_owner),
        excluded_storms=len(excluded), training_storms=len(training_storms), exposed_development_storms=len(development_storms),
        prior_orbits=len(old_orbits), prior_HSD_objects=len(old_objects),
        target_storms=40, below20_storms=len(members) < 20,
        stop_reason=stop_reason,candidate_accounting=candidate_accounting,
        candidate_status_counts=dict(Counter(r['status'] for r in candidate_accounting)),
        selected_overpass_wind_kt_min=min(row['metadata']['wind_kt'] for row in rows),
        selected_overpass_wind_kt_max=max(row['metadata']['wind_kt'] for row in rows),
        selected_overpass_development_levels=dict(Counter(row['metadata']['development_level'] for row in rows)),
        selected_overpass_year_counts=dict(Counter(datetime.fromtimestamp(row['overpass_epoch'],timezone.utc).year for row in rows)),
        source_manifest_sha256=sha(manifest_path), candidate_plan_sha256=sha(SOURCE / 'PLAN.json'),
        training_ready_sha256=sha(bank_path), development_ready_sha256=sha(development_path),
        source_receipts=receipts, audit_code_sha256=sha(Path(__file__)),
        raw_or_label_payloads_opened=False, target_payload_hashes_independently_recomputed=False,
        nominal_time_note='Nearest600s nominal-frame proxy; this check does not inspect pixel or radar ScanTime.',
        remaining_integrity_check='Verify sealed producer target hashes before the separately authorized one-time reference decode.'
    )
    (HERE / 'ROOT_CONFIRMATION_METADATA_AUDIT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: result[key] for key in ['status', 'storms', 'passes', 'distinct_new_orbits', 'distinct_new_HSD_objects', 'raw_or_label_payloads_opened']}, indent=2))


if __name__ == '__main__':
    main()
