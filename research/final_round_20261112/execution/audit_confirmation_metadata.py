"""Final cohort audit: JSON metadata and file existence only, never target payloads."""
import hashlib
import json
import math
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'source'


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    manifest_path = SRC / 'FINAL_MANIFEST.json'
    manifest = read(manifest_path)
    plan = read(SRC / 'PLAN.json')
    frozen = read(ROOT / 'NEW_CONFIRMATION_CANDIDATES.json')
    assert sha(ROOT / 'NEW_CONFIRMATION_CANDIDATES.json') == '5e2093deaa7d2e8ce56e152ee217248a204b03bb7fe23d15074624879fb6effe'
    assert plan['candidates'] == frozen['candidates']
    assert plan['excluded_storms'] == frozen['excluded_storms']
    assert manifest['source_plan_sha256'] == sha(SRC / 'PLAN.json')
    assert manifest['data_state'] == 'COMPLETE'
    assert plan['maximum_total_full_DPR_admissions'] == 24
    assert plan['target_total_ready_storms'] == 20
    admissions = read(SRC / 'DPR_STORM_ADMISSIONS.json')['storms']
    assert len(admissions) == manifest['full_DPR_admitted_storms'] <= 24
    prior = read(SRC / 'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json')
    prior_orbits = set(prior['GPM_orbits'])
    prior_objects = set(prior['HSD_object_basenames'])
    touched = read(SRC / 'TOUCHED_SOURCE_EXCLUSIONS.json')
    assert not prior_orbits.intersection(map(int, touched['orbits']))
    assert not prior_objects.intersection(touched['HSD_objects'])
    exposed = {x['storm'] for x in read(ROOT / 'bank_local/READY.json')['records']}
    candidate_order = [x['ATCF_ID'] for x in frozen['candidates']]
    groups = defaultdict(list)
    orbits, objects, timing = {}, {}, []
    for row in manifest['rows']:
        storm, pid = row['storm'], row['pass_id']
        assert storm in candidate_order and storm not in frozen['excluded_storms'] and storm not in exposed
        assert storm in admissions
        assert row['allocation'] == 'sealed_external_test'
        assert row['class_statistics_disclosed'] is False
        assert row['input_sealed_before_label_read'] is True
        assert row['rows'] >= 100 and row['retained_support_ratio'] >= .8
        m = row['metadata']
        assert 10 <= m['wind_kt'] <= 45 and m['development_level'] in ('TD', 'TS')
        assert m['radar_availability'] == m['IR_availability'] == 1
        assert all(math.isfinite(x) for x in m['center_overpass_latlon'])
        receipt_path = SRC / row['source_receipt']
        receipt = read(receipt_path)
        assert receipt['pass_id'] == pid and receipt['storm'] == storm
        assert receipt['status'] == 'IR_INPUT_SEALED_BEFORE_LABEL_ACCESS'
        assert receipt['label_datasets_read'] is False
        assert receipt['all_histories_strictly_past'] is True
        assert min(receipt['IR_valid_fraction']) >= .95
        obs = receipt['observations']
        assert [x['offset_minutes'] for x in obs] == [-20, -10, 0]
        assert row['source_nominal_UTC'] == [x['nominal_UTC'] for x in obs]
        orbit = row['orbit']
        assert orbit not in prior_orbits and orbits.get(orbit, storm) == storm
        orbits[orbit] = storm
        for observation in obs:
            bands = {x['key'].split('_B')[1][:2] for x in observation['objects']}
            assert bands == {'08', '10', '13', '15'}
            for obj in observation['objects']:
                basename = Path(obj['key']).name
                assert basename not in prior_objects and objects.get(basename, storm) == storm
                objects[basename] = storm
        for key in ['input_file', 'sealed_label_file', 'raw_reference_file']:
            assert (SRC / row[key]).is_file()
        assert (SRC / receipt['file']).is_file()
        nominal = next(x['nominal_UTC'] for x in obs if x['offset_minutes'] == 0)
        epoch = row['overpass_epoch']
        assert epoch == m['overpass_epoch']
        pass_receipt_path = SRC / 'passes' / (pid + '.json')
        assert read(pass_receipt_path)['overpass_epoch'] == epoch
        timing.append(dict(pass_id=pid, storm=storm, overpass_epoch=epoch,
            overpass_metadata_UTC=datetime.fromtimestamp(epoch, timezone.utc).isoformat(),
            ahi_current_nominal_UTC=nominal,
            absolute_nominal_time_difference_seconds=abs(datetime.fromisoformat(nominal).timestamp()-epoch),
            overpass_source_path=str(manifest_path.resolve()), overpass_source_field=f"rows[pass_id={pid}].overpass_epoch",
            pass_receipt_file=str(pass_receipt_path.resolve()), pass_receipt_sha256=sha(pass_receipt_path),
            source_receipt_file=str(receipt_path.resolve()), source_receipt_sha256=sha(receipt_path),
            ahi_source_field='observations[offset_minutes==0].nominal_UTC'))
        groups[storm].append(epoch)
    assert len(groups) == manifest['storms'] == 20
    assert len(timing) == manifest['passes'] == len({r['pass_id'] for r in timing})
    order = list(groups)
    assert order == sorted(order, key=candidate_order.index)
    for times in groups.values():
        assert len(times) <= 2
        assert len(times) < 2 or abs(times[1]-times[0]) >= 21600
    now = datetime.now(timezone.utc).isoformat()
    manifest_sha = sha(manifest_path)
    save('CONFIRMATION_TIMING_METADATA.json', dict(status='METADATA_ONLY_NO_REFERENCE_PAYLOAD_READ',
        UTC=now, target_labels_read=False, source_manifest_file=str(manifest_path.resolve()), source_manifest_sha256=manifest_sha,
        semantics='overpass_epoch is TCPRIMED overpass_metadata/time as copied into pass metadata; AHI time is the nominal frame time nearest 600 seconds. This is not a per-pixel observation/GMI ScanTime lag.',
        missing_policy='Missing source times must be recorded as missing; none imputed.', records=timing))
    save('CONFIRMATION_COHORT_METADATA_AUDIT.json', dict(status='PASS', UTC=now,
        source_manifest_sha256=manifest_sha, source_plan_sha256=sha(SRC / 'PLAN.json'),
        candidate_sha256=sha(ROOT / 'NEW_CONFIRMATION_CANDIDATES.json'),
        prior_physical_index_sha256=sha(SRC / 'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json'),
        storms=len(groups), passes=len(timing), admitted_storms=len(admissions), members=order,
        distinct_orbits=len(orbits), distinct_HSD_objects=len(objects),
        excluded_storm_count=len(frozen['excluded_storms']), exposed_training_storm_count=len(exposed),
        storm_and_physical_disjointness=True, candidate_order_preserved=True,
        metadata_and_sealing_checks_passed=True, reference_payloads_read_by_this_audit=False,
        acquisition_QC_label_access=True,
        target_payload_hashes_independently_recomputed=False,
        target_payload_note='Existence checked; hashes remain producer attestations to preserve analysis blindness.'))
    scratch = Path('F:/CodexScratch/random_signal_final_round_20261112')
    sizes = {name: sum(p.stat().st_size for p in (scratch/name).rglob('*') if p.is_file())
        for name in ['new_confirmation','shared_bank','models','confirmation_inputs','confirmation_predictions','confirmation_reference']}
    local_size = sum(p.stat().st_size for p in (ROOT/'bank_local').rglob('*') if p.is_file())
    total = sum(sizes.values()) + local_size
    c_free, f_free = shutil.disk_usage('C:/').free, shutil.disk_usage('F:/').free
    assert total < 28*1024**3 and c_free >= 50*1024**3 and f_free >= 15*1024**3
    save('COMBINED_STORAGE_AUDIT_SOURCE_COMPLETE.json', dict(UTC=now,new_F_storage_bytes=sizes,
        active_C_bank_bytes=local_size,total_new_C_and_F_bytes=total,limit_bytes=28*1024**3,
        C_free_bytes=c_free,F_free_bytes=f_free,F_backup_included=True,prior_migrated_preserved_caches_excluded=True))
    print(json.dumps(dict(status='PASS',storms=len(groups),passes=len(timing),manifest_sha256=manifest_sha,total_new_bytes=total)))


if __name__ == '__main__':
    main()
