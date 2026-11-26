"""Independent JSON-only membership/source audit; never decode new target payloads."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EX = HERE/'execution'
SOURCE = EX/'source'

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    manifest_path = SOURCE/'FINAL_MANIFEST.json'
    assert sha(manifest_path) == '60f8e151b84585a6263064dad252d105b64a48245a48e9c4f60ca080c9c24bf0'
    manifest = read(manifest_path)
    assert manifest['data_state'] == 'COMPLETE'
    rows = manifest['rows']; assert len(rows) == 35
    prior = read(SOURCE/'EXPOSED_PHYSICAL_DEPENDENCY_INDEX.json')
    old_orbits = set(map(int, prior['GPM_orbits']))
    old_objects = set(prior['HSD_object_basenames'])
    candidates = read(EX/'NEW_CONFIRMATION_CANDIDATES.json')
    training = read(EX/'bank_local/READY.json')
    training_storms = {r['storm'] for r in training['records']}
    excluded = set(candidates['excluded_storms'])
    members = {r['storm'] for r in rows}
    assert len(members) == 20 and len(training_storms) == 107
    assert not (members & training_storms or members & excluded)
    order = [r['ATCF_ID'] for r in candidates['candidates']]
    ready_order = list(dict.fromkeys(r['storm'] for r in rows))
    assert ready_order == sorted(members, key=order.index)
    assert len({r['pass_id'] for r in rows}) == 35
    orbit_owner = {}; object_owner = {}; receipts = []
    for row in rows:
        orbit = int(row['orbit']); sid = row['storm']
        assert orbit not in old_orbits and orbit not in orbit_owner
        orbit_owner[orbit] = sid
        assert row['metadata']['eligible_metadata'] and 10 <= row['metadata']['wind_kt'] <= 45
        assert row['input_sealed_before_label_read'] and not row['class_statistics_disclosed']
        path = SOURCE/row['source_receipt']; src = read(path)
        assert src['pass_id'] == row['pass_id'] and src['storm'] == sid
        assert src['all_histories_strictly_past']
        assert src['label_datasets_read'] in (False, 0, [])
        frames = {f['offset_minutes']: f for f in src['observations']}
        assert set(frames) == {-20, -10, 0}
        epochs = {k: datetime.fromisoformat(v['nominal_UTC']).timestamp() for k,v in frames.items()}
        assert abs(epochs[0] - row['overpass_epoch']) <= 300.001
        for k in frames:
            assert abs(epochs[k] - epochs[0] - k*60) < .001
            for obj in frames[k]['objects']:
                name = obj['key'].replace('\\', '/').split('/')[-1]
                assert name not in old_objects
                assert name not in object_owner or object_owner[name] == sid
                object_owner[name] = sid
        receipts.append({'pass_id': row['pass_id'], 'source_receipt_sha256': sha(path)})
    assert len(object_owner) == 624
    cells = sum(r['rows'] for r in rows); assert cells == 24334
    result = {
        'status': 'PASS_INDEPENDENT_JSON_ONLY_SOURCE_AND_MEMBERSHIP_AUDIT',
        'UTC': datetime.now(timezone.utc).isoformat(),
        'storms': 20, 'passes': 35, 'eligible_cells_attested': cells,
        'distinct_new_orbits': len(orbit_owner), 'distinct_new_HSD_objects': len(object_owner),
        'excluded_storms': len(excluded), 'prior_orbits': len(old_orbits), 'prior_HSD_objects': len(old_objects),
        'source_manifest_sha256': sha(manifest_path),
        'candidate_sha256': sha(EX/'NEW_CONFIRMATION_CANDIDATES.json'),
        'training_ready_sha256': sha(EX/'bank_local/READY.json'),
        'source_receipts': receipts, 'audit_code_sha256': sha(Path(__file__)),
        'raw_or_label_payloads_opened': False,
        'target_payload_hashes_independently_recomputed': False,
        'nominal_time_note': 'Nearest600s nominal-frame proxy only; not actual pixel/KuGMI ScanTime.',
        'remaining_integrity_check': 'Recompute frozen producer target hashes before the authorized decode/unseal.',
    }
    (HERE/'ROOT_CONFIRMATION_METADATA_AUDIT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','storms','passes','distinct_new_orbits','distinct_new_HSD_objects','raw_or_label_payloads_opened']}))

if __name__ == '__main__': main()
