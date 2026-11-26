"""Keep the pre-round HTML and binding hashes; never rewrite historical evidence."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output/final_round_20261112'
SOURCES = [
    'output/final_research_20261112/研究全景与最终方案.html',
    'output/final_research_20261112/evidence_index.json',
    'output/research_temporal_v6/FINAL_RESULT.json',
    'output/research_temporal_v6/REPORT.txt',
    'research/final_round_20261112/HANDOFF.txt',
]

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    assert shutil.disk_usage('C:/').free >= 50 * 2**30
    OUT.mkdir(exist_ok=True)
    receipt_path = OUT / 'PRE_ROUND_SNAPSHOT.json'
    rows = [{'path': rel, 'bytes': (ROOT/rel).stat().st_size,
             'sha256': digest(ROOT/rel)} for rel in SOURCES]
    snapshot = OUT / '本轮前历史研究全景.html'
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text(encoding='utf-8'))
        assert previous['sources'] == rows
        assert digest(snapshot) == rows[0]['sha256']
        print('PREVIOUS_DELIVERY_SNAPSHOT_ALREADY_VERIFIED')
        return
    shutil.copy2(ROOT / SOURCES[0], snapshot)
    assert digest(snapshot) == rows[0]['sha256']
    receipt_path.write_text(json.dumps({
        'status': 'VERIFIED_HISTORICAL_SNAPSHOT_NOT_NEW_EXPERIMENT_RESULT',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'sources': rows, 'snapshot': str(snapshot.relative_to(ROOT)),
        'old_V6_completed': True, 'old_twenty_confirmation_now_exposed': True,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'snapshot': str(snapshot), 'source_files_bound': len(rows)}, ensure_ascii=False))

if __name__ == '__main__':
    main()
