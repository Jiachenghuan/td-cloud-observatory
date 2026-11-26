from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
SOURCES=json.loads((ROOT/'evidence/SOURCES.json').read_text(encoding='utf8'))
INDEX={r['original_relative_path']:r for r in SOURCES}
def resolve(path):
    p=Path(path)
    if p.exists(): return p
    key=p.relative_to(ROOT).as_posix()
    return ROOT/INDEX[key]['packaged_file']
def verify():
    for r in SOURCES:
        p=ROOT/r['packaged_file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],str(p)
verify()
