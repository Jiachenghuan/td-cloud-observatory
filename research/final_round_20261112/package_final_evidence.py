"""Package the completed confirmation and the source records for its verdict."""
import hashlib
import json
import shutil
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EX = HERE / 'execution'
DESIGN = HERE / 'design'
OUT = ROOT / 'output/final_round_20261112'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    stats = read(DESIGN/'FINAL_STATISTICS.json')
    qa = read(OUT/'HTML_QA.json')
    assert stats['status'] == 'COMPLETE_FIXED_CONFIRMATION_STATISTICS' and qa['status'] == 'PASS'
    assert (DESIGN/'STRATIFIED_DIAGNOSTICS.json').is_file()
    assert sha(EX/'confirmation_reference/REFERENCE.npz') == stats['reference_sha256']
    assert stats['predictions_lock_sha256'] == sha(EX/'CONFIRMATION_PREDICTIONS_LOCK.json')
    assert stats['selection_sha256'] == sha(EX/'MODEL_SELECTION_LOCK.json')
    assert stats['new_storms'] == 20 and stats['new_passes'] == 35
    source_files = set()

    def include(folder, patterns):
        for pattern in patterns.split():
            source_files.update(p for p in folder.glob(pattern) if p.is_file())

    for folder in [HERE, DESIGN, HERE/'literature', EX, EX/'code_archive', *sorted(EX.glob('recovery_*'))]:
        include(folder, '*.py *.ps1 *.cjs *.txt *.json *.jsonl *.html *.diff *.log')
    include(OUT, '*.html *.png FIGURE_RECEIPT.json PRE_ROUND_SNAPSHOT.json HTML_QA.json REPRODUCTION.txt')
    class HistoricalSources(HTMLParser):
        def handle_starttag(self, tag, attrs):
            href = dict(attrs).get('href') if tag == 'a' else None
            if not href:
                return
            url = urlsplit(href)
            if url.scheme or url.netloc or not url.path:
                return
            target = (OUT/unquote(url.path)).resolve(strict=True)
            assert target.is_relative_to(ROOT) and target.is_file()
            source_files.add(target)

    HistoricalSources().feed((OUT/'本轮前历史研究全景.html').read_text(encoding='utf-8'))
    include(EX/'source', '*.py *.json passes/*.json storm_results/*.json failures/*.json')
    include(EX/'bank_local', 'READY.json VALIDATION.json ROWS.npz')
    include(EX/'confirmation_inputs', 'READY.json')
    include(EX/'confirmation_reference', 'REFERENCE.npz READY.json')
    include(EX/'confirmation_predictions', '*.json *.npz')
    include(EX/'models', '*/seed*/fold*/PLAN.json */seed*/fold*/RESULT.json */seed*/fold*/TRAJECTORY.json */seed*/full/*.json */seed*/OOF_RESULT.json')
    include(EX/'models/_interrupted', '*/*.json')
    legacy = ROOT/'research/problem_research_20261029'
    for name in ['control/research_v6_10h/gprof_backbone.py','control/research_v5_temporal/train_composition.py',
                 'control/research_v4_benchmarks/train_scene_unet.py','design/research_v3/v3_core.py','execution/research_v6_10h/c_grid.py']:
        source_files.add(legacy/name)
    prior = legacy/'control/research_v6_10h/prior_code'
    include(prior, '*.json runtime/**/*.py gprof_ir_source/models/gprof_ir_cmb_1/model.toml */LICENSE* */COPYING*')
    include(ROOT, 'THIRD_PARTY_NOTICES.md requirements*.txt')
    source_files.add(ROOT/'research/auto_research/persistent_coordinator_disk_guard_v1.py')
    select = read(EX/'MODEL_SELECTION_LOCK.json')
    for role in ['baseline','candidate']:
        model = select[role]
        for seed in select['seeds']:
            folder = EX/'models'/model['config']/f'seed{seed}'/'full'
            weights = folder/f"MODEL_epoch{model['epoch']}.pt"
            assert sha(weights) == read(folder/'RESULT.json')['models'][weights.name]['sha256']
            source_files.add(weights)
    # Reproduce the primary contrast directly from the six predictions and the
    # common reference. Original member paths are also retained in the receipts.
    files = sorted(source_files)
    target = OUT/'最后一轮研究证据.zip'
    tmp = target.with_suffix('.partial')
    assert not target.exists() and not tmp.exists()
    assert not (ROOT/'research/auto_research/PAUSED_DISK_LATCH.json').exists()
    assert shutil.disk_usage(OUT).free - sum(p.stat().st_size for p in files) > 50 * 2**30
    members = []
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
        for p in files:
            key = p.relative_to(ROOT).as_posix()
            members.append(dict(path=key,bytes=p.stat().st_size,sha256=sha(p)))
            method = zipfile.ZIP_STORED if p.suffix.lower() in {'.npz','.png','.pt'} else zipfile.ZIP_DEFLATED
            archive.write(p,key,compress_type=method)
        archive.writestr('MEMBERS.json',json.dumps(members,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(tmp) as archive:
        for record in members:
            with archive.open(record['path']) as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest() == record['sha256'],record['path']
    tmp.rename(target)
    receipt = dict(file=target.name,bytes=target.stat().st_size,sha256=sha(target),members_verified=len(members),
                   reference_sha256=stats['reference_sha256'],predictions_lock_sha256=stats['predictions_lock_sha256'])
    (OUT/'PACKAGE_VERIFICATION.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(receipt)


if __name__ == '__main__':
    main()
