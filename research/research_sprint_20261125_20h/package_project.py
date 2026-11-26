"""Build one portable local project archive from an explicit evidence/data allowlist.

Run only after final reports, selected-model smoke test, and independent replay.
Raw satellite caches and Python environments are deliberately not duplicated.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,zipfile,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=ROOT/'output/research_sprint_20261125_20h'
EX=HERE/'execution';OLD=ROOT/'research/final_round_20261112'

def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def collect():
    members={}
    def add(p,destination=None):
        p=Path(p)
        if not p.is_file():raise FileNotFoundError('Required package file: '+str(p))
        if not p.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Do not pull external/junction data into package: '+str(p))
        relative=Path(destination) if destination else p.relative_to(ROOT)
        name=relative.as_posix()
        if name in members and members[name]!=p:raise ValueError('Duplicate archive destination '+name)
        members[name]=p
    def flat(directory,suffixes):
        for p in sorted(Path(directory).iterdir()):
            if p.suffix.lower() in suffixes and not p.name.endswith('.tmp') and p.is_file():add(p)
    # Controller code, contracts and compact receipts; private layout proofs excluded.
    flat(HERE,{'.py','.json','.txt','.cjs','.ps1'})
    for folder in ['design','literature','sample']:
        for p in sorted((HERE/folder).rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.py','.json','.txt','.npz'} and '__pycache__' not in p.parts and not any(v.startswith('_test') for v in p.parts):add(p)
    flat(EX,{'.py','.json','.txt','.log'})
    # Actual fitted models, inputs, labels and predictions are released together.
    folders=['checkpoints','models','teacher','teacher_ir','teacher_joint_probe','teacher_s1_probe','teacher_geometry_probe','development_bank','development_predictions','confirmation_inputs','confirmation_reference','confirmation_predictions','teacher_confirmation_diagnostic']
    # Any explicitly authorized exploration is retained even if unfavorable.
    folders += [p.name for p in EX.iterdir() if p.is_dir() and ('spatial' in p.name or p.name.startswith('exploratory')) and p.name not in folders]
    for folder in folders:
        base=EX/folder
        if not base.exists():continue
        for p in sorted(base.rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or p.suffix.lower() not in {'.pt','.npz','.npy','.json','.txt','.py','.log'}:continue
            if folder=='teacher' and p.parent.name=='passes':continue # Exact duplicates of bulk PSEUDO.
            add(p)
    # Acquisition code and object/provenance receipts, not raw caches or sealed duplicates.
    for p in sorted((EX/'source').rglob('*')):
        if p.is_file() and p.suffix.lower() in {'.py','.json','.txt'} and '__pycache__' not in p.parts:add(p)
    for name in ['X.npy','Y.npy','M.npy','NC.npy','NID.npy','ROWS.npz','READY.json']:add(OLD/'execution/bank_local'/name)
    flat(OLD/'execution',{'.py','.json','.txt'})
    flat(OLD,{'.py','.json','.txt'})
    # Imported source closure plus the non-Python architecture configuration.
    deps=read(HERE/'INFERENCE_CODE_DEPENDENCIES.json')
    for row in deps['files']:add(ROOT/row['path'])
    v6=ROOT/'research/problem_research_20261029/control/research_v6_10h'
    for relative in ['prior_code/gprof_ir_source/models/gprof_ir_cmb_1/model.toml','prior_code/gprof_ir_source/models/gprof_ir_cmb_1/training.toml','prior_code/gprof_ir_source/pyproject.toml','prior_code/SOURCE_RECEIPT.json','prior_code/PYTORCH_RETRIEVE_SOURCE_RECEIPT.json','prior_code/LICENSE_SOURCE_RECEIPT.json']:add(v6/relative)
    # Converter/source provenance dependencies. Frozen programs are included;
    # the portable inference/replay paths do not invoke expired source guards.
    for path in read(EX/'CONFIRMATION_CONVERTER_EQUIVALENCE.json')['converter_dependencies']:add(ROOT/path)
    add(EX/'source/c_grid.py','research/final_round_20261112/execution/source/c_grid.py')
    # Some converter modules import old helper modules on import; preserve that small code closure.
    for folder in ['research_v5_temporal','research_v4_benchmarks']:
        directory=v6.parent/folder
        for p in directory.glob('*.py'):add(p)
    for p in v6.glob('*.py'):add(p)
    flat(OUT,{'.html','.pdf','.json','.txt'})
    for p in (OUT/'figures').glob('*'):
        if p.is_file() and p.suffix.lower() in {'.png','.pdf','.svg','.json'}:add(p)
    previous=ROOT/'output/final_round_20261112'
    for p in previous.iterdir():
        if p.is_file() and p.suffix.lower() in {'.html','.json','.txt','.pdf'}:add(p)
    # An immediate plain-text entry point works without launching Python.
    add(HERE/'PROJECT_GUIDE.txt','START_HERE.txt')
    return members

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan-only',action='store_true');args=parser.parse_args()
    for path,status in [(HERE/'design/FINAL_STATISTICS.json','COMPLETE_FIXED_CONFIRMATION_STATISTICS'),(HERE/'INDEPENDENT_CONFIRMATION_REPLAY.json','PASS_INDEPENDENT_PORTABLE_CONFIRMATION_REPLAY'),(OUT/'REPORT_BUILD.json','COMPLETE_REPORT_FROM_REAL_FROZEN_RESULTS')]:
        if read(path)['status']!=status:raise ValueError('Required completed evidence missing: '+str(path))
    smoke=read(HERE/'sample/selected_model_prediction.json');assert smoke['status']=='COMPLETE_IR_ONLY_INFERENCE'
    assert smoke['manifest_sha256']==sha(EX/'ADOPTED_MODEL_MANIFEST.json')
    members=collect();estimated=sum(p.stat().st_size for p in members.values())
    if args.plan_only:
        print(json.dumps(dict(status='PACKAGE_PLAN',members=len(members),uncompressed_bytes=estimated,raw_satellite_caches_included=False,virtual_environments_included=False),indent=2));return
    target=OUT/'完整研究Project.zip'
    if target.exists():raise FileExistsError('Preserve the completed archive; choose an explicit revision for a new release')
    temporary=target.with_suffix('.working.zip');assert not temporary.exists()
    inventory=[]
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as archive:
        for i,(name,path) in enumerate(sorted(members.items())):
            digest=sha(path);size=path.stat().st_size
            archive.write(path,'Project/'+name)
            # Verify mutable producer output was not modified during archiving.
            if path.stat().st_size!=size or sha(path)!=digest:raise RuntimeError('Source changed during packaging: '+name)
            inventory.append(dict(path=name,bytes=size,sha256=digest))
            if i%100==0:print('PACKAGED',i+1,len(members),flush=True)
        record=dict(status='PORTABLE_PROJECT_CONTENT_INVENTORY',created_UTC=datetime.now(timezone.utc).isoformat(),members=inventory,inventory_itself_excluded_from_member_hashes=True,raw_data_policy='Preprocessed training/confirmation inputs and references included. Raw satellite caches remain in the original workspace and are represented by source-object manifests and hashes.',scope='Current continuation/teacher training, deployed inference and independent statistics; historical base models are supplied with provenance, not newly trained here.')
        inventory_bytes=json.dumps(record,ensure_ascii=False,indent=2).encode('utf8');archive.writestr('Project/PROJECT_CONTENTS.json',inventory_bytes)
    os.replace(temporary,target)
    with zipfile.ZipFile(target) as archive:
        bad=archive.testzip()
        if bad is not None:raise ValueError('Archive CRC error: '+bad)
        assert len(archive.namelist())==len(inventory)+1
    receipt=dict(status='ARCHIVE_BUILT_AND_CRC_VERIFIED',file=target.name,bytes=target.stat().st_size,sha256=sha(target),members=len(inventory)+1,uncompressed_bytes=estimated,inventory_sha256=hashlib.sha256(inventory_bytes).hexdigest(),builder_sha256=sha(Path(__file__)),portable_extracted_execution='Pending separate extracted replay/inference check; CRC alone does not establish runtime portability')
    (OUT/'PACKAGE_BUILD.json').write_text(json.dumps(receipt,indent=2),encoding='utf8');print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
