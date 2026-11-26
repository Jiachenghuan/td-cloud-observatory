"""Final delivery gate after real results, visual review and extracted execution."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EX=HERE/'execution';OUT=ROOT/'output/research_sprint_20261125_20h'
SEEDS=[2026111201,2026111211,2026111221]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    receipts=[]
    def require(path,status):
        d=read(path)
        if d['status'] not in ([status] if isinstance(status,str) else status):raise ValueError('Incomplete delivery requirement '+str(path))
        receipts.append(dict(path=path.relative_to(ROOT).as_posix(),status=d['status'],sha256=sha(path)))
        return d
    stats=require(HERE/'design/FINAL_STATISTICS.json','COMPLETE_FIXED_CONFIRMATION_STATISTICS')
    interpretation=require(HERE/'RESULT_INTERPRETATION.json','REVIEWED_RESULT_INTERPRETATION')
    assert interpretation['statistics_sha256']==sha(HERE/'design/FINAL_STATISTICS.json')
    require(HERE/'INDEPENDENT_CONFIRMATION_REPLAY.json','PASS_INDEPENDENT_PORTABLE_CONFIRMATION_REPLAY')
    require(HERE/'INDEPENDENT_SPATIAL_REPLAY.json',['PASS_TERMINAL_NO_J_REPLAY','PASS_INDEPENDENT_EXPLORATORY_J_REPLAY'])
    require(HERE/'ROOT_CONFIRMATION_METADATA_AUDIT.json','PASS_INDEPENDENT_JSON_ONLY_SOURCE_AND_MEMBERSHIP_AUDIT')
    require(HERE/'ROOT_BLIND_PREDICTION_AUDIT.json','PASS_INDEPENDENT_CONTROLLER_BLIND_PAYLOAD_AUDIT')
    require(HERE/'REPRODUCTION_TEACHER_VALIDATION.json','PASS_ACTUAL_CPU_TEACHER_REPRODUCTION')
    geometry=require(HERE/'ROOT_GEOMETRY_PROBE_AUDIT.json','PASS_COORDINATE_PROBE_INDEPENDENT_REPLAY_AND_PARTITION_CHECK')
    assert geometry['result_sha256']==sha(EX/'teacher_geometry_probe/RESULT.json')
    reproduction=require(EX/'REPRODUCTION_STUDENT_VALIDATION.json','COMPLETE_DELIVERY_REPRODUCTION_VALIDATION')
    if not reproduction['all_parameters_bitwise_equal']:
        review=require(HERE/'REPRODUCTION_NUMERICAL_REVIEW.json','PASS_REVIEWED_NON_BITWISE_REPRODUCTION')
        assert review['reproduction_receipt_sha256']==sha(EX/'REPRODUCTION_STUDENT_VALIDATION.json')
    require(EX/'SPATIAL_QUEUE_COMPLETE.json',['TERMINAL_NO_J','COMPLETE_CONDITIONAL_J_TRAINING_AND_BLIND_PREDICTIONS'])
    require(EX/'FINAL_RESOURCE_PHASES.json','FINAL_SEPARATED_RESOURCE_ACCOUNT')
    manifest=require(EX/'ADOPTED_MODEL_MANIFEST.json','RELEASED_BY_PRESPECIFIED_PROJECT_RULE')
    catalog=require(EX/'MODEL_CATALOG.json','COMPLETE_FROZEN_ENSEMBLE_CATALOG')
    assert catalog['default_manifest_sha256']==sha(EX/'ADOPTED_MODEL_MANIFEST.json')
    assert manifest['final_statistics_sha256']==sha(HERE/'design/FINAL_STATISTICS.json')
    smoke=require(HERE/'sample/selected_model_prediction.json','COMPLETE_IR_ONLY_INFERENCE')
    assert smoke['manifest_sha256']==sha(EX/'ADOPTED_MODEL_MANIFEST.json')
    assert smoke['output_sha256']==sha(HERE/'sample/selected_model_prediction.npz')
    pdf=require(OUT/'Research_Manuscript.json','COMPLETE_MANUSCRIPT_FROM_FROZEN_RESULTS')
    pdfqa=read(OUT/'PDF_QA.json')
    assert pdfqa['status'].startswith('PASS') and pdfqa.get('visual_review',{}).get('performed') is True
    assert pdfqa['pdf_sha256']==pdf['pdf_sha256']==sha(OUT/'Research_Manuscript.pdf')
    receipts.append(dict(path=(OUT/'PDF_QA.json').relative_to(ROOT).as_posix(),status=pdfqa['status'],sha256=sha(OUT/'PDF_QA.json')))
    report=require(OUT/'REPORT_BUILD.json','COMPLETE_REPORT_FROM_REAL_FROZEN_RESULTS');html=require(OUT/'HTML_QA.json','PASS')
    assert report['report_sha256']==html['report_sha256']==sha(OUT/'完整研究项目.html')
    assert html.get('visual_review',{}).get('performed') is True
    require(OUT/'RADIAL_PROFILES.json','COMPLETE_ALL_STORM_DESCRIPTIVE_RADIAL_PROFILES')
    package=require(OUT/'PACKAGE_BUILD.json','ARCHIVE_BUILT_AND_CRC_VERIFIED');runtime=require(OUT/'PACKAGE_RUNTIME_VALIDATION.json','PASS_EXTRACTED_PROJECT_RUNTIME_VALIDATION')
    assert runtime['archive_sha256']==package['sha256']==sha(OUT/package['file'])
    duplicate_cleanup=require(OUT/'RELEASE_VALIDATION_CLEANUP.json','COMPLETE_VERIFIED_DUPLICATE_CLEANUP')
    assert duplicate_cleanup['archive_sha256']==package['sha256']
    assert duplicate_cleanup['runtime_receipt_sha256']==sha(OUT/'PACKAGE_RUNTIME_VALIDATION.json')
    require(OUT/'PROJECT_ENTRY_UPDATE.json','CURRENT_ENTRY_INSTALLED_HISTORY_RETAINED')
    fits=[]
    for config in ['C','D','E','I']:
        for seed in SEEDS:
            folder=EX/'models'/config/f'seed{seed}';r=require(folder/'RESULT.json','COMPLETE')
            assert (r['config'],r['seed'],r['epochs'])==(config,seed,40)
            for name,digest in r['checkpoints'].items():assert sha(folder/name)==digest
            fits.append(dict(config=config,seed=seed,epochs=40,training_seconds=r['training_seconds'],wall_seconds=r['wall_seconds']))
    choice=stats['final_model_choice'];cleanup=read(ROOT/'research/final_round_20261112/SPACE_CLEANUP_FINAL.json')
    result=dict(status='COMPLETE_RESEARCH_PROJECT_DELIVERED_AND_VERIFIED',UTC=datetime.now(timezone.utc).isoformat(),deadline_UTC='2026-11-26T06:03:35Z',science_result='Realized frozen confirmation; no favorable-outcome requirement',confirmation=dict(storms=stats['new_storms'],passes=stats['new_passes'],cells=stats['new_cells']),core_student_fits=fits,primary_comparison=stats['primary_comparison'],default_model=choice,receipt_inventory=receipts,archive=dict(file=package['file'],sha256=package['sha256'],bytes=package['bytes']),previous_audited_space_reclaimed_GiB=cleanup['project_GiB_reclaimed'],historical_evidence_preserved=True,independent_replay_completed=True,extracted_runtime_completed=True,visual_review_completed=True,public_publication_claimed=False,journal_acceptance_claimed=False)
    result['verified_temporary_extraction_duplicate_GiB_removed']=duplicate_cleanup['net_duplicate_logical_GiB']
    result['retained_runtime_evidence_directory']='output/research_sprint_20261125_20h/release_runtime_evidence'
    path=OUT/'FINAL_DELIVERY_AUDIT.json';assert not path.exists();path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    control=read(HERE/'CONTROL.json');control.update(status='COMPLETE_RESEARCH_PROJECT_DELIVERED_AND_VERIFIED',last_updated_UTC=result['UTC'],final_delivery_audit_sha256=sha(path),final_delivery_audit=path.relative_to(ROOT).as_posix());(HERE/'CONTROL.json').write_text(json.dumps(control,ensure_ascii=False,indent=2),encoding='utf8')
    with (HERE/'ROOT_PROGRESS.txt').open('a',encoding='utf8') as f:f.write('\n'+result['UTC']+' — Completed real confirmation, independent replay, selected-model inference, manuscript/report visual QA and archive extracted runtime validation. Final audit: '+path.relative_to(ROOT).as_posix()+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['receipt_inventory','primary_comparison','core_student_fits']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
