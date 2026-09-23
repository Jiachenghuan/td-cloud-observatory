"""Final numerical and artifact verification; run after paired experiments."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import csv
import yaml

import numpy as np

from .common import ROOT,read_json,save_json,manifest,fingerprint,xywh_to_xyxy
from .proposal_detector import file_sha256
from .sam31_dataset import OUT as MASK_ROOT
from .runtime_edge_verify import verify_edges
from .verify_system_metrics import main as verify_system_metrics


def audit_oof_artifacts(m):
    """Audit actual trainer input lists, not just the intended fold plan."""
    sm={s['id']:s for s in m['samples']}
    times={t['sample_id']:datetime.strptime(t['time'],'%Y%m%d%H') for t in m['targets']}
    plan=read_json(ROOT/'runs/pre_reconstruction/oof/folds.json')
    expected={s['id'] for s in m['samples'] if s['split']=='train'}
    held_all=set();audit=[]
    for fold in plan['folds']:
        folder=ROOT/f"runs/pre_reconstruction/oof/fold{fold['fold']}"
        args=yaml.safe_load((folder/'train/args.yaml').read_text(encoding='utf-8'))
        dataset=read_json(args['data'])
        sets={}
        for key in ('train','internal_val','holdout'):
            input_list=Path(dataset['train'] if key=='train' else dataset['val']) if key!='holdout' else folder/'holdout.txt'
            paths=input_list.read_text(encoding='utf-8').splitlines()
            ids={Path(p).relative_to(ROOT/'artifacts/yolo/images').as_posix() for p in paths if p}
            assert ids==set(fold[key]) and ids<=expected
            sets[key]=dict(ids=ids,events={e for sid in ids for e in sm[sid]['events']},
                           hours={times[sid]-timedelta(hours=lag) for sid in ids for lag in range(7)})
        for a,b in [('train','internal_val'),('train','holdout'),('internal_val','holdout')]:
            for level in ('ids','events','hours'):assert not sets[a][level]&sets[b][level],(fold['fold'],a,b,level)
        assert not held_all&sets['holdout']['ids']
        held_all|=sets['holdout']['ids']
        audit.append(dict(fold=fold['fold'],counts={k:len(v['ids']) for k,v in sets.items()},
                          event_and_hour_overlap=False,actual_training_args_verified=True))
    assert held_all==expected
    return audit


def audit_original_annotations(m):
    """Compare current source annotation semantics with the frozen initial manifest."""
    ir=ROOT/'data/single_frame/ir';source=ir/'ir_two_class_labels'
    target_by_id={t['id']:t for t in m['targets']};seen=set();hashes={}
    for split in ('train','val','test'):
        original_path=ir/split/'labels/TD_bbox/coco'/f'instances_{split}.json'
        binary_path=source/split/'labels/TD_bbox/coco'/f'instances_{split}.json'
        original=read_json(original_path);binary=read_json(binary_path)
        image_names={im['id']:im['file_name'] for im in original['images']}
        assert {im['id']:im['file_name'] for im in binary['images']}==image_names
        original_groups=defaultdict(list);binary_groups=defaultdict(list)
        for ann in original['annotations']:original_groups[ann['image_id']].append(ann)
        for ann in binary['annotations']:binary_groups[ann['image_id']].append(ann)
        for image_id,name in image_names.items():
            annotations=sorted(original_groups[image_id],key=lambda a:a['id'])
            classes=sorted(binary_groups[image_id],key=lambda a:a['id'])
            assert len(annotations)==len(classes)
            for index,(ann,binary_ann) in enumerate(zip(annotations,classes)):
                tid=f'{split}/{name}#{index}';target=target_by_id[tid];seen.add(tid)
                np.testing.assert_allclose(xywh_to_xyxy(ann['bbox']),target['raw_box'],atol=1e-9,rtol=0)
                np.testing.assert_allclose(ann['bbox'],binary_ann['bbox'],atol=.001,rtol=0)
                assert binary_ann['category_id']==target['label']+1
        for path in (original_path,binary_path):hashes[str(path.relative_to(ROOT))]=file_sha256(path)
    assert seen==set(target_by_id)
    csv_path=source/'two_class_target_manifest.csv';seen=set()
    with csv_path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            tid=f"{row['split']}/{row['image_name']}#{int(row['target_index'])}";target=target_by_id[tid]
            assert target['label']==int(row['class_id']) and target['class_name']==row['class_name']
            assert target['storm_id']==row['tc_code'] and target['time']==row['time']
            seen.add(tid)
    assert seen==set(target_by_id)
    hashes[str(csv_path.relative_to(ROOT))]=file_sha256(csv_path)
    return dict(targets_compared=len(seen),source_boxes_labels_events_times_unchanged=True,current_source_hashes=hashes)


def main():
    m=manifest()
    assert fingerprint({k:v for k,v in m.items() if k!='fingerprint'})==m['fingerprint']
    assert m['fingerprint']==read_json(ROOT/'runs/pre_reconstruction/locked_pipeline.json')['manifest']
    fold_audit=audit_oof_artifacts(m)
    annotation_audit=audit_original_annotations(m)
    changes=[]
    def check(sample):
        errors=[]
        for field in ('sequence','image'):
            if file_sha256(ROOT/sample[field])!=sample[field+'_sha256']:
                errors.append(sample['id']+':'+field)
        return errors
    with ThreadPoolExecutor(max_workers=4) as pool:
        for errors in pool.map(check,m['samples']): changes.extend(errors)
    if changes: raise AssertionError(f'Original data changed: {changes[:5]}')
    plan=read_json(MASK_ROOT/'jobs.json')
    frames=nonempty=histories=empty=0;peaks=[];seconds=[]
    for job in plan['jobs']:
        folder=MASK_ROOT/job['source']/job['key']
        status=read_json(folder/'status.json')
        assert status['plan_signature']==plan['signature']
        assert status['checkpoint_sha256']==plan['checkpoint_sha256']
        assert status['mode']=='tracking' and status['truth_reconstruction'] is False
        with np.load(folder/'masks.npz',allow_pickle=False) as data:
            masks=data['masks'];regions=data['region_features']
            assert masks.dtype==np.bool_ and masks.shape==(len(job['proposals']),7,640,640)
            assert regions.shape==(len(job['proposals']),7,8) and np.isfinite(regions).all()
            areas=masks.sum((2,3));present=areas>0
            np.testing.assert_array_equal(present[:,::-1],regions[:,:,0])
            np.testing.assert_allclose(areas[:,::-1]/(640*640),regions[:,:,1],rtol=1e-6)
            frames+=present.size;nonempty+=int(present.sum());histories+=len(masks);empty+=int((areas.sum(1)==0).sum())
        peaks.append(status['peak_reserved_gib']);seconds.append(status['seconds'])
    sid=read_json(ROOT/'runs/detection_improvement/example_source.json')['sample_id']
    checks={}
    for name,path in [('A','runs/pre_reconstruction/inference/verified_A.json'),
                      ('B','runs/pre_reconstruction/inference/verified_B.json')]:
        actual=read_json(ROOT/path)
        cached=read_json(ROOT/('runs/pre_reconstruction/evaluation/yoloe_finetuned_val_predictions.json' if name=='A'
                              else 'runs/pre_reconstruction/forecast_regions/B_yoloe_val_predictions.json'))
        expected=[p for p in cached if p['sample_id']==sid]
        assert len(actual['predictions'])==len(expected)<=5
        assert actual['annotations_supplied'] is False and actual['truth_reconstruction'] is False
        for p,q in zip(actual['predictions'],expected):
            np.testing.assert_allclose(p['box'],q['box'],atol=1e-4,rtol=0)
        drift=max(abs(p['probability']-q['probability']) for p,q in zip(actual['predictions'],expected))
        # CPU sklearn vs GPU encoder/reloaded head may differ slightly in FP16.
        assert drift<1e-3,(name,drift)
        checks[name]=dict(candidates=len(expected),max_probability_drift=drift,
                         annotations_supplied=False,forecast_uses_masks=actual['forecast_uses_masks'],
                         total_seconds=actual['timing']['total_seconds'],peak_reserved_gib=actual['peak_reserved_gib'])
    edge_checks=verify_edges()
    metric_checks=verify_system_metrics()
    report=dict(status='passed',manifest=m['fingerprint'],unchanged_images_and_sequences=2*len(m['samples']),
        all_original_hashes_unchanged=True,official_checkpoint=read_json(ROOT/'weights/sam3.1/provenance.json'),
        sam_sequences=len(plan['jobs']),sam_candidate_histories=histories,sam_frames=frames,
        nonempty_frames=nonempty,all_empty_histories=empty,max_torch_reserved_gib=max(peaks),
        mean_sequence_segmentation_seconds=float(np.mean(seconds)),
        anonymous_runtime_checks=checks,
        actual_runtime_edge_checks=edge_checks,
        independent_full_system_configurations=len(metric_checks),
        oof_actual_training_artifacts=fold_audit,
        original_annotation_audit=annotation_audit,
        warnings=['Model masks are not audited pixel ground truth','The existing test set has been viewed repeatedly',
                  'No empty-scene data; no deployment false-alarm claim'],truth_reconstruction=False)
    save_json(ROOT/'runs/pre_reconstruction/verification.json',report)
    print('Final artifact, data integrity and anonymous runtime checks passed.',flush=True)


if __name__=='__main__':main()
