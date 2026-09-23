"""Freeze the validation-selected multitrack detector before further held-out evaluation."""
from datetime import datetime,timezone
from .common import ROOT,manifest,read_json,save_json
from .proposal_detector import file_sha256


def main():
    run=ROOT/'runs/detection/yoloe26s_multitrack_r5'
    if not (run/'resource_usage.json').exists():raise RuntimeError('Training must finish before locking')
    out=ROOT/'runs/top5_detection_v2';out.mkdir(exist_ok=True)
    if (out/'locked_recipe.json').exists():raise FileExistsError(out/'locked_recipe.json')
    path='runs/detection/yoloe26s_multitrack_r5/weights/best.pt'
    recipe=dict(version=2,max_proposals=5,iou_threshold=.5,direct_top5=True,manifest=manifest()['fingerprint'],
        sources=[dict(kind='yolo',weights=path,sha256=file_sha256(ROOT/path),size=640,one_to_one=False,frame=0,
            conf=1e-5,iou=.5,max_det=5,classes=[0])],weights=[1.],fixed_size=None,rank_score=False,
        locked_at_utc=datetime.now(timezone.utc).isoformat(),
        selection='Best validation Recall@5 over training epochs, original validation labels; class 0 only. No new fusion search.',
        auxiliary_training_labels='44 additional TD and 445 stronger cyclone centers from same-time RSMC records in training years only.',
        previous_test_evaluations='Existing 2025 holdout was previously evaluated for baselines and frozen-fusion v1 (82.26%). This is a repeated holdout evaluation, not a fresh blind test.',
        test_policy='This checkpoint and all settings are locked before evaluation. Do not tune using test predictions or replace original test annotations.',
        code_hashes={name:file_sha256(ROOT/name) for name in ['baseline/proposal_detector.py','baseline/proposals.py','baseline/evaluate_proposals.py','baseline/train_track_detector.py']})
    save_json(out/'locked_recipe.json',recipe)
    print(out/'locked_recipe.json')


if __name__=='__main__':main()
