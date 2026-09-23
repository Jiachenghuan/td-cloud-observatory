"""Record the original YOLOE weights with the user-specified Top-5 operating point."""
from datetime import datetime,timezone
from .common import ROOT,manifest,save_json
from .proposal_detector import file_sha256


def main():
    out=ROOT/'runs/yoloe_top5';out.mkdir(exist_ok=True)
    if (out/'locked_recipe.json').exists():raise FileExistsError(out/'locked_recipe.json')
    path='runs/detection/yoloe26s_baseline/weights/best.pt'
    recipe=dict(version=1,max_proposals=5,iou_threshold=.5,direct_top5=True,manifest=manifest()['fingerprint'],
        sources=[dict(kind='yolo',weights=path,sha256=file_sha256(ROOT/path),size=640,one_to_one=False,frame=0,
            conf=.001,iou=.5,max_det=5)],weights=[1.],fixed_size=None,rank_score=False,
        locked_at_utc=datetime.now(timezone.utc).isoformat(),
        selection='Original YOLOE checkpoint was selected by validation AP during baseline training. K=5 is the user-requested budget. Confidence floor 0.001 and NMS IoU 0.5 match the original saved evaluation predictions; no new threshold search.',
        previous_test_evaluations='Original cached test predictions already gave 106/124 Recall@5. This run verifies the deployable budgeted runtime, not a new blind test.',
        test_policy='Report alongside unsuccessful new methods; do not claim a new training improvement or fresh independent confirmation.',
        code_hashes={name:file_sha256(ROOT/name) for name in ['baseline/proposal_detector.py','baseline/proposals.py','baseline/evaluate_proposals.py']})
    save_json(out/'locked_recipe.json',recipe)


if __name__=='__main__':main()
