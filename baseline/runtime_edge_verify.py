"""Actual anonymous-input inference on empty-output and multi-target edge cases."""
import shutil
import numpy as np

from .common import ROOT,read_json,save_json,manifest
from .pipeline_run import run


def verify_edges():
    m=manifest();out=ROOT/'runs/pre_reconstruction/inference/edge_cases';out.mkdir(parents=True,exist_ok=True)
    recipe_a=read_json(ROOT/'runs/pre_reconstruction/locked_pipeline.json')
    profile=read_json(ROOT/'runs/yoloe_top5/val_evaluation.json')['predictions']
    val=[s for s in m['samples'] if s['split']=='val']
    empty=next(s for s in val if not any(p['score']>=recipe_a['balanced_detection_threshold'] for p in profile[s['id']]))
    multiple=next(s for s in val if len(s['target_ids'])>1)
    tasks=[('empty_output',empty,'runs/pre_reconstruction/locked_pipeline.json','balanced',
            'runs/pre_reconstruction/evaluation/yoloe_finetuned_val_predictions.json'),
           ('multiple_targets',multiple,'runs/pre_reconstruction/forecast_regions/pipeline_B.json','coverage',
            'runs/pre_reconstruction/forecast_regions/B_yoloe_val_predictions.json')]
    checks=[]
    for label,sample,recipe_path,mode,cache_path in tasks:
        input_path=out/f'{label}_pixels.npy';result_path=out/f'{label}_result.json'
        if not input_path.exists():shutil.copyfile(ROOT/sample['sequence'],input_path)
        if not result_path.exists():run(input_path,ROOT/recipe_path,result_path,mode=mode,with_sam=True)
        actual=read_json(result_path);recipe=read_json(ROOT/recipe_path)
        threshold=recipe['balanced_detection_threshold'] if mode=='balanced' else 0.
        expected=[p for p in read_json(ROOT/cache_path) if p['sample_id']==sample['id'] and p['score']>=threshold]
        assert actual['annotations_supplied'] is False and len(actual['predictions'])==len(expected)<=5
        if label=='empty_output':
            assert not expected and actual['segmentation']['status']=='completed_empty_candidates'
            assert actual['segmentation']['actual_segmentation_verified'] is False
        else:
            assert actual['forecast_uses_masks'] is True and actual['segmentation']['actual_segmentation_verified'] is True
        drift=0.
        for p,q in zip(actual['predictions'],expected):
            np.testing.assert_allclose(p['box'],q['box'],atol=1e-4,rtol=0)
            drift=max(drift,abs(p['probability']-q['probability']))
        assert drift<1e-3,(label,drift)
        checks.append(dict(case=label,source_sample_for_external_verifier_only=sample['id'],
            input_path=str(input_path.relative_to(ROOT)),real_targets=len(sample['target_ids']),
            output_boxes=len(expected),max_probability_drift=drift,peak_reserved_gib=actual['peak_reserved_gib'],
            seconds=actual['timing']['total_seconds'],status='passed',
            note='Empty output uses a validation-selected threshold on a positive scene; it is not an empty-scene false-alarm evaluation.'))
    save_json(out/'verification.json',checks)
    return checks


if __name__=='__main__':print(verify_edges(),flush=True)
