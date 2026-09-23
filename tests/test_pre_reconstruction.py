import unittest
from pathlib import Path
import tempfile

import numpy as np

from baseline.forecast_regularized import summarize_features, event_weights, predict_from_state
from baseline.sam31_adapter import validate_inputs, normalized_box, choose_object, region_features, Sam31Segmenter, Sam31Unavailable
from baseline.pre_reconstruction_eval import evaluate_system, select_detection_threshold
from baseline.oof_detection import connected_groups
from baseline.sam31_adapter import preserve_first_frame_outputs


class PreReconstructionTests(unittest.TestCase):
    def test_sam_first_result_is_preserved_without_inventing_masks(self):
        class OfficialMergeContract:
            def _build_sam2_output(self, state, frame, refined=None):
                if frame not in state['cached_frame_outputs']:
                    return {}
                result = state['cached_frame_outputs'][frame].copy()
                if refined is not None:
                    result.update(refined)
                return result
        model = OfficialMergeContract()
        state = {'cached_frame_outputs': {}}
        actual_mask = np.array([[True,False],[False,False]])
        self.assertEqual(model._build_sam2_output(state,0,{1:actual_mask}), {})
        preserve_first_frame_outputs(model)
        result = model._build_sam2_output(state,0,{1:actual_mask})
        self.assertIs(result[1], actual_mask)
        self.assertEqual(model._build_sam2_output(state,1,None), {})

    def test_temporal_features_use_oldest_to_current(self):
        x = np.arange(7, dtype=np.float32)[None, :, None]
        np.testing.assert_array_equal(summarize_features(x, 'temporal'), [[6.,3.,6.]])

    def test_event_weights_do_not_overcount_extra_crop_views(self):
        records = [dict(target_id='a',storm_id='s1')]*3 + [dict(target_id='b',storm_id='s2')]
        weights = event_weights(records)
        self.assertAlmostEqual(weights[:3].sum(), weights[3])

    def test_missing_sam_checkpoint_is_not_silent_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(Sam31Unavailable):
                Sam31Segmenter(Path(folder)/'missing.pt')

    def test_top5_and_invalid_pixels_fail_closed(self):
        x = np.zeros((7,640,640),dtype=np.float32)
        with self.assertRaises(ValueError):
            validate_inputs(x,[dict(box=[0,0,20,20])]*6)
        x[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            validate_inputs(x,[])

    def test_sam_boxes_are_normalized_xywh_not_xyxy(self):
        np.testing.assert_allclose(normalized_box([64,128,192,256]), [.1,.2,.2,.2])

    def test_mask_association_uses_prediction_only(self):
        masks = np.zeros((2,640,640),dtype=bool)
        masks[0,100:120,100:120] = True
        masks[1,400:420,400:420] = True
        selected = choose_object(dict(out_binary_masks=masks,out_obj_ids=np.array([7,9])),[100,100,120,120])
        self.assertEqual(selected[1],7)
        self.assertIsNone(choose_object(dict(out_binary_masks=masks,out_obj_ids=np.array([7,9])),[250,250,280,280]))

    def test_empty_masks_are_missing_evidence_and_chronology_reverses(self):
        seq = np.stack([np.full((640,640),i/10,dtype=np.float32) for i in range(7)])
        masks = np.zeros((1,7,640,640),dtype=bool)
        masks[0,0,10:20,10:20] = True
        desc = region_features(seq,masks)
        self.assertEqual(desc[0,0,0],0)
        self.assertEqual(desc[0,-1,0],1)
        self.assertEqual(desc[0,-1,6],0.)

    def test_pipeline_counts_misses_false_alarms_and_wrong_classes(self):
        samples=[dict(id='a'),dict(id='b')]
        targets=[dict(id='a0',sample_id='a',box=[0,0,10,10],label=1),
                 dict(id='b0',sample_id='b',box=[0,0,10,10],label=0)]
        preds=[dict(sample_id='a',box=[0,0,10,10],score=.9,probability=.1),
               dict(sample_id='a',box=[20,20,30,30],score=.2,probability=.8)]
        r=evaluate_system(preds,samples,targets,.5)
        self.assertEqual((r['detection_tp'],r['detection_fp'],r['detection_fn']),(1,1,1))
        self.assertEqual(r['wrong_forecast'],1)
        self.assertEqual(r['class_aware_f1'],0.)
        self.assertEqual(r['conditional_forecast']['n'],1)

    def test_oof_grouping_merges_overlap_and_cooccurring_storms(self):
        samples=[dict(id='a',events=['s1']),dict(id='b',events=['s2']),dict(id='c',events=['s2','s3']),dict(id='d',events=['s4'])]
        targets=[dict(sample_id='a',time='2020010100'),dict(sample_id='b',time='2020010106'),
                 dict(sample_id='c',time='2020020100'),dict(sample_id='d',time='2020030100')]
        groups=connected_groups(samples,targets)
        self.assertEqual({frozenset(g) for g in groups},{frozenset(['a','b','c']),frozenset(['d'])})


if __name__ == '__main__':
    unittest.main()
