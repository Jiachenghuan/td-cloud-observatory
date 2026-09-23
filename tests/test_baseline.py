import unittest
import numpy as np
import torch
from baseline.common import iou, match_predictions
from baseline.features import crop_sequence
from baseline.forecast import select_threshold, TemporalHead


class BaselineTests(unittest.TestCase):
    def test_match_is_one_to_one_and_class_independent(self):
        g=[dict(box=[0,0,10,10],label=1)]
        p=[dict(box=[0,0,10,10],score=.9,predicted_class=0),dict(box=[0,0,10,10],score=.8)]
        pairs,missed=match_predictions(p,g)
        self.assertEqual(sum(t is not None for _,t in pairs),1)
        self.assertEqual(len(missed),0)

    def test_crop_time_direction_and_padding(self):
        a=np.stack([np.full((640,640),i,dtype=np.float32) for i in range(7)])
        x=crop_sequence(a,(320,320),128,128)
        self.assertEqual(tuple(x.shape),(7,3,128,128))
        self.assertEqual(x[0,0,0,0].item(),6)
        self.assertEqual(x[-1,0,0,0].item(),0)
        edge=crop_sequence(a,(0,0),128,128)
        self.assertEqual(edge[0,0,0,0].item(),0)
        self.assertEqual(edge[0,0,100,100].item(),6)

    def test_threshold_not_test_dependent(self):
        y=np.array([0,0,1,1]);p=np.array([.1,.2,.3,.4])
        self.assertAlmostEqual(select_threshold(y,p),.3)

    def test_disjoint_boxes_and_missed_targets(self):
        self.assertEqual(iou([0,0,10,10],[20,20,30,30]),0)
        pairs,missed=match_predictions([dict(box=[20,20,30,30],score=.8)],[dict(box=[0,0,10,10])])
        self.assertIsNone(pairs[0][1])
        self.assertEqual(len(missed),1)

    def test_temporal_heads_output(self):
        for mode in ('current','mean','transformer'):
            head=TemporalHead(32,mode)
            self.assertEqual(tuple(head(torch.randn(3,7,32)).shape),(3,))


if __name__=='__main__':unittest.main()
