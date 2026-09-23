import unittest
import numpy as np
import torch
from types import SimpleNamespace
from baseline.proposals import evaluate, combine
from baseline.dense_center import targets_heatmap, decode, focal_heatmap
from baseline.local_refiner import local_crop,proposals_from_local
from baseline.proposal_detector import ProposalDetector


class ProposalTests(unittest.TestCase):
    def test_public_detector_hard_top5_limit(self):
        boxes=SimpleNamespace(xyxy=torch.tensor([[i*50,10,i*50+40,50] for i in range(8)]),conf=torch.linspace(.9,.2,8))
        fake=SimpleNamespace(predict=lambda *args,**kwargs:[SimpleNamespace(boxes=boxes)])
        detector=ProposalDetector.__new__(ProposalDetector)
        detector.recipe=dict(sources=[dict(kind='yolo',weights='fake',frame=0,size=640,conf=1e-5,iou=.5,max_det=100,one_to_one=False)],
            weights=[1.],fixed_size=None,rank_score=False,direct_top5=True)
        detector.models={'fake':fake};detector.refiner=None
        predictions=detector.predict(np.zeros((7,640,640),np.float32))
        self.assertEqual(len(predictions),5)
        self.assertEqual(predictions[-1]['box'],[200,10,240,50])

    def test_local_crop_coordinates_and_refinement_budget(self):
        a=np.stack([np.full((640,640),i,dtype=np.float32) for i in range(7)])
        crop,left,top=local_crop(a,10,20)
        self.assertEqual((left,top),(-86,-76))
        self.assertEqual(crop[0,100,100],0)
        self.assertEqual(crop[1,100,100],3)
        self.assertEqual(crop[2,100,100],6)
        self.assertEqual(crop[2,0,0],0)
        records=[dict(sample_id='s',center=[100+i*60,100],origin=[4+i*60,4],score=1.) for i in range(6)]
        out=proposals_from_local(records,[[.8,100,94]]*6,[46,46])['s']
        self.assertEqual(len(out),5)
        np.testing.assert_allclose(out[0]['box'],[81,75,127,121])

    def test_sixth_candidate_cannot_count(self):
        preds=[dict(box=[i*60,0,i*60+40,40],score=1-i*.1) for i in range(6)]
        metric=evaluate({'s':preds},[{'id':'s'}],[dict(id='t',sample_id='s',box=preds[5]['box'])])
        self.assertEqual(metric['hits'],0)
        self.assertEqual(metric['mean_proposals'],5)
        self.assertLessEqual(len(combine([preds,preds])),5)

    def test_center_coordinate_roundtrip_and_budget(self):
        boxes=[[77,117,123,163],[377,417,423,463]]
        heat=targets_heatmap(boxes)
        decoded=decode(torch.logit(heat.clamp(1e-6,1-1e-6))[None],(46,46))[0]
        self.assertLessEqual(len(decoded),5)
        metric=evaluate({'s':decoded},[{'id':'s'}],
            [dict(id=str(i),sample_id='s',box=b) for i,b in enumerate(boxes)])
        self.assertEqual(metric['hits'],2)
        centers=[(np.array(p['box'][:2])+p['box'][2:])/2 for p in decoded[:2]]
        for center in ([100,140],[400,440]):
            self.assertLessEqual(min(np.max(np.abs(c-center)) for c in centers),2)

    def test_heatmap_loss_gradient_finite(self):
        logits=torch.full((1,160,160),-2.,requires_grad=True)
        target=targets_heatmap([[297,297,343,343]])[None]
        loss=focal_heatmap(logits,target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(logits.grad[target.eq(1)].item(),0)
        self.assertGreater(logits.grad[0,0,0].item(),0)


if __name__=='__main__':unittest.main()
