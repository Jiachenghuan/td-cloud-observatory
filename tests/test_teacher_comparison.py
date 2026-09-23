import unittest

from baseline.teacher_comparison import evaluate_curve


def p(score, box=(0, 0, 10, 10)):
    return dict(score=score, box=list(box))


class TeacherMetricTests(unittest.TestCase):
    def test_perfect_and_empty_predictions(self):
        samples = [dict(id='a')]
        gt = [dict(sample_id='a', box=[0, 0, 10, 10])]
        perfect = evaluate_curve({'a': [p(.8)]}, samples, gt)
        self.assertEqual(perfect['ap101'], 1.)
        self.assertEqual(perfect['ap_integral'], 1.)
        empty = evaluate_curve({}, samples, gt)
        self.assertEqual(empty['ap101'], 0.)
        self.assertEqual(empty['full_output']['recall'], 0.)

    def test_duplicate_is_fp_and_denominator_includes_unpredicted_images(self):
        samples = [dict(id='a'), dict(id='b')]
        gt = [dict(sample_id='a', box=[0, 0, 10, 10])]
        s = evaluate_curve({'a': [p(.9), p(.8)]}, samples, gt)
        self.assertEqual((s['full_output']['tp'], s['full_output']['fp']), (1, 1))
        self.assertEqual(s['full_output']['fpi'], .5)
        self.assertEqual(s['operating_points'][0]['recall'], 1.)

    def test_score_ties_cannot_be_partially_selected_for_froc(self):
        samples = [dict(id='a')]
        gt = [dict(sample_id='a', box=[0, 0, 10, 10])]
        s = evaluate_curve({'a': [p(.9), p(.9, (20, 20, 30, 30))]}, samples, gt, budgets=(.5, 1.))
        self.assertEqual(s['operating_points'][0]['recall'], 0.)
        self.assertEqual(s['operating_points'][1]['recall'], 1.)

    def test_ranked_false_detection_reduces_ap(self):
        samples = [dict(id='a')]
        gt = [dict(sample_id='a', box=[0, 0, 10, 10])]
        s = evaluate_curve({'a': [p(.9, (20, 20, 30, 30)), p(.8)]}, samples, gt)
        self.assertAlmostEqual(s['ap101'], .5)
        self.assertAlmostEqual(s['ap_integral'], .5)

    def test_sixth_prediction_cannot_count(self):
        samples = [dict(id='a')]
        gt = [dict(sample_id='a', box=[0, 0, 10, 10])]
        candidates = [p(1 - i * .1, (20, 20, 30, 30)) for i in range(5)] + [p(.1)]
        s = evaluate_curve({'a': candidates}, samples, gt)
        self.assertEqual(s['predictions'], 5)
        self.assertEqual(s['full_output']['tp'], 0)

    def test_iou_threshold_changes_localization_success(self):
        samples = [dict(id='a')]
        gt = [dict(sample_id='a', box=[0, 0, 10, 10])]
        preds = {'a': [p(.8, (5, 0, 15, 10))]}
        self.assertEqual(evaluate_curve(preds, samples, gt, .5)['full_output']['tp'], 0)
        self.assertEqual(evaluate_curve(preds, samples, gt, .3)['full_output']['tp'], 1)


if __name__ == '__main__':
    unittest.main()
