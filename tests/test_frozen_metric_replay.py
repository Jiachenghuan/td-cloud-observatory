import unittest
from baseline.audit_fusion_comparison import assert_scores_match


class FrozenMetricReplayTests(unittest.TestCase):
    def test_python_float_roundoff_is_accepted(self):
        assert_scores_match({'ap101': 0.3387227707665483, 'tp': 77},
                            {'ap101': 0.33872277076654794, 'tp': 77})

    def test_changed_metric_or_count_is_rejected(self):
        for actual in ({'ap101': .338723, 'tp': 77}, {'ap101': .338722, 'tp': 78},
                       {'ap101': float('nan'), 'tp': 77}, {'ap101': .338722}):
            with self.subTest(actual=actual), self.assertRaises(AssertionError):
                assert_scores_match(actual, {'ap101': .338722, 'tp': 77})


if __name__ == '__main__':
    unittest.main()
