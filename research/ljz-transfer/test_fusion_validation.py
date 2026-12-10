"""Protocol and low-FPR invariants for the research-only fusion experiment."""
import unittest
import numpy as np
from scipy.stats import binom
from optimize_fusion import scores, threshold, metrics, read, OUT


class FusionValidationTests(unittest.TestCase):
    def test_conservative_threshold_has_declared_order_statistic_coverage(self):
        real=np.linspace(0,1,477)
        cut=threshold(real,True)
        k=int(np.flatnonzero(real==cut)[0])+1
        self.assertGreaterEqual(binom.cdf(k-1,477,.95),.95)
        self.assertLess(binom.cdf(k-2,477,.95),.95)

    def test_threshold_ties_do_not_create_false_positives(self):
        rows=[dict(label=0),dict(label=0),dict(label=1)]
        m=metrics(rows,[.5,.5,.7],.5)
        self.assertEqual(m['fp'],0)
        self.assertEqual(m['tp'],1)

    def test_equal_logit_fusion_balances_opposing_branches(self):
        value=scores([dict(legacy=.9,modern=.1)],'logit50')
        self.assertAlmostEqual(value[0],.5)

    def test_frozen_selection_calibration_and_test_indices_disjoint(self):
        p=read(OUT/'protocol.json')
        self.assertFalse(set(p['selection_hashes']) & set(p['calibration_hashes']))
        self.assertEqual(len(set(p['test_offsets'])),600)
        self.assertTrue(set(p['selection_hashes']) | set(p['calibration_hashes']) <= set(p['excluded_prior_hashes']))


if __name__=='__main__': unittest.main()
