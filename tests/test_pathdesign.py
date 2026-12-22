import math
import unittest
from fractions import Fraction

from pathdesign.core import (BASE_EDGES, WELLS, Landscape, optimise,
                             optimise_budget, optimise_plain, split_loss,
                             target_loss)


class TestExact(unittest.TestCase):
    def setUp(self):
        self.ls = Landscape(dim=6)
        self.ones = [Fraction(1)] * 6

    def test_branching_sums_to_one_exact(self):
        wells, unresolved = self.ls.branching_exact(self.ones)
        self.assertEqual(sum(wells.values()) + unresolved, Fraction(1))

    def test_baseline_branching_symmetric(self):
        wells, unresolved = self.ls.branching_exact(self.ones, horizon=60)
        self.assertAlmostEqual(float(wells[3]), 0.25, places=9)
        self.assertAlmostEqual(float(wells[4]), 0.50, places=9)
        self.assertAlmostEqual(float(wells[5]), 0.25, places=9)
        self.assertLess(float(unresolved), Fraction(1, 10 ** 12))

    def test_baseline_mfpt(self):
        self.assertAlmostEqual(float(self.ls.mfpt_exact(self.ones, 60)),
                               3.5, places=9)

    def test_dp_matches_path_enumeration(self):
        factors = [Fraction(3, 2), Fraction(1, 2), Fraction(2),
                   Fraction(1), Fraction(5, 4), Fraction(4, 5)]
        horizon = 8
        wells, unresolved = self.ls.branching_exact(factors, horizon)
        enum_wells = {w: Fraction(0) for w in WELLS}
        enum_unres = Fraction(0)
        for _path, p, end in self.ls.enumerate_paths(factors, horizon):
            if end in enum_wells:
                enum_wells[end] += p
            else:
                enum_unres += p
        self.assertEqual(wells, enum_wells)
        self.assertEqual(unresolved, enum_unres)

    def test_gradient_matches_enumeration_score(self):
        factors = [Fraction(3, 2)] + [Fraction(1)] * 5
        horizon = 8
        grad = self.ls.gradient_exact(factors, 3, horizon)
        enum = [Fraction(0)] * 6
        for path, p, end in self.ls.enumerate_paths(factors, horizon):
            if end != 3:
                continue
            sc = self.ls.score_exact(path, factors)
            for j in range(6):
                enum[j] += p * sc[j]
        self.assertEqual(grad, enum)

    def test_gradient_matches_finite_difference(self):
        theta = [0.1, -0.2, 0.0, 0.3, -0.1, 0.2]
        _p, _u, grads = self.ls.branching_and_grad(theta)
        for j in range(6):
            h = 1e-6
            tp, tm = theta[:], theta[:]
            tp[j] += h
            tm[j] -= h
            pp, _, _ = self.ls.branching_and_grad(tp)
            pm, _, _ = self.ls.branching_and_grad(tm)
            self.assertAlmostEqual(grads[3][j], (pp[3] - pm[3]) / (2 * h),
                                   places=6)

    def test_gradients_sum_to_zero(self):
        _p, _u, grads = self.ls.branching_and_grad([0.0] * 6)
        for j in range(6):
            self.assertAlmostEqual(sum(grads[w][j] for w in WELLS), 0.0,
                                   places=6)

    def test_score_mean_zero_exact(self):
        # E[score] over all paths is exactly zero (horizon truncation
        # included: score of truncated paths still has mean zero).
        factors = [Fraction(2), Fraction(1, 3)] + [Fraction(1)] * 4
        total = [Fraction(0)] * 6
        for path, p, _end in self.ls.enumerate_paths(factors, 7):
            sc = self.ls.score_exact(path, factors)
            for j in range(6):
                total[j] += p * sc[j]
        self.assertEqual(total, [Fraction(0)] * 6)

    def test_mfpt_gradient_finite_difference(self):
        theta = [0.2, 0.0, -0.1, 0.1, 0.0, -0.2]
        _m, grad = self.ls.mfpt_and_grad(theta)
        for j in range(6):
            h = 1e-6
            tp, tm = theta[:], theta[:]
            tp[j] += h
            tm[j] -= h
            fd = (self.ls.mfpt_and_grad(tp)[0]
                  - self.ls.mfpt_and_grad(tm)[0]) / (2 * h)
            self.assertAlmostEqual(grad[j], fd, places=6)


class TestDesign(unittest.TestCase):
    def test_steer_to_target_over_98(self):
        ls = Landscape(dim=12)
        theta, _h = optimise(ls, target_loss(ls, 3), steps=100, lr=0.3)
        probs, _u, _g = ls.branching_and_grad(theta)
        self.assertGreater(probs[3], 0.98)

    def test_budget_limits_steering_low_dim(self):
        ls = Landscape(dim=2)
        theta = optimise_budget(ls, target_loss(ls, 3), budget=1.0)
        probs, _u, _g = ls.branching_and_grad(theta)
        self.assertLess(probs[3], 0.5)
        self.assertLessEqual(math.sqrt(sum(t * t for t in theta)), 1.0 + 1e-9)

    def test_split_prescribed_proportions(self):
        ls = Landscape(dim=12)
        targets = {3: 0.5, 4: 0.3, 5: 0.2}
        theta, _h = optimise_plain(ls, split_loss(ls, targets),
                                   steps=500, lr=1.0)
        probs, _u, _g = ls.branching_and_grad(theta)
        for w, t in targets.items():
            self.assertAlmostEqual(probs[w], t, places=3)

    def test_momentum_overshoots_extreme_split(self):
        ls = Landscape(dim=12)
        targets = {3: 0.9, 4: 0.05, 5: 0.05}
        theta_m, _ = optimise(ls, split_loss(ls, targets), steps=300, lr=0.5)
        theta_p, _ = optimise_plain(ls, split_loss(ls, targets),
                                    steps=500, lr=1.0)
        pm, _, _ = ls.branching_and_grad(theta_m)
        pp, _, _ = ls.branching_and_grad(theta_p)
        self.assertGreater(pm[3], 0.99)
        self.assertAlmostEqual(pp[3], 0.9, places=3)

    def test_ensemble_reuse_ess_decays(self):
        ls = Landscape(dim=6)
        paths = ls.sample_paths([0.0] * 6, 2000, seed=1)
        probs0 = ls.transition_probs([0.0] * 6)
        ess = []
        for scale in (0.2, 1.0, 2.0):
            theta = [scale / math.sqrt(6)] * 6
            probs1 = ls.transition_probs(theta)
            ws = [math.exp(ls.log_path_prob(p, theta, probs1)
                           - ls.log_path_prob(p, [0.0] * 6, probs0))
                  for p, _e in paths]
            ess.append(sum(ws) ** 2 / sum(w * w for w in ws))
        self.assertGreater(ess[0], ess[1])
        self.assertGreater(ess[1], ess[2])

    def test_reweighted_estimate_close_to_true(self):
        ls = Landscape(dim=6)
        paths = ls.sample_paths([0.0] * 6, 8000, seed=2)
        theta = [0.3] * 6
        probs0 = ls.transition_probs([0.0] * 6)
        probs1 = ls.transition_probs(theta)
        ws = [math.exp(ls.log_path_prob(p, theta, probs1)
                       - ls.log_path_prob(p, [0.0] * 6, probs0))
              for p, _e in paths]
        est = (sum(w for w, (_p, e) in zip(ws, paths) if e == 3)
               / sum(ws))
        true, _u, _g = ls.branching_and_grad(theta)
        self.assertAlmostEqual(est, true[3], delta=0.03)

    def test_rare_event_probability(self):
        edges = list(BASE_EDGES)
        edges[4] = (1, 3, Fraction(1, 200))
        ls = Landscape(dim=6, edges=edges)
        probs, _u, _g = ls.branching_and_grad([0.0] * 6)
        self.assertAlmostEqual(probs[3], 0.001994, places=5)

    def test_gauge_invariance(self):
        # Shifting every outgoing edge feature of a state by the same
        # vector leaves all transition probabilities unchanged.
        ls = Landscape(dim=4)
        shifted = []
        for i, (s, _d, _b) in enumerate(ls.edges):
            a = list(ls.features[i])
            if s == 1:
                a[0] += 3
                a[1] -= 2
            shifted.append(tuple(a))
        ls2 = Landscape(dim=4, features=shifted)
        theta = [0.4, -0.7, 0.2, 0.1]
        p1, p2 = ls.transition_probs(theta), ls2.transition_probs(theta)
        for i in p1:
            self.assertAlmostEqual(p1[i], p2[i], places=12)

    def test_sample_paths_end_in_wells(self):
        ls = Landscape(dim=6)
        for _path, end in ls.sample_paths([0.0] * 6, 200, seed=0):
            self.assertIn(end, WELLS)


if __name__ == "__main__":
    unittest.main()
