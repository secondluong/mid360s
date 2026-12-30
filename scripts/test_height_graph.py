"""Offline vertical graph, including cases where doing nothing is correct."""

import unittest

import numpy as np

from height_graph import Keyframe, _folds, _link_weights, _prior, _solve, adjust, segments


def route(drift, curb=0.0):
    # 3% grade, 200 m out, 20 s at the turn, back on another sidewalk.
    # Vary the clock around CSV rounding boundaries.
    t = np.arange(421) * 1.00031
    keys = []
    for k, stamp in enumerate(t):
        x = min(k, 200, 420-k)
        back = k > 220
        z = -0.03*x + (curb if back else 0.) + drift*min(k, 420)/420
        linked = k >= 240
        keys.append(Keyframe(stamp, x, 2.*back, z, t[x] if linked else stamp, curb if linked else 0.))
    return keys


class HeightGraphTest(unittest.TestCase):
    def test_compact_fit_matches_dense_fit_even_for_shared_knots(self):
        rng = np.random.default_rng(39)
        for n, length in ((6, 60.), (17, 166.3), (192, 3400.)):
            spacing = length/n
            knots = np.linspace(0, length, n+1)
            s = np.sort(np.r_[knots, knots, rng.uniform(0, length, 200)])
            i = np.arange(1, len(s))
            j = i-1
            j[::2] //= 2  # mix long links, adjacent points and halts
            target = rng.normal(0., .2, len(i))
            basis = np.maximum(0., 1-np.abs(s[:, None]-knots[1:])/spacing)
            rows = basis[i]-basis[j]
            steps = np.eye(n)-np.eye(n, k=-1)
            prior = (20/spacing)**2 * (steps.T @ steps) + .32**2 * np.eye(n)
            expected = np.zeros(n)
            for _ in range(4):
                weight = .1/np.maximum(.1, np.abs(rows @ expected-target))
                expected = np.linalg.solve((rows.T*weight) @ rows + prior,
                                           rows.T @ (weight*target))
            cols, coeff = _link_weights(s, i, j, knots)
            fit = _solve(cols, coeff, target, _prior(n, spacing))
            self.assertEqual(fit[0], 0.)
            np.testing.assert_allclose(np.interp(s, knots, fit), basis @ expected,
                                       rtol=0., atol=1e-11)

    def test_robust_correction_preserves_grade_and_an_actual_step_up(self):
        keys = route(0.24, 0.30)
        keys[321] = keys[321]._replace(dz=-0.65)  # one false correspondence
        original = list(keys)
        result = adjust(keys)
        self.assertEqual(keys, original)
        self.assertEqual(result.reason, "candidate")
        self.assertLess(result.after[0], result.before[0])
        self.assertLess(result.after[1], result.before[1])
        self.assertEqual(result.offset[0], 0)
        self.assertTrue(np.all(result.offset[200:221] == result.offset[200]))
        self.assertLessEqual(np.abs(np.diff(result.offset)).max(), 0.011)
        corrected = [p.z+d for p, d in zip(keys, result.offset)]
        self.assertAlmostEqual(corrected[-1]-corrected[0], 0.30, delta=0.06)
        self.assertAlmostEqual(corrected[200], -6., delta=0.15)

    def test_opposing_measures_require_review(self):
        result = adjust(route(-0.20, 0.40))
        self.assertEqual(result.reason, "review")
        self.assertLess(result.after[0], result.before[0])

    def test_repeated_visits_do_not_create_independent_references(self):
        keys = route(.2)
        # Three reverse passes over the same 25 references, spanning 72 s.
        for k in range(240, 421):
            x = abs((k-240) % 48-24)*3
            ref = keys[x].t if (k-240) % 48 <= 24 else keys[k].t
            keys[k] = keys[k]._replace(x=x, ref=ref)
        result = adjust(keys)
        self.assertGreater(result.links, 30)
        self.assertEqual(result.reason, "insufficient")
        self.assertFalse(result.offset.any())

    def test_validation_excludes_shared_endpoints_in_either_role(self):
        t = np.arange(421, dtype=float)
        i, j = np.arange(240, 421), np.arange(180, -1, -1)
        j[35], j[65], j[95] = j[0], i[35], i[0]
        coverage = np.zeros(len(i), dtype=int)
        for train, test in _folds(t, i, j):
            coverage += test
            self.assertGreaterEqual(train.sum(), 10)
            fitted = set(i[train]) | set(j[train])
            held = set(i[test]) | set(j[test])
            self.assertTrue(fitted.isdisjoint(held))
            self.assertGreaterEqual(np.abs(i[train, None]-i[test]).min(), 13)
        self.assertTrue(np.all(coverage == 1))

    def test_missing_links_no_drift_or_excessive_drift_do_not_move_the_track(self):
        for keys, expected in [(route(0.0, 0.3), "no_gain"), (route(2.), "limit"),
                               (route(0.2)[:260], "insufficient"),
                               (route(0.2)[240:], "insufficient")]:
            with self.subTest(expected=expected):
                result = adjust(keys)
                self.assertEqual(result.reason, expected)
                self.assertFalse(result.offset.any())

    def test_csv_reference_precision_and_segmentation(self):
        lines = ["# t0=1", "o,0,0,0,0,0"]
        for p in route(0.18):
            lines.append("g1,%.4f,map-A,1,0,%g,%g,%g,%.4f,%g" %
                         (p.t, p.x, p.y, p.z, p.t-p.ref, p.dz))
        for t, name, instance, reset in [(421, "A", 1, 1), (422, "A", 2, 0),
                                         (423, "B", 2, 0), (100, "B", 2, 0),
                                         (191, "B", 2, 0)]:
            lines.append("g1,%d,map-%s,%d,%d,0,0,0,0,0" % (t, name, instance, reset))
        parts = list(segments(lines))
        self.assertEqual([len(keys) for _, keys in parts], [421, 1, 1, 1, 1, 1])
        self.assertEqual(adjust(parts[0][1]).links, 181)
        with self.assertRaises(ValueError):
            list(segments(["o,0,0,0,0,0"]))
        with self.assertRaises(ValueError):
            adjust([Keyframe(0, 0, 0, float("nan"), 0, 0)])


if __name__ == "__main__":
    unittest.main()
