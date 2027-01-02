"""Continuous levelling on synthetic gravity and turns; no ROS or bags."""

import math
import unittest

import numpy as np

from map_frame import G, LEVEL_MIN_S, LEVEL_WINDOW_S, Plumb, q_inv, q_rotate, q_turn


def walk(bias, *, turns=True, enabled=True, hz=200, seconds=130, rise=.03):
    # A tilted raw frame, a real grade and a constant horizontal velocity.
    # Rotate the instrument independently of the direction of travel.
    up = Plumb(0., turn_bias=enabled)
    gravity = (.02*G, -.01*G, G)
    for i in range(seconds*hz + 1):
        t = i/hz
        if i % hz == 0:
            leg = int(t // 12) if turns and t < 100 else 0
            q = q_turn((0., 0., leg*math.pi/2))
            ax, ay, az = q_rotate(q_inv(q), *gravity)
            ax += bias(leg)
        if i % (hz//10) == 0:
            up.add_pose(t, t, 0., rise*t)
            up.slope(LEVEL_WINDOW_S, LEVEL_MIN_S, centered=True)
        up.add(t, q, ax, ay, az)
    return up


class TurnBiasTest(unittest.TestCase):
    def test_recovers_body_offset_without_removing_real_tilt_or_grade(self):
        up = walk(lambda _: .10)
        self.assertIsNotNone(up.turn_bias.bias)
        np.testing.assert_allclose(up.turn_bias.bias, (.10, 0., 0.), atol=.01)
        got = up.slope(LEVEL_WINDOW_S, centered=True)
        np.testing.assert_allclose(got[:2], (.02, -.01), atol=.001)
        self.assertGreater(up.slope()[0], .03)  # one-shot levelling unchanged
        self.assertAlmostEqual(up.track[-1][3], 3.9)
        accepted = list(up.turn_bias.turns)
        for _ in range(20):
            self.assertIs(up.slope(LEVEL_WINDOW_S, centered=True), got)
        self.assertEqual(len(up.turn_bias.turns), len(accepted))
        self.assertTrue(all(b[0]-a[0] >= 9.9 for a, b in zip(accepted, accepted[1:])))
        up.add_pose(131., 0., 0.)
        self.assertFalse(up.rows)
        self.assertIsNone(up.slope(centered=True))
        up.add_pose(1., 0., 0.)
        self.assertFalse(up.turn_bias.turns)
        self.assertIsNone(up.turn_bias.bias)

    def test_no_calibration_on_straight_sparse_short_or_inconsistent_data(self):
        for options in (dict(turns=False), dict(hz=100), dict(seconds=60), dict(rise=.3)):
            up = walk(lambda _: .1, **options)
            self.assertIsNone(up.turn_bias.bias)
        up = walk(lambda leg: .1 if leg % 2 else -.1)
        self.assertGreaterEqual(len(up.turn_bias.turns), 6)
        self.assertIsNone(up.turn_bias.bias)
        self.assertIsNone(walk(lambda _: .2).turn_bias.bias)

    def test_disable_and_expiry_restore_original_gravity(self):
        disabled = walk(lambda _: .10, enabled=False)
        self.assertIsNone(disabled.turn_bias)
        up = walk(lambda _: .10)
        up.add_pose(800., 0., 0.)
        for i in range(1, 4001):
            t = 800. + i/200
            if i % 20 == 0:
                up.add_pose(t, t-800., 0.)
            up.add(t, (0., 0., 0., 1.), .02*G+.1, -.01*G, G)
        got = up.slope(LEVEL_WINDOW_S, centered=True)
        self.assertIsNone(up.turn_bias.bias)
        self.assertFalse(up.turn_bias.turns)
        np.testing.assert_allclose(got[:2], disabled.slope(LEVEL_WINDOW_S, centered=True)[:2])


if __name__ == "__main__":
    unittest.main()
