"""Synthetic walks with known displacement. Run with python3 test_smoke_stairs.py."""
import math
import unittest

from smoke_stairs import StairEvidence


def walk(direction, stepping=True, jolt=False, gap=False):
    # Two 1.5 m flights, a landing, 2 footsteps/s and a constant bias.
    # Each half has zero velocity at its ends, integral of velocity = 1.5 m.
    for i in range(1, 7001):
        t = i/200
        if gap and 13 <= t < 13.1:
            continue
        up = 9.81 + 0.06 + math.sin(4*math.pi*t)
        for start in (7, 15):
            x = t-start
            if 0 <= x < 7:
                up += direction*1.5*2*math.pi/49 * math.sin(2*math.pi*x/7)
        if jolt and i == 2800:
            up += 24
        yield t, up, stepping and i % 100 == 0


def replay(*args, **kwargs):
    v = StairEvidence(0)
    for sample in walk(*args, **kwargs):
        v.add(*sample)
    v.flush()
    v.flush()  # repeated reporting must not count a flight again
    return v


class TestStairs(unittest.TestCase):
    def test_both_directions(self):
        for direction in (1, -1):
            event, = replay(direction).events
            self.assertAlmostEqual(event["dz"], 3*direction, delta=0.25)
            self.assertLess(event["start"], 8)
            self.assertGreater(event["end"], 21)
            self.assertTrue(event["low"] <= abs(event["dz"]) <= event["high"])

    def test_straight_stair_without_a_landing(self):
        for height, duration in [(2.5, 8), (-3, 14)]:
            v = StairEvidence(0)
            for i in range(1, 7001):
                t = i/200
                up = 9.81 + math.sin(4*math.pi*t)
                phase = (t-9)/duration
                if 0 < phase < 1:
                    up += height*2*math.pi/duration**2 * math.sin(2*math.pi*phase)
                v.add(t, up, i % 100 == 0)
            event, = v.events
            self.assertAlmostEqual(event["dz"], height, delta=0.25)

    def test_no_stairs(self):
        self.assertFalse(replay(0).events)
        self.assertFalse(replay(1, stepping=False).events)
        self.assertFalse(replay(1, jolt=True).events)

    def test_discontinuity(self):
        v = replay(-1, gap=True)
        self.assertTrue(v.lost)
        self.assertFalse(v.events)
        for t, up in [(-1, 9.81), (0.005, math.nan)]:
            v = StairEvidence(0)
            v.add(t, up, False)
            self.assertTrue(v.lost)

    def test_overlapping_opposite_directions_are_not_a_flight(self):
        v = StairEvidence(0)
        v.pending = [(4, 21, dz, 1.7, 3.5, 26, 0.1) for dz in (2.7, -2.4, 2.8)]
        v.pending.append((4, 22, 2.6, 1.6, 3.1, 28, 0.1))
        v.flush()
        self.assertFalse(v.events)


if __name__ == "__main__":
    unittest.main()
