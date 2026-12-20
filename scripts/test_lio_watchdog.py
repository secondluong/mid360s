#!/usr/bin/env python3
"""Tests for lio_watchdog.py: python3 scripts/test_lio_watchdog.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lio_watchdog as w


def said(poses):
    """Point-LIO's poses as (seconds, x): what on_odom keeps."""
    w.samples.clear()
    w.samples.extend((t, x, 0.0, 0.0) for t, x in poses)


def test_a_walk_is_a_walk_and_a_runaway_is_seen():
    said([(100.0 + 0.1 * i, 0.12 * i) for i in range(20)])
    speed, rng = w.speed_and_range(at=101.95)
    assert abs(speed - 1.2) < 0.01 and abs(rng - 2.28) < 0.01
    said([(100.0 + 0.1 * i, 40.0 * i) for i in range(20)])
    speed, rng = w.speed_and_range(at=101.95)
    assert speed > 300 and rng > 700


def test_too_little_said_is_not_judged():
    said([])
    assert w.speed_and_range(at=100.0) == (None, None)
    said([(100.0, 0.0)])
    assert w.speed_and_range(at=100.0) == (None, None)
    said([(100.0, 0.0), (100.1, 50.0), (100.2, 100.0)])     # a third of a second is no speed
    assert w.speed_and_range(at=100.2) == (None, None)


def test_what_a_point_lio_said_before_it_fell_silent_is_not_held_against_the_next():
    # It ran away and was killed by another (or in smoke said this much and no more).
    said([(100.0 + 0.1 * i, 40.0 * i) for i in range(20)])
    assert w.speed_and_range(at=102.0)[0] > 300              # while it says it
    for later in (103.5, 104.5, 105.5, 130.0):               # read again every second: nothing new, nothing known
        assert w.speed_and_range(at=later) == (None, None), later
    # The next one starts where every Point-LIO starts; the old poses are dropped by on_odom (2 s).
    said([(106.0 + 0.1 * i, 0.001 * i) for i in range(20)])
    speed, rng = w.speed_and_range(at=108.0)
    assert speed < 0.1 and rng < 0.1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
