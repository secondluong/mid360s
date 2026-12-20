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


def runs_away(watch, uri, since, seconds, tick_at=0.95):
    """Point-LIO at uri says poses 40 m apart for so long; read once a second. What the watchdog made of each."""
    out = []
    for k in range(seconds):
        for i in range(10):
            w.samples.append((since + k + 0.1 * i, 40.0 * (10 * k + i), 0.0, 0.0))
        out.append(watch.tick(since + k + tick_at, uri))
    return out


def test_a_point_lio_that_runs_away_for_three_seconds_is_restarted_and_then_left_for_a_while():
    w.samples.clear()
    watch = w.Watch(100.0 - w.COOLDOWN_S)
    assert watch.tick(100.0, "http://board:41001/") is None            # there it is
    assert runs_away(watch, "http://board:41001/", 101.0, 3) == [None, None, "400 m/s for 3s"]
    assert len(w.samples) == 0
    assert runs_away(watch, "http://board:41001/", 104.0, 1) == [None]        # asked to go, and still saying so
    assert watch.tick(105.5, "http://board:41002/") is None            # the next one
    assert runs_away(watch, "http://board:41002/", 106.0, 10) == [None] * 10   # has COOLDOWN_S to find its feet


def test_what_one_point_lio_said_is_not_held_against_the_one_started_in_its_place():
    """map_frame.py restarts it as a lift car slows, two seconds into its running away; the next is up 0.6 s
    later, before the poses left behind have gone stale."""
    w.samples.clear()
    watch = w.Watch(100.0 - w.COOLDOWN_S)
    assert watch.tick(100.0, "http://board:41001/") is None
    assert runs_away(watch, "http://board:41001/", 101.0, 2, tick_at=0.3) == [None, None]
    assert watch.hits == 2
    # Gone at 103.0, the next registered by 103.3: read at 103.3, the last pose is 0.4 s old and 40 m/s.
    assert w.speed_and_range(at=103.3)[0] > 300
    assert watch.tick(103.3, "http://board:41002/") is None
    assert watch.hits == 0 and len(w.samples) == 0


def test_with_no_point_lio_running_nothing_is_judged():
    w.samples.clear()
    watch = w.Watch(100.0 - w.COOLDOWN_S)
    assert watch.tick(100.0, "http://board:41001/") is None
    assert runs_away(watch, "http://board:41001/", 101.0, 2) == [None, None]
    assert watch.tick(103.0, None) is None and watch.hits == 0          # it has gone
    assert watch.tick(104.0, None) is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
