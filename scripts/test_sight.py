"""Whether the lidar sees, the wearer's steps, and finding a place again all
the way round. Needs numpy, so run it in the container:

    docker exec myview-lidar-bridge-ros bash -c 'cd /opt/myview-relay/scripts && python3 test_sight.py'
"""

import math

import numpy as np

from sight import BLIND_M, Paces, Sight, ViewGuard, far_points, find_wide, range_counts


def test_points_nearer_than_point_lio_takes_do_not_count():
    xyz = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1], [0.3, 0.3, 0.2], [0.3, 0.3, 0.3], [4.0, -2.0, 1.0]], np.float32)
    assert far_points(xyz) == 2      # 0.52 m and 4.6 m; the beam that came back from nowhere is at 0
    assert far_points(xyz[:0]) == 0
    assert range_counts([[r, 0, 0] for r in (0, 0.5, 1.9, 2, np.inf, np.nan)]) == (3, 1)
    assert range_counts(xyz, require_finite=True) == (2, 1)
    assert range_counts(xyz[:0], require_finite=True) == (0, 0)
    assert range_counts([[np.nan, 0, 0], [2, 0, 0]], require_finite=True) is None
    assert abs(BLIND_M - 0.5) < 1e-9   # as Point-LIO's own (config/mid360.yaml: blind)


def test_range_counts_excludes_invalid_and_overflowing_ranges_at_both_thresholds():
    bad = [np.nan, np.inf, -np.inf, np.finfo(np.float32).max]
    below = np.nextafter(np.array([.5, 2.], np.float32), np.float32(0))
    xyz = np.zeros((8, 3), np.float32)
    xyz[::2, 0] = bad
    xyz[1::2, 0] = [below[0], .5, below[1], 2.]
    xyz.setflags(write=False)
    with np.errstate(over="ignore", invalid="ignore"):
        assert range_counts(xyz, require_finite=True) is None
        assert range_counts(xyz[::-1]) == (3, 1)
        assert range_counts(xyz[::2]) == (0, 0)
        assert range_counts(xyz[1::2], require_finite=True) == (3, 1)


def scans(sight, t, counts):
    said = []
    for n in counts:
        t += 0.1
        e = sight.add(t, n)
        if e:
            said.append((round(t, 1), e))
    return t, said


def test_the_way_into_smoke_and_out_of_it_as_recorded():
    # Scan by scan, the second stay of 2026-12-20: through the door, and out again 64 s later.
    s = Sight()
    t, said = scans(s, 0.0, [7167, 6683, 6291, 6318, 6010, 5638, 5888, 5463, 4715, 4580, 4391, 3602, 3193, 2498,
                             1165, 193, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert said == [(2.0, "blind")] and s.blind, said       # half a second after the last scan that was a view
    assert abs(s.good_t - 1.4) < 1e-6                        # the 2498
    t, said = scans(s, t, [0] * 600)
    assert said == []
    t, said = scans(s, t, [2438, 2164, 2442, 3035, 3335, 4251, 5203, 6128, 6810, 6895, 7312, 7255])
    assert said == [(round(62.6 + 1.0, 1), "sees")] and not s.blind, said


def test_a_thinning_of_the_smoke_is_not_a_view():
    # The first stay: a few hundred points at 1–2 m for seconds at a time, once 3000 for a moment.
    s = Sight()
    t, said = scans(s, 0.0, [9000] * 5 + [100] * 6)
    assert said[-1][1] == "blind"
    t, said = scans(s, t, [400] * 30 + [0] * 20 + [1200] * 27 + [0] * 10 + [3400] * 6 + [200] * 10)
    assert said == [] and s.blind
    t, said = scans(s, t, [1600] * 10)
    assert [e for _, e in said] == ["sees"]


def test_few_points_in_clear_air_are_still_a_view():
    # The fewest there were in clear air: 1322 (that day), 1804 (a lift lined with steel, earlier).
    s = Sight()
    t, said = scans(s, 0.0, [12000] * 10 + [1322] * 50 + [1804] * 50 + [400] * 3 + [5000] * 5)
    assert said == [] and not s.blind
    guard = ViewGuard()
    for i in range(50):
        assert guard.add(i/10, 1322, 1300) == "clear"


def test_scans_lost_are_not_scans_that_saw_nothing():
    s = Sight()
    t, said = scans(s, 0.0, [9000] * 5 + [0] * 4)
    t, more = scans(s, t + 5.0, [0] * 4)      # the cable: four before it and four after are no five running
    assert said + more == [] and not s.blind
    t, more = scans(s, t, [0])
    assert [e for _, e in more] == ["blind"]


def test_duplicate_scans_cannot_enter_or_leave_smoke():
    s = Sight()
    for _ in range(20):
        assert s.add(1, 0) is None
    assert not s.blind and s.n == 1
    scans(s, 1, [0]*4)
    assert s.blind
    for _ in range(20):
        assert s.add(1.5, 3000) is None
    assert s.add(float("nan"), 3000) is None and s.n == 1 and s.blind


def test_near_curtain_is_not_a_good_view_and_recovery_must_be_continuous():
    guard = ViewGuard()
    for i in range(20):
        assert guard.add(i/10, 9000, 7000) == "clear"
    for i in range(20, 70):
        assert guard.add(i/10, 8500, 80) == ("clear" if i < 22 else "obstructed")
    for _ in range(20):
        assert guard.add(7, 9000, 7000) == "settling"
    assert guard.add(7.1, 8500, 80) == "obstructed"
    for i in range(72, 81):
        assert guard.add(i/10, 9000, 7000) == "settling"
    # No promoting after the missing scans; a smaller room with
    # sustained distant support can still recover.
    for i in range(90, 100):
        assert guard.add(i/10, 4000, 550) == ("settling" if i < 99 else "clear")
    assert guard.add(1, 4000, 550) == "settling"
    for i in range(1, 12):
        assert guard.add(1+i/100, 4000, 550) == "settling"


def walk(p, seconds, pace_hz, swing_g, t=0.0):
    """The accelerometer's length on a wearer walking: once up and down a step."""
    for i in range(int(seconds * 200)):
        t += 0.005
        p.add(t, 9.81 * (1.0 + 0.5 * swing_g * math.sin(2 * math.pi * pace_hz * t)))
    return t


def test_steps_are_counted_and_standing_is_none():
    p = Paces()
    t = walk(p, 20.0, 0.0, 0.0)
    assert p.n == 0 and p.m == 0.0
    t = walk(p, 30.0, 1.8, 0.7, t)            # a brisk walk: 1.8 steps a second
    assert 51 <= p.n <= 55, p.n
    brisk = p.m / p.n
    assert 0.55 < brisk < 0.8, brisk           # 0.68 m a step in the recording
    n, m = p.n, p.m
    t = walk(p, 30.0, 1.4, 0.2, t)            # groping about: slower and softer
    assert 40 <= p.n - n <= 44 and 0.2 < (p.m - m) / (p.n - n) < brisk - 0.2, (p.n - n, p.m - m)
    n = p.n
    walk(p, 10.0, 1.8, 0.03, t)               # a tremor is no walk
    assert p.n == n


def test_step_filter_caps_fast_gain_and_keeps_the_trough_until_the_next_step():
    p = Paces()
    p.add(0., 10.)
    p.add(.125, 8.)  # Longer than the fast filter time, shorter than a gap.
    assert (p.fast, p.slow, p.lo, p.hi) == (8., 9.75, -1.75, 0.)
    assert p.armed and p.n == 0
    p.add(.125, 12.)  # A duplicate timestamp has zero gain.
    assert (p.fast, p.slow, p.lo, p.hi) == (8., 9.75, -1.75, 0.)
    p.add(.25, 12.)
    assert (p.fast, p.slow) == (12., 10.03125)
    assert p.n == 1 and not p.armed and p.hi == p.lo == 1.96875
    assert p.m == .97 * ((1.96875 + 1.75) / p.G) ** .6


def test_samples_lost_count_no_step():
    p = Paces()
    t = walk(p, 5.0, 1.8, 0.5)
    n = p.n
    p.add(t + 3.0, 14.0)                       # after a gap, whatever it reads
    p.add(t + 3.005, 14.0)
    assert p.n == n


def yard(rng):
    """Walls about a yard with a building to one side: nothing in it is like anything else in it."""
    segs = [((0, 0), (30, 0)), ((30, 0), (30, 12)), ((30, 12), (22, 12)), ((22, 12), (22, 20)), ((22, 20), (0, 20)),
            ((0, 20), (0, 0)), ((8, 6), (14, 6)), ((14, 6), (14, 9)), ((-20, -8), (-20, 25)), ((-20, 25), (-5, 30)),
            ((40, -5), (40, 30)), ((-10, -12), (25, -15))]
    pts = []
    for (ax, ay), (bx, by) in segs:
        n = int(40 * math.hypot(bx - ax, by - ay))
        u = rng.random(n)
        pts.append(np.stack([ax + (bx - ax) * u, ay + (by - ay) * u], axis=1) + rng.normal(0, 0.02, (n, 2)))
    return np.concatenate(pts)


def seen_from(world, at, reach=14.0):
    return world[np.hypot(world[:, 0] - at[0], world[:, 1] - at[1]) < reach]


def laid(new, yaw, pivot, d):
    c, s = math.cos(yaw), math.sin(yaw)
    return (new - pivot) @ np.array([[c, s], [-s, c]]) + pivot + d


def test_a_place_is_found_again_whichever_way_the_device_faces_and_however_far_off_it_is_taken_to_be():
    rng = np.random.default_rng(3)
    world = yard(rng)
    truly = np.array([6.0, 12.0])
    for turned, off in ((100.0, (-9.0, 14.0)), (-35.0, (20.0, -3.0)), (181.0, (0.5, 0.5))):
        # What is seen at `truly`, drawn as if the device stood `off` from there, turned by so much.
        taken = truly + off
        new = laid(seen_from(world, truly), math.radians(turned), truly, off)
        found = find_wide(world, new, taken, reach_m=30.0)
        share, yaw, dx, dy = found[0]
        back = laid(new, yaw, taken, (dx, dy))
        err = np.abs(back - seen_from(world, truly)).max()
        assert share > 0.8 and err < 1.0, (turned, off, found[0], err)      # to a cell or two of the coarse grid
        assert abs((math.degrees(yaw) + turned + 180) % 360 - 180) <= 1.5 + 1e-6
        # And nowhere else is near as good.
        assert len(found) > 1 and found[1][0] < share - 0.2, found[:2]


def test_no_further_than_it_may_be():
    rng = np.random.default_rng(4)
    world = yard(rng)
    truly = np.array([6.0, 12.0])
    new = laid(seen_from(world, truly), 0.3, truly, (25.0, 0.0))
    found = find_wide(world, new, truly + (25.0, 0.0), reach_m=10.0)
    assert all(math.hypot(dx, dy) <= 10.5 for _, _, dx, dy in found)
    assert not found or found[0][0] < 0.6, found[:1]


def test_one_wide_peak_cannot_hide_a_similar_wing_at_the_same_heading():
    # The first four perfect shifts all describe the same place. A second
    # place shares nine walls out of ten, inside the 12-point ambiguity gap.
    new = np.array([(0, y) for y in (-19, -17, -14, -10, -5, 1, 5, 8, 13, 19)]) + 0.25
    old = np.vstack([new + (x, y) for x in (0, 1) for y in (0, 1)] + [new[:-1] + (8, 0)])
    found = find_wide(old, new, (0, 0), 8, view_m=20, cell=1, step_deg=360)
    assert found[0][0] == 1 and found[1] == (0.9, 0.0, 8.0, 0.0), found


def test_wide_partial_fft_matches_direct_wall_votes_at_both_edges():
    # Odd FFT size; signed shifts, duplicate returns and half-weight neighbours.
    rng = np.random.default_rng(18)
    old = rng.uniform(-12, 12, (90, 2))
    new = np.array([[-5.99, 0], [5.99, 0], [0, -5.99], [0, 5.99], [0, 5.99], [1, -2]])
    cells = set(map(tuple, np.floor(old).astype(int)))
    near = {(x+i, y+j) for x, y in cells for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    seen = set(map(tuple, np.floor(new).astype(int)))
    expect = {}
    for dx in range(-5, 6):
        for dy in range(-5, 6):
            if math.hypot(dx, dy) > 6:
                continue
            moved = {(x+dx, y+dy) for x, y in seen}
            votes = len(cells & moved) + 0.5 * len((near - cells) & moved)
            if votes:
                expect[dx, dy] = votes / len(seen)
    found = find_wide(old, new, (0, 0), 5, view_m=6, cell=1, step_deg=360, most=121, apart_m=0)
    assert {(x, y): share for share, _, x, y in found} == expect


def test_wide_zero_reach_has_only_one_shift_and_no_spurious_match():
    new = np.array([[0.2, 0.2]])
    assert find_wide(new, new, (0, 0), 0, step_deg=360) == [(1.0, 0.0, 0.0, 0.0)]
    assert find_wide(new + 3, new, (0, 0), 0, step_deg=360) == []


def test_nothing_seen_or_nothing_drawn_is_nothing_found():
    rng = np.random.default_rng(5)
    world = yard(rng)
    assert find_wide(world, np.zeros((0, 2)), (0.0, 0.0), 20.0) == []
    assert find_wide(np.zeros((0, 2)), world, (0.0, 0.0), 20.0) == []


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
