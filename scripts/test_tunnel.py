"""Whether what the lidar sees is a tunnel. Needs numpy, so run it in the
container:

    docker exec myview-lidar-bridge-ros bash -c 'cd /opt/myview-relay/scripts && python3 test_tunnel.py'
"""

import math

import numpy as np

from tunnel import Motion, ReturnHeight, StopTrial, Tunnel, _shift, faces, held, scan_held


def wall(rng, a, b, z0, z1, n):
    """n points on the upright wall from a to b (x, y), between heights z0 and z1, a centimetre rough."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = rng.uniform(0.0, 1.0, (n, 1))
    xy = a + u * (b - a)
    out = np.linalg.norm(b - a)
    normal = np.array([-(b - a)[1], (b - a)[0]]) / out
    xy = xy + rng.normal(0.0, 0.01, (n, 1)) * normal
    return np.hstack([xy, rng.uniform(z0, z1, (n, 1))])


def floor(rng, x0, x1, y0, y1, z, n):
    return np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), z + rng.normal(0.0, 0.01, n)])


def tunnel(rng, length=60.0, width=9.0, turned=0.0):
    pts = np.vstack([wall(rng, (-length / 2, width / 2), (length / 2, width / 2), -1.5, 3.0, 6000),
                     wall(rng, (-length / 2, -width / 2), (length / 2, -width / 2), -1.5, 3.0, 6000),
                     floor(rng, -length / 2, length / 2, -width / 2, width / 2, -1.5, 6000)])
    c, s = math.cos(turned), math.sin(turned)
    return pts @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def room(rng, half=4.0):
    return np.vstack([wall(rng, (-half, -half), (half, -half), -1.5, 1.5, 3000),
                      wall(rng, (half, -half), (half, half), -1.5, 1.5, 3000),
                      wall(rng, (half, half), (-half, half), -1.5, 1.5, 3000),
                      wall(rng, (-half, half), (-half, -half), -1.5, 1.5, 3000),
                      floor(rng, -half, half, -half, half, -1.5, 4000)])


LEVEL = np.eye(3)


def test_a_tunnel_holds_the_pose_across_and_not_along():
    rng = np.random.default_rng(1)
    for turned in (0.0, 0.7, -1.2):
        ratio, axis = scan_held(tunnel(rng, turned=turned), LEVEL)
        assert ratio is not None and ratio < 0.02, ratio
        # And the way it does not hold is the tunnel's own, either sense.
        off = (axis - turned + math.pi / 2) % math.pi - math.pi / 2
        assert abs(off) < math.radians(3), (turned, axis)


def test_a_room_holds_it_all_round():
    rng = np.random.default_rng(2)
    ratio, _ = scan_held(room(rng), LEVEL)
    assert ratio > 0.5, ratio


def test_a_tunnel_with_its_end_in_view_is_held():
    rng = np.random.default_rng(3)
    pts = np.vstack([tunnel(rng, length=40.0), wall(rng, (20.0, -4.5), (20.0, 4.5), -1.5, 3.0, 3000)])
    ratio, _ = scan_held(pts, LEVEL)
    assert ratio > Tunnel.OUT, ratio


def test_the_floor_alone_says_nothing():
    rng = np.random.default_rng(4)
    assert scan_held(floor(rng, -20.0, 20.0, -20.0, 20.0, -1.5, 20000), LEVEL) == (None, 0.0)
    assert scan_held(np.zeros((0, 3), np.float32), LEVEL) == (None, 0.0)
    assert held(faces(np.zeros((3, 3)))) == (None, 0.0)


def test_the_scan_is_levelled_by_the_pose():
    # The device carried tipped 40° forward: the floor then faces partly along the tunnel, in its own frame.
    rng = np.random.default_rng(5)
    a = math.radians(40)
    tip = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
    seen = tunnel(rng) @ tip        # world → device: the transpose of the pose applied to each point
    assert scan_held(seen, LEVEL)[0] > 0.1            # not levelled: looks held
    assert scan_held(seen, tip)[0] < 0.02             # levelled by the pose: a tunnel


def test_the_wearer_himself_is_not_a_wall():
    rng = np.random.default_rng(6)
    body = np.column_stack([rng.normal(0.0, 0.003, 2000) + 0.3, rng.uniform(-0.2, 0.2, 2000), rng.uniform(-0.3, 0.1, 2000)])
    ratio, _ = scan_held(np.vstack([tunnel(rng), body]), LEVEL)   # a flat of him 0.3 m off, facing along the tunnel
    assert ratio < 0.02, ratio


def test_in_under_and_out_over_by_the_median_of_five():
    assert (Tunnel.IN, Tunnel.OUT, Tunnel.SCANS) == (0.08, 0.15, 5)
    t = Tunnel()
    for r in (0.03, 0.02, 0.03, 0.07):
        assert not t.add(r)          # not until five were looked at
    assert t.add(0.03) and t.median == 0.03
    assert t.add(0.4) and t.add(0.3)             # a niche, a vehicle parked: two scans of five
    assert t.add(0.10) and t.add(0.12) and t.add(0.14)   # between the two: stays as it was
    for r in (0.2, 0.16):
        assert t.add(r)
    assert not t.add(0.3) and t.median > Tunnel.OUT
    for r in (0.10, 0.12, 0.09, 0.14, 0.11):     # and from outside the same: not in yet
        assert not t.add(r)
    for r in (0.07, 0.06):
        assert not t.add(r)
    assert t.add(0.05)


def test_scans_that_say_nothing_are_no_tunnel():
    t = Tunnel()
    for _ in range(5):
        t.add(0.02)
    assert t.inside
    assert t.sure
    for k in range(3):
        t.add(None)                  # an open yard: too little seen to say
    assert not t.inside and not t.sure and t.median == 1.0
    for k in range(5):
        t.add(0.5)
    assert t.sure and t.median == 0.5


def test_height_scatter_cannot_turn_a_small_median_into_a_correction():
    # Both windows pass the original 55 cm range and 10 cm bias gates.
    for sign in (-1, 1):
        noisy = [sign*z for z in (-0.10, -0.05, 0.10, 0.18, 0.25, 0.30)]
        stable = [sign*z for z in (0.11, 0.12, 0.14, 0.14, 0.15, 0.16)]
        assert ReturnHeight._correction(noisy) == 0
        assert abs(ReturnHeight._correction(stable)-sign*0.014) < 1e-9


def test_reverse_traversal_preserves_grade_and_lateral_height():
    # A 3% downhill grade, the return sidewalk 30 cm higher. Raw coordinates
    # tilted 10 degrees and the levelled map accumulating 1 m of drift.
    rot = np.array([[1, 0, 0], [0, math.cos(0.175), -math.sin(0.175)],
                    [0, math.sin(0.175), math.cos(0.175)]])
    up = rot[:, 2]
    height = ReturnHeight()
    for i in range(1001):
        x = i/10
        assert height.add(x, rot @ [x, 0, -0.03*x], up, -0.03*x) == 0
    correction = 0
    for i in range(1001):
        x = 100-i/10
        truth = -0.03*x + 0.3
        dz = height.add(170+i/10, rot @ [x, 4, truth], up, truth-1+correction)
        assert abs(dz) <= 0.00401
        correction += dz
    assert 0.85 < correction < 1.1, correction


def test_do_not_match_different_levels_or_unrelated_tracks():
    for y, z, gap, reverse in [(0, 2.5, 10, True), (8, 0, 10, True), (1, 0, 95, True), (1, 0, 10, False)]:
        height = ReturnHeight()
        for i in range(501):
            height.add(i/10, (i/10, 0, 0), (0, 0, 1), 0)
        for i in range(501):
            x = 50-i/10 if reverse else i/10
            assert height.add(50+gap+i/10, (x, y, z), (0, 0, 1), 1.5) == 0


def test_same_direction_height_conflict_is_only_a_warning():
    for sign in (1, -1):
        h = ReturnHeight()
        up = (0, 0, 1)
        for i in range(401):
            h.add(i/10, (i/10, 0, i*0.004), up, i*0.004)
        # The second pass has a 30 cm real sidewalk step, the same 4%
        # grade, and a temporary 80 cm output offset. No reverse links.
        for i in range(201):
            z = 0.3 + i*0.004
            bias = 0.8*sign if 60 <= i < 120 else 0
            assert h.add(60+i/10, (i/10, 1, z), up, z+bias) == 0
            assert h.link is None
            assert h.check.conflict == (80 <= i < 140), (i, h.check.votes)


def test_height_warning_rejects_stationary_stacked_and_unstable_matches():
    up = (0, 0, 1)
    for kind in ("stationary", "stacked", "parallel", "noise", "tilt", "single"):
        h = ReturnHeight()
        for i in range(401):
            h.add(i/10, (i/10, 0, 0), up, 0)
        for i in range(201):
            x = 10 if kind == "stationary" else i/10
            y, z = (4 if kind == "parallel" else 1), (2.5 if kind == "stacked" else 0)
            bias = (-1)**(i//10) if kind == "noise" else int(i == 100) if kind == "single" else 1
            normal = (0.1, 0, math.sqrt(0.99)) if kind == "tilt" else up
            h.add(60+i/10, (x, y, z), normal, z+bias)
            assert not h.check.conflict, kind


def test_no_height_correction_while_stationary_or_across_a_time_reset():
    h = ReturnHeight()
    for i in range(601):
        h.add(i/10, (i/10, 0, 0), (0, 0, 1), 0)
    for i in range(301):
        h.add(70+i/10, (60-i/10, 0, 0), (0, 0, 1), -1.0)
    assert h.rate > 0
    for i in range(1, 101):
        dz = h.add(100+i/10, (30, 0, 0), (0, 0, 1), -1.0)
        if i >= 40:
            assert dz == 0
    assert h.add(0, (30, 0, 0), (0, 0, 1), -1.0) == 0
    assert len(h.track) == 1 and not h.matches and not h.check.conflict and not h.check.votes


def test_weak_wall_peaks_can_only_bridge_a_confirmed_stop():
    trial = StopTrial()
    strong = (0.1, 0.4, 0.2)
    weak = (0.1, 0.24, 0.11)
    # A bright patch moving with the scanner, no unique off-centre peak.
    for k in range(8):
        assert not trial.vote(k/2, None, 0.1, None, strong, 0.10)
    trial = StopTrial()
    assert not trial.vote(0, None, 0.1, strong, strong, 0.3)
    assert not trial.vote(0.5, None, None, weak, weak, 0.1)
    assert trial.vote(1, None, 0.1, strong, strong, 0.3)
    assert trial.vote(1.5, None, None, weak, weak, 0.1)
    assert trial.vote(2, None, None, None, weak, 0.1)
    assert trial.vote(2.5, None, None, None, None, 0.0)  # one missed pair
    assert not trial.vote(3, None, None, None, None, 0.0)
    assert not trial.vote(3.5, None, None, None, weak, 0.1)
    assert not trial.vote(5.5, None, None, None, weak, 0.1)
    for k in range(3):
        stopped = trial.vote(6+k/2, None, 0.1, strong, strong, 0.3)
    assert stopped
    assert not trial.vote(7.5, 1.5, 0.1, strong, strong, 0.3)
    assert trial.confirmed is None


def test_trial_does_not_change_the_motion_measurement():
    rng = np.random.default_rng(22)
    xyz = tunnel(rng)
    normals = faces(xyz)
    r = rng.integers(5, 100, len(xyz), dtype=np.uint8)
    original, recording = Motion(), Motion()
    for i in range(18):
        points = xyz - (max(i-9, 0)*0.6, 0, 0.04*(-1)**i)
        result = original.add(i/2, points, r, normals)
        assert result == recording.add(i/2, points, r, normals, record=True)
        assert original.trial_still is None
        if i == 9:
            assert recording.trial_still
    assert not recording.trial_still


def test_texture_confirms_in_place_then_releases_on_travel_in_either_direction():
    rng = np.random.default_rng(11)
    points = tunnel(rng)
    normals = faces(points)
    r = rng.integers(5, 100, len(points), dtype=np.uint8)
    for sign in (1, -1):
        motion = Motion()
        for i in range(10):
            # A periodic vertical bob, without any longitudinal travel.
            still, speed = motion.add(i * 0.5, points + (0, 0, 0.05 * (-1)**i), r, normals)
            assert still == (i >= 6)
            if i >= 4:
                assert speed == 0
        for i in range(1, 8):
            still, speed = motion.add(4.5 + 0.5 * i, points - (sign * i * 0.6, 0, 0), r, normals)
            assert not still
        assert speed is not None and abs(speed - 1.2) < 0.1


def test_missing_or_repeating_texture_does_not_mean_still():
    rng = np.random.default_rng(12)
    points = tunnel(rng)
    normals = faces(points)
    motion = Motion()
    for i in range(10):
        assert motion.add(i * 0.5, points, np.full(len(points), 33, np.uint8), normals) == (False, None)
    repeats = np.tile([0., 0., 0., 1.], (16, 70))
    assert _shift(repeats, repeats, 0.25, 0.12) is None


def test_reflectors_can_measure_motion_but_not_prove_a_stop_alone():
    rng = np.random.default_rng(13)
    points = tunnel(rng)
    normals = faces(points)
    reflectors = np.repeat([[5., 4.5, 1.], [-6., -4.5, 1.5], [9., -4.5, 2.]], 12, axis=0)
    points = np.vstack([points, reflectors])
    r = np.zeros(len(points), np.uint8)
    r[-len(reflectors):] = 255
    motion = Motion()
    for i in range(10):
        still, speed = motion.add(i * 0.5, points, r, normals)
        assert not still
    for i in range(1, 5):
        still, speed = motion.add(4.5 + i * 0.5, points - (0.5*i, 0., 0.), r, normals)
    assert not still and abs(speed - 1.0) < 0.1


def test_scan_gaps_and_lost_geometry_clear_the_motion_history():
    rng = np.random.default_rng(14)
    points = tunnel(rng)
    normals = faces(points)
    r = rng.integers(5, 100, len(points), dtype=np.uint8)
    motion = Motion()
    for i in range(10):
        still, _ = motion.add(i * 0.5, points, r, normals)
    assert still
    for t in (10., 2.):
        assert motion.add(t, points, r, normals) == (False, None)
    assert motion.add(2.5, points, r, np.empty((0, 3))) == (False, None)
    assert not motion.scans


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
