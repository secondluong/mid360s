"""Whether what the lidar sees is a tunnel. Needs numpy, so run it in the
container:

    docker exec myview-lidar-bridge-ros bash -c 'cd /opt/myview-relay/scripts && python3 test_tunnel.py'
"""

import math

import numpy as np

from tunnel import Motion, Tunnel, _shift, faces, held, scan_held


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
