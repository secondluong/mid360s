"""Whether what the lidar sees is a tunnel. Needs numpy, so run it in the
container:

    docker exec myview-lidar-bridge-ros bash -c 'cd /opt/myview-relay/scripts && python3 test_tunnel.py'
"""

import math

import numpy as np

from tunnel import (FLAT_M, WIDE_M, Motion, OpenRevisit, ReturnHeight, StopTrial, Tunnel,
                    _cell_groups, _level_scan, _peak, _plane_candidates, _project_scan, _scan_basis,
                    _shift, _spread_support, _texture,
                    faces, held, scan_faces, scan_held)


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


def test_cell_groups_match_sorted_coordinates_across_dense_and_sparse_scans():
    rng = np.random.default_rng(28)
    # Include holes, repeated cells, negative coordinates and grid boundaries.
    xyz = rng.uniform(-3., 3., (1024, 6))[:, ::2]
    xyz[:4] = [[0., 0., 0.], [-1., 0., 1.], [-.001, -.5, .5], [0., 0., 0.]]
    for points in (xyz, xyz.astype(np.float32), xyz[::30], xyz[:1],
                   np.vstack([xyz, [5000., -2000., 1.]]),
                   np.array([[0., 0., 0.], [2.**21, 0., 0.], [0., 2.**21, 2.**21]])):
        for cell in (1., .5):
            coords = np.floor(points / cell).astype(np.int64)
            _, expected, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
            inv, actual = _cell_groups(points, cell)
            np.testing.assert_array_equal(inv, expected.reshape(-1))
            np.testing.assert_array_equal(actual, counts)


def test_cell_groups_floor_either_side_of_signed_grid_boundaries():
    for dtype in (np.float32, np.float64):
        edge = np.arange(-4, 5, dtype=dtype)
        x = np.column_stack((np.nextafter(edge, dtype(-np.inf)), edge,
                             np.nextafter(edge, dtype(np.inf)))).ravel()
        xyz = np.column_stack((x, x[::-1], np.roll(x, 1)))
        for cell in (1., .5, 1.5):
            coords = np.floor(xyz / cell).astype(np.int64)
            _, labels, sizes = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
            actual, counts = _cell_groups(xyz, cell)
            np.testing.assert_array_equal(actual, labels.reshape(-1))
            np.testing.assert_array_equal(counts, sizes)


def test_dense_grid_offsets_do_not_change_read_only_scan_coordinates():
    rng = np.random.default_rng(246)
    for dtype in (np.float32, np.float64, np.int64):
        xyz = np.asfortranarray(rng.integers(-4, 4, (2048, 3)), dtype=dtype)
        xyz.setflags(write=False)
        before = xyz.copy()
        _, labels, sizes = np.unique(before, axis=0, return_inverse=True, return_counts=True)
        actual, counts = _cell_groups(xyz, 1.)
        np.testing.assert_array_equal(actual, labels.reshape(-1))
        np.testing.assert_array_equal(counts, sizes)
        np.testing.assert_array_equal(xyz, before)


def test_dense_grid_linear_offset_handles_large_signed_origins():
    # A compact grid can be far enough from zero that x*ny*nz alone
    # would overflow int64. The 256-cell step is exact even at 2**60.
    rng = np.random.default_rng(307)
    local = rng.integers([0, -16, -4], [2, 16, 4], (6000, 3))
    local[:, 0] *= 256
    local[:2] = [[0, -16, -4], [256, 15, 3]]
    _, expected, counts = np.unique(local, axis=0, return_inverse=True, return_counts=True)
    for base in (2**40, 2**40 + 1, 2**60):
        for origin in (base, -base):
            xyz = (local + [origin, 0, 0]).astype(np.float64)
            xyz.setflags(write=False)
            inv, actual = _cell_groups(xyz, 1.)
            np.testing.assert_array_equal(inv, expected.reshape(-1))
            np.testing.assert_array_equal(actual, counts)


def test_dense_grid_labels_and_counts_cross_the_16_bit_limit():
    # The grid can hold more than 65536 distinct cells, and one cell
    # can have more than 65536 returns. Neither value may wrap.
    n = 65537
    points = np.zeros((2*n, 3))
    points[:n, 0] = np.arange(n)[::-1]
    points[n:, 0] = n-1
    # Check distinct labels first, then a high count on the same grid.
    labels, counts = _cell_groups(points[:n], 1.)
    np.testing.assert_array_equal(labels, np.arange(n)[::-1])
    assert len(counts) == n and np.all(counts == 1)
    labels, counts = _cell_groups(points, 1.)
    assert labels.dtype == np.intp
    np.testing.assert_array_equal(labels[:n], np.arange(n)[::-1])
    assert np.all(labels[n:] == n-1)
    assert len(counts) == n and np.all(counts[:-1] == 1) and counts[-1] == n+1


def test_dense_grid_preserves_holes_and_repeated_returns():
    # Six cells spanned, three occupied. Vary the number of returns
    # without moving either edge of the grid.
    x = np.array([2., -3., 0., 2., -3., 0., 2.])
    for n in (5, 6, 7):
        points = np.column_stack((x[:n], np.zeros((n, 2))))
        labels, counts = _cell_groups(points, 1.)
        np.testing.assert_array_equal(labels, [2, 0, 1, 2, 0, 1, 2][:n])
        np.testing.assert_array_equal(counts, [2, 1 + int(n >= 6), 2 + int(n == 7)])


def test_wide_hall_cell_labels_agree_across_the_table_size_limit():
    rng = np.random.default_rng(70)
    # 128 x 128 x 8 cells, including empty rows and repeated returns.
    xyz = rng.uniform([-64., -64., -4.], [64., 64., 4.], (12000, 3))
    xyz[:2] = [[-64., -64., -4.], [63., 63., 3.]]
    for points in (xyz, xyz[:10000], np.vstack([xyz, [64., 63., 3.]])):
        inv, counts = _cell_groups(points, 1.)
        cells, expected, sizes = np.unique(np.floor(points), axis=0,
                                          return_inverse=True, return_counts=True)
        np.testing.assert_array_equal(inv, expected.reshape(-1))
        np.testing.assert_array_equal(counts, sizes)
        np.testing.assert_array_equal(cells[inv], np.floor(points))


def test_sparse_outlier_cannot_change_the_normals_of_a_dense_scan():
    # A single distant return forces sparse grouping but isn't a surface.
    # Adding it must not change the order or weight of existing normals.
    rng = np.random.default_rng(39)
    for points in (room(rng), tunnel(rng, turned=.6)):
        expected = faces(points)
        assert len(expected) > 10
        actual = faces(np.vstack([points, [1000., -1000., 200.]]))
        np.testing.assert_array_equal(actual, expected)
        assert held(actual) == held(expected)


def test_faces_preserve_cell_order_when_sparse_cells_are_skipped():
    # Four corners span a plane but fall just short of the point threshold.
    corners = np.array([[.1, .1, .5], [.1, .9, .5], [.9, .1, .5], [.9, .9, .5]])
    floor5 = np.vstack((corners, [.5, .5, .5]))
    wall6 = np.vstack((floor5, [.2, .2, .5]))[:, ::-1]
    points = np.vstack((wall6 + [3., 0., 0.], corners, floor5 + [1., 0., 0.],
                        corners + [2., 0., 0.]))
    np.testing.assert_allclose(np.abs(faces(points)), [[0., 0., 1.], [1., 0., 0.]], atol=1e-12)
    np.testing.assert_allclose(np.abs(faces(points, least=6)), [[1., 0., 0.]], atol=1e-12)
    assert faces(points, least=7).shape == (0, 3)


def test_faces_use_each_cells_population_at_the_width_cutoff():
    # Each plane has 0.16 total squared deviation on each in-plane axis.
    # Dividing by 15 passes the width cutoff; dividing by 17 fails it.
    corners = np.array([[.3, .3, .5], [.3, .7, .5], [.7, .3, .5], [.7, .7, .5]])
    groups = []
    for i, n in enumerate((15, 4, 17, 7)):
        points = np.vstack((corners, np.full((n - 4, 3), .5)))
        groups.append((points[:, ::-1] if i == 3 else points) + [i, 0., 0.])
    cloud = np.vstack(groups)[::-1]
    cloud.setflags(write=False)
    np.testing.assert_allclose(np.abs(faces(cloud)), [[0., 0., 1.], [1., 0., 0.]], atol=1e-12)


def test_faces_prefilter_leaves_borderline_cells_to_the_solver():
    flat, wide = FLAT_M**2, WIDE_M**2
    spectra = np.array([
        [flat/10, wide*2, .08],                   # flat and wide
        [flat*2, wide*2, .08],                    # too thick
        [flat/10, wide/2, .08],                   # too narrow
        [np.nextafter(flat, 0.), wide*2, .08],
        [np.nextafter(flat, 1.), wide*2, .08],
        [flat/10, np.nextafter(wide, 0.), .08],
        [flat/10, np.nextafter(wide, 1.), .08],
    ])
    rng = np.random.default_rng(265)
    for _ in range(16):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        cov = (q * spectra[:, None, :]) @ q.T
        np.testing.assert_array_equal(_plane_candidates(cov, 1.),
                                      [True, False, False, True, True, True, True])


def test_faces_prefilter_matches_individual_cells_in_order():
    # Each small call takes the direct path. The full batch is large
    # enough to prefilter, with thick and narrow cells between planes.
    rng = np.random.default_rng(266)
    for cell in (.25, .5, 1., 2.):
        groups = []
        for i in range(72):
            points = rng.uniform(.05, .95, (32, 3))
            if i % 3 == 0:
                points[:, i % 2] = .5
            elif i % 3 == 1:
                points[:, :2] *= .01
            groups.append((points + [i, 0., 0.]) * cell)
        expected = np.vstack([faces(group, cell) for group in groups])
        assert 0 < len(expected) < len(groups)
        np.testing.assert_array_equal(faces(np.vstack(groups), cell), expected)

    thick = np.array([[x, y, z] for x in (.2, .8) for y in (.2, .8) for z in (.2, .8)])
    assert faces(np.vstack([thick + [i, 0., 0.] for i in range(64)])).shape == (0, 3)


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


def test_level_scan_filters_before_promotion_and_keeps_axis_order():
    c, s = math.cos(.31), math.sin(.31)
    rotation = ((c, 0., s), (0., 1., 0.), (-s, 0., c))
    for dtype in (np.float32, np.float64):
        # In float32 the small y component can round away at the cutoff.
        xyz = np.array([[.5, 0., 0.], [.5, .00005, 0.], [1., 2., -3.],
                        [-.5, 0., 0.], [.3, -.4, .1], [-2., .5, 3.]], dtype=dtype)
        for points in (xyz, np.asfortranarray(xyz), xyz[::-1], xyz[:1], xyz[:0]):
            points.setflags(write=False)
            keep = np.flatnonzero(np.einsum("ij,ij->i", points, points) > .5**2)
            selected = np.stack([axis[keep] for axis in points.T])
            for rot in (rotation, np.asarray(rotation, np.float32)):
                expected = (np.asarray(rot) @ selected).T
                actual = _level_scan(points, rot)
                assert actual.dtype == expected.dtype and actual.flags.f_contiguous
                np.testing.assert_array_equal(actual, expected)


def test_tilted_plane_preserves_all_cross_terms_before_squaring():
    # All three cross terms are nonzero, so squaring any axis too early changes the normal.
    x, y = np.meshgrid(np.linspace(.15, .85, 9), np.linspace(.2, .8, 9))
    y += .2 * (x - .5)
    z = .5 + .4 * (x - .5) - .3 * (y - .5)
    points = np.asfortranarray(np.column_stack((x.ravel(), y.ravel(), z.ravel())) + 1.)
    original = points.copy()
    expected = np.array([-.4, .3, 1.])
    expected /= np.linalg.norm(expected)
    for normals in (faces(points), scan_faces(points, np.eye(3))):
        assert normals.shape == (1, 3)
        np.testing.assert_allclose(abs(normals[0] @ expected), 1., rtol=0., atol=1e-12)
    np.testing.assert_array_equal(points, original)


def test_centering_only_reuses_private_rotated_coordinates():
    rng = np.random.default_rng(303)
    cloud = rng.uniform(1., 4., (512, 3))
    cloud[:, 2] = 1.25
    for sparse in (False, True):
        if sparse:
            cloud[0] = (-500., 250., 40.)
        for dtype in (np.float32, np.float64):
            xyz = cloud.astype(dtype)
            for data in (xyz, np.asfortranarray(xyz), xyz[::-2]):
                original = data.copy()
                for writable in (True, False):
                    points = data.view()
                    points.setflags(write=writable)
                    expected = faces(points)
                    assert len(expected) > 0
                    np.testing.assert_array_equal(points, original)
                    for rot in (np.eye(3, dtype=dtype), np.eye(3)):
                        np.testing.assert_array_equal(scan_faces(points, rot), expected)
                        np.testing.assert_array_equal(points, original)


def test_scan_faces_keeps_the_range_cutoff_and_rotation_across_layouts():
    # The boundary points alone would form a plane in the first cell.
    near = np.tile([[.5, 0., 0.], [0., .5, 0.], [0., 0., .5]], (4, 1))
    assert len(faces(near)) == 1
    for points in (near, near[:0]):
        assert scan_faces(points, LEVEL).shape == (0, 3)

    xyz = np.vstack((near, room(np.random.default_rng(87))))
    c, s = math.cos(.31), math.sin(.31)
    rotation = ((c, 0., s), (0., 1., 0.), (-s, 0., c))
    for data in (xyz, np.asfortranarray(xyz, dtype=np.float32), xyz[::-2]):
        far = data[np.einsum("ij,ij->i", data, data) > .5**2]
        expected = faces(far @ np.asarray(rotation).T)
        actual = scan_faces(data, rotation)
        assert actual.shape == expected.shape and len(actual) > 10
        # Eigenvector sign is arbitrary across linear algebra libraries.
        np.testing.assert_allclose(np.abs((actual * expected).sum(axis=1)), 1., rtol=0., atol=1e-12)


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


def test_height_replay_uses_recorded_time_and_keeps_both_endpoints():
    from replay_tunnel_height import resample, select_segment

    for hz in (5, 10, 20, 50):
        # Same 201 poses at different rates with alternating sample jitter.
        t = (np.arange(201) + .1*(np.arange(201) % 2))/hz
        x = 16.07*t/t[-1]
        poses = np.column_stack((t, 3.+x, np.zeros_like(x), .03*x))
        path = select_segment(poses)
        assert np.allclose(path[:, 0], np.linspace(0., 16.07, 201))
        for speed in (.55, 1., 1.8, 2.):
            walk, back = resample(path, speed), resample(path[::-1], speed)
            assert np.array_equal(walk[[0, -1]], path[[0, -1]])
            assert np.allclose(walk, back[::-1])
            assert np.all(np.diff(walk[:, 0]) > 0)
            assert abs((len(walk)-1)/10 - 16.07/speed) <= .05
        poses[100:, 0] += .5
        assert select_segment(poses) is None  # do not interpolate through loss


def test_height_replay_checks_both_lanes_and_both_bias_signs():
    from replay_tunnel_height import check_pass

    x = np.arange(201)/10
    walk = np.column_stack((x, 0*x, .03*x))
    errors, failures = check_pass(walk, walk[::-1], np.array([0., 1., 0.]))
    assert not failures
    assert set(errors) == {(1, -.8), (1, .8), (-1, -.8), (-1, .8)}
    assert max(errors.values()) < .5
    assert max(errors.values())-min(errors.values()) < 1e-9


def test_height_scatter_cannot_turn_a_small_median_into_a_correction():
    # Both windows pass the original 55 cm range and 10 cm bias gates.
    for sign in (-1, 1):
        noisy = [sign*z for z in (-0.10, -0.05, 0.10, 0.18, 0.25, 0.30)]
        stable = [sign*z for z in (0.11, 0.12, 0.14, 0.14, 0.15, 0.16)]
        assert ReturnHeight._correction(noisy) == 0
        assert abs(ReturnHeight._correction(stable)-sign*0.014) < 1e-9


def test_small_residual_cannot_start_restart_or_accelerate_height_correction():
    for sign in (-1., 1.):
        active = sign*.006
        shrinking = [sign*z for z in (.12, .10, .09, .08, .07, .06)]
        assert ReturnHeight._correction(shrinking) == 0.
        assert ReturnHeight._correction(shrinking, -active) == 0.
        assert ReturnHeight._correction(shrinking[1:], active) == 0.
        assert ReturnHeight._correction(shrinking, active) == active
        assert ReturnHeight._correction(shrinking[::-1], active) == 0.
        assert ReturnHeight._correction([sign*.08]*6, active) == 0.
        assert ReturnHeight._correction(shrinking[:2]+[-sign*.01]+shrinking[3:], active) == 0.
        assert ReturnHeight._correction([e*.5 for e in shrinking], active) == 0.


def test_stable_return_tapers_below_ten_centimetres_without_overshoot():
    up = (0., 0., 1.)
    for bias in (-.3, -.15, -.09, .09, .15, .3):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (i/10, 0., 0.), up, 0.)
        total = 0.
        for i in range(401):
            dz = h.add(100+i/10, (60-i/10, 2., .3), up, .3+bias+total)
            assert dz*bias <= 0.
            total += dz
            assert abs(total) <= abs(bias)
        if abs(bias) < .1:
            assert total == 0.
        else:
            assert abs(total+bias) < .05 and h.rate == 0.


def test_latest_height_can_brake_but_not_reverse_the_median():
    up = (0., 0., 1.)
    for sign in (-1, 1):
        for remaining in (0., -.15, .01):
            h = ReturnHeight()
            for i in range(601):
                h.add(i/10, (i/10, 0., 0.), up, 0.)
            # Establish a 35 cm residual, then abruptly remove, reverse
            # or nearly eliminate it. Keep the real 30 cm sidewalk step.
            change = 0.
            for i in range(301):
                error = sign*.35 if i < 200 else sign*remaining-change
                dz = h.add(100+i/10, (60-i/10, 2., .3), up, .3-error)
                if i == 190:
                    assert sign*h.rate > .03
                if i >= 200:
                    change += dz
                    assert dz*error >= 0
                    assert abs(change) <= abs(remaining)+1e-9
                if i == 200:
                    assert h.link is not None  # retain the independent graph link
                    if remaining <= 0.:
                        assert h.rate == 0.
            if remaining:
                assert change*remaining*sign > 0


def test_between_keyframes_height_can_only_brake_after_actual_vertical_travel():
    up = (0., 0., 1.)
    for sign in (-1, 1):
        for delay in (1, 5, 9):
            for residual in (0., -.1, .001):
                h = ReturnHeight()
                for i in range(601):
                    h.add(i/10, (i/10, 0., 0.), up, 0.)
                for i in range(201):
                    h.add(100+i/10, (60-i/10, 2., .25), up, .25-sign*.4)
                assert h.link and sign*h.rate > .039
                votes = list(h.matches)
                for i in range(1, 10):
                    # Real rise and published rise move together; only
                    # the abrupt change in their difference should brake.
                    z = .25 + sign*i*.05
                    error = sign*(residual if i == delay else .4)
                    dz = h.add(120+i/10, (40-i/10, 2., z), up, z-error)
                    assert not h.keyframe and not h.link and list(h.matches) == votes
                    if i < delay:
                        assert abs(dz-sign*.004) < 1e-9
                    elif i == delay:
                        assert abs(dz-sign*max(residual, 0.)) < 1e-9
                    else:
                        assert dz == 0.  # cannot restart on a non-keyframe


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


def test_reverse_height_requires_both_verticals_and_is_symmetric():
    vertical = (0., 0., 1.)
    for degrees in (1.7, -1.7):
        angle = math.radians(degrees)
        tilted = (0., math.sin(angle), math.cos(angle))
        # Sidewalks 5 m apart. The first projection is 62 cm, the
        # second either 77 cm (outside the gate) or 47 cm (inside).
        projected = 5 * tilted[1] + .62 * tilted[2]
        expected = (.62 + projected) / 2
        corrections = []
        for outbound, inbound in ((vertical, tilted), (tilted, vertical)):
            h = ReturnHeight()
            for i in range(601):
                h.add(i/10, (i/10, 0., 0.), outbound, 0.)
            total = 0.
            links = 0
            for i in range(401):
                height = .62 - 1. + total
                total += h.add(70+i/10, (60-i/10, 5., .62), inbound, height)
                if h.link is not None:
                    links += 1
                    assert abs(h.link[1] - expected) < 1e-9
                    assert abs(h.check.observation[3] - (height - expected)) < 1e-9
            if projected > .7:
                assert links == 0 and total == 0.
            else:
                assert links > 20 and total > .6
            corrections.append(total)
        assert abs(corrections[0] - corrections[1]) < 1e-9


def test_incompatible_vertical_breaks_a_confirmed_height_sequence():
    h = ReturnHeight()
    up = (0., 0., 1.)
    for i in range(601):
        h.add(i/10, (i/10, 0., 0.), up, 0.)
    for i in range(211):
        # Only the current vertical's projection fails, at one keyframe.
        a = math.radians(1.7) if i == 160 else 0.
        dz = h.add(70+i/10, (60-i/10, 5., .62), (0., math.sin(a), math.cos(a)), -.38)
        if i in (150, 210):
            assert h.link is not None and dz > 0.
        if 160 <= i < 210:
            assert h.link is None and dz == 0.


def test_contradiction_breaks_height_votes_even_without_a_direction():
    up = (0., 0., 1.)
    for fault in ('distance', 'level', 'tilt_at_turn', 'height', 'turn'):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (i/10, 0., 0.), up, 0.)
        recovered = False
        for i in range(251):
            x, y, z = 60-i/10, 2., .3
            axis, bias = up, -.8
            if i == 160:
                if fault == 'distance':
                    y = 7.
                elif fault == 'level':
                    z = 2.5
                elif fault == 'tilt_at_turn':
                    axis = (0., .1, math.sqrt(.99))
                    x += 2.5
                elif fault == 'height':
                    bias = -4.
                elif fault == 'turn':
                    x += 2.5
            dz = h.add(100+i/10, (x, y, z), axis, z+bias)
            if i == 150:
                assert h.link and dz > 0
            if i == 160:
                assert not h.matches and h.last_progress is None, fault
            if 160 <= i < 210:
                assert not h.link and dz == 0., (fault, i)
            if i > 160 and h.link:
                assert len(h.matches) >= 5 and all(v[0] > 116 for v in h.matches)
                recovered = True
        assert recovered, fault


def test_between_keyframe_contradiction_cancels_pending_and_active_matches():
    up = (0., 0., 1.)
    for fault in ('distance', 'level', 'tilt', 'height', 'turn'):
        for at in (61, 161, 169):
            h = ReturnHeight()
            for i in range(601):
                h.add(i/10, (i/10, 0., 0.), up, 0.)
            for i in range(at+61):
                x, y, z, bias, axis = 60-i/10, 2., .3, -.8, up
                if i == at:
                    assert len(h.matches) >= 4
                    assert (h.rate > 0) == (at > 100)
                    if fault == 'distance':
                        y = 7.
                    elif fault == 'level':
                        z = 2.5
                    elif fault == 'tilt':
                        axis = (0., .1, math.sqrt(.99))
                    elif fault == 'height':
                        bias = -4.
                    else:
                        x = 60-at//10+.4
                dz = h.add(100+i/10, (x, y, z), axis, z+bias)
                if i == at:
                    assert not h.keyframe and not h.matches and not h.check.votes
                if at <= i < (at//10+5)*10:
                    assert dz == 0. and not h.link, (fault, at, i)
            assert h.rate > 0 and all(v[0] > 100+at/10 for v in h.matches)


def test_intermediate_pose_on_grade_can_move_beyond_the_previous_reference():
    # Near the 6 m and 70 cm limits, the old reference goes out of range
    # before the next keyframe. The adjacent point is still compatible.
    h = ReturnHeight()
    up = (0., 0., 1.)
    for i in range(601):
        h.add(i/10, (i/10, 0., -.01*i), up, -.01*i)
    for i in range(201):
        x = 60-i/10
        z = -.1*x+.64
        dz = h.add(100+i/10, (x, 5.94, z), up, z-.8)
        if i >= 80:
            assert dz > 0., i
            assert bool(h.link) == h.keyframe


def test_slower_return_needs_distinct_reference_frames_for_height():
    up = (0., 0., 1.)
    for speed in (1.4, 1.8, 2.):
        for drift in (0., -.8, .8):
            h = ReturnHeight()
            for i in range(601):
                # Two bad outbound heights must not become a majority
                # just because the wearer comes back more slowly.
                bias = .35 if not drift and i in (420, 430) else 0.
                h.add(i/10, (speed*i/10, 0., 0.), up, bias)
            links = []
            total = 0.
            for i in range(451):
                dz = h.add(70+i/10, (60*speed-i/10, 2., 0.), up, drift+total)
                total += dz
                assert abs(dz) <= .00401
                if not drift:
                    assert dz == 0.
                if h.link is not None:
                    refs = [hit[1] for hit in h.matches]
                    assert len(set(refs)) == len(refs) >= 5
                    assert all(a > b for a, b in zip(refs, refs[1:]))
                    links.append(h.link[0])
            assert len(set(links)) == len(links) > 10
            assert abs(total + drift) < .1


def test_bend_uses_the_same_stretch_in_both_directions():
    from replay_tunnel_height import replay, resample

    for radius, speed in ((6., 1.), (10., 1.6), (12., 2.)):
        for side in (-1, 1):
            angle = np.linspace(0., 18/radius, 201)
            path = radius*np.column_stack((np.sin(angle), side*(1-np.cos(angle)), 0*angle))
            walk = resample(path, speed)
            back = resample(path[::-1], .75) + [0., 0., .3]
            for bias in (-.8, .8):
                correction, _ = replay(walk, back, bias)
                assert abs(correction+bias) < .7
            assert replay(walk, back, 0.)[1] == 0.
            assert replay(walk, back[::-1], -.8)[1] == 0.
            assert replay(walk, back+[0., 0., 2.], -.8)[1] == 0.


def test_departure_cannot_rescue_a_sharp_corner_stop_or_gap():
    up = np.array([0., 0., 1.])
    for fault in ('none', 'corner', 'gap', 'stop', 'return_stop'):
        angles = [-30, -20, -10, 0, 10, 20]
        if fault == 'corner':
            angles = [-20]*3 + [10]*3
        theta = np.radians(angles)
        steps = np.column_stack((np.cos(theta), np.sin(theta), 0*theta))
        if fault == 'stop':
            steps[4] = 0.
        path = np.vstack((np.zeros(3), np.cumsum(steps, axis=0)))
        past = np.array([(i, *p, *up, 0., 4. if fault == 'gap' and i >= 4 else 0.)
                         for i, p in enumerate(path)])
        h = ReturnHeight()
        h.since = 60.
        history = past[4:][::-1].copy()
        history[:, 0] = [60., 61., 62.]
        if fault == 'return_stop':
            history[-1, 1:4] = path[3]
        h._reverse(63., path[3], up, -.8, past, 3, history, np.zeros(3))
        assert bool(h.matches) == (fault == 'none'), fault


def test_fast_bend_can_use_two_intervals_only_with_two_metres_on_both_sides():
    up = (0., 0., 1.)
    for fault in ('none', 'short_before', 'short_after', 'gap', 'corner', 'stop'):
        angles = np.radians([-30., -20., -10., 0., 10.])
        if fault == 'corner':
            angles[3:] = np.radians(30.)
        edges = 1.2*np.column_stack((np.cos(angles), np.sin(angles), 0*angles))
        if fault == 'short_before':
            edges[1:3] *= .75
        if fault == 'short_after':
            edges[3:] *= .75
        if fault == 'stop':
            edges[3] = 0.
            edges[4] *= 2
        xyz = np.vstack((np.zeros(3), np.cumsum(edges, axis=0)))
        past = np.array([(i, *p, *up, 0., 4. if fault == 'gap' and i >= 4 else 0.)
                         for i, p in enumerate(xyz)])
        result = ReturnHeight._bend_direction(past, 3, 3)
        assert (result is not None) == (fault == 'none'), fault
        if result is not None:
            direction, steps = result
            assert np.allclose(steps, edges[3:])
            assert np.allclose(direction, steps.sum(axis=0)/np.linalg.norm(steps.sum(axis=0)))
        # Never shorten a slow pass that needed four intervals.
        assert ReturnHeight._bend_direction(past, 3, 4) is None


def test_single_height_spike_requires_five_agreements_and_two_fresh_votes():
    up = (0., 0., 1.)
    for sign in (-1., 1.):
        for source in ('outbound', 'return'):
            h = ReturnHeight()
            for i in range(601):
                noise = .95*sign if source == 'outbound' and i == 500 else 0.
                h.add(i/10, (i/10, 0., 0.), up, noise)
            for i in range(141):
                noise = .95*sign if source == 'return' and i == 100 else 0.
                h.add(100+i/10, (60-i/10, 2., .3), up, .3-sign*.8+noise)
                if i == 90:
                    assert sign*h.rate > 0
                if 100 <= i < 120:
                    assert not h.link and h.rate == 0.
                if i == 120:
                    assert sign*h.rate > 0 and h.link[0] == 48.
                    assert [hit[1] for hit in h.matches] == [53., 52., 51., 49., 48.]


def test_bursts_or_a_level_change_are_not_isolated_height_spikes():
    up = (0., 0., 1.)
    for bad in ((50, 49), (50, 48), tuple(range(40, 51))):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (i/10, 0., 0.), up, .95 if i/10 in bad else 0.)
        for i in range(151):
            h.add(100+i/10, (60-i/10, 2., .3), up, -.5)
            if 100 <= i < 150:
                assert not h.link and h.rate == 0., (bad, i)


def test_fast_outbound_slow_return_waits_for_independent_height_votes():
    up = (0., 0., 1.)
    for speed, back in ((1.8, .6), (2., .5), (2.5, .5)):
        for drift in (-.8, 0., .8):
            h = ReturnHeight()
            for i in range(601):
                # Two wrong reference heights cannot win by being repeated.
                bias = .35 if not drift and i in (520, 530) else 0.
                h.add(i/10, (speed*i/10, 0., 0.), up, bias)
            total = 0.
            refs = []
            for i in range(601):
                t = 100+i/10
                dz = h.add(t, (60*speed-back*i/10, 2., .3), up, .3+drift+total)
                assert abs(dz) <= .00401
                if not drift:
                    assert dz == 0.
                total += dz
                if h.link is not None:
                    assert len({hit[1] for hit in h.matches}) >= 5
                    assert abs(h.link[1]-.3) < 1e-9
                    refs.append(h.link[0])
                elif h.keyframe and h.matches and t-h.matches[-1][0] > 1.5:
                    assert h.rate == 0.  # second repeat retains evidence only
            if speed == 2.5:  # five seconds apart: beyond the absolute cap
                assert not refs and total == 0.
            else:
                assert len(set(refs)) == len(refs) >= 10
                assert abs(total+drift) < .1


def test_four_interval_deadline_uses_a_real_sample_without_bridging_a_gap():
    for gap in (False, True):
        h = ReturnHeight()
        keys = []
        for t in (0., .3, .6, .9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3., 3.3,
                  3.45, 3.75, 4.05, 4.25, 4.4):
            if gap and t == 1.8:
                continue
            h.add(t, (.5*t, 0., 0.), (0., 0., 1.), 0.)
            if h.keyframe:
                keys.append(t)
        assert keys[:4] == [0., 1.2, 2.4, 3.45]
        assert (4.4 in keys) == (not gap)
        assert np.all(np.diff(keys) >= .9)


def test_jittery_five_hz_slow_return_keeps_distinct_votes():
    up = (0., 0., 1.)
    for seed in range(4):
        times = np.arange(301)/5
        times[1:] += np.random.default_rng(seed).uniform(-.015, .015, len(times)-1)
        for out, back in ((.5, .5), (1., .5), (2., .55), (2., .5)):
            h = ReturnHeight()
            for t in times:
                h.add(t, (out*t, 0., 0.), up, 0.)
            total, last = 0., 100.
            refs = []
            for t in times:
                dz = h.add(100+t, (60*out-back*t, 2., .3), up, -.5+total)
                assert 0 <= dz <= .04*(100+t-last)+1e-9
                last = 100+t
                total += dz
                if h.link:
                    refs.append(h.link[0])
                    assert len({v[1] for v in h.matches}) >= 5
            assert total > 0 and len(refs) == len(set(refs)), (seed, out, back)


def test_long_wait_for_a_new_vote_requires_every_intervening_match():
    up = (0., 0., 1.)
    for fault in ('stop', 'distance', 'bias', 'gap'):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (1.8*i/10, 0., 0.), up, 0.)
        resumed = False
        for i in range(301):
            # At 111 s there are four votes. Both 112 and 113 s should
            # match the same reference; corrupt just the first repeat.
            if fault == 'gap' and 114 <= i < 120:
                continue
            x = 108-.6*i/10
            if fault == 'stop' and i == 120:
                x += .6
            y = 8. if fault == 'distance' and i == 120 else 2.
            z = 0. if fault == 'bias' and i == 120 else -.8
            h.add(100+i/10, (x, y, 0.), up, z)
            if i == 110:
                assert len(h.matches) == 4
            if i < 260:
                assert h.link is None and h.rate == 0.
            if i == 170:
                # A stop can invalidate the direction itself at 114 s.
                # Check the votes once both passes have a baseline again.
                assert 1 <= len(h.matches) <= 2
                assert all(hit[0] >= 114 for hit in h.matches)
            if h.link is not None and h.rate > 0.:
                resumed = True
        assert resumed


def test_slow_return_can_build_a_two_metre_baseline_without_duplicate_votes():
    up = (0., 0., 1.)
    for speed in (.49, .5, .55, .6, .65):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (i/10, 0., 0.), up, 0.)
        total = 0.
        refs = []
        for i in range(601):
            # Return 30 cm higher, with an 80 cm levelling error.
            dz = h.add(100+i/10, (60-speed*i/10, 2., .3), up, .3-.8+total)
            assert 0 <= dz <= .00401
            total += dz
            if h.link is not None:
                assert len(set(v[1] for v in h.matches)) >= 5
                refs.append(h.link[0])
        if speed < .5:
            assert total == 0. and not refs
        else:
            assert len(set(refs)) == len(refs) >= 20
            assert abs(total-.8) < .1


def test_slow_outbound_and_two_slow_passes_keep_the_sidewalk_step():
    up = (0., 0., 1.)
    for speed in (.49, .5, .6, .65):
        for back in (.6, 1.):
            h = ReturnHeight()
            for i in range(1201):
                h.add(i/10, (speed*i/10, 0., 0.), up, 0.)
            total = 0.
            refs = []
            for i in range(501):
                dz = h.add(160+i/10, (120*speed-back*i/10, 2., .3), up, .3-.8+total)
                assert 0 <= dz <= .00401
                total += dz
                if h.link is not None:
                    ref, rise = h.link
                    assert abs(rise-.3) < 1e-9
                    assert len({hit[1] for hit in h.matches}) >= 5
                    refs.append(ref)
            if speed < .5:
                assert not refs and total == 0.
            else:
                assert len(set(refs)) == len(refs) > 20
                assert abs(total-.8) < .1


def test_three_complete_intervals_can_seed_but_not_confirm_a_return():
    up = (0., 0., 1.)
    for case in ('clean', 'brief_gap', 'stop', 'turn', 'too_short', 'dropout'):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (i/10, 0., 0.), up, 0.)
        start = 80. if case == 'brief_gap' else 100.
        for i in range(71):
            if case == 'dropout' and 11 <= i <= 16:
                continue
            x = 40.-i/10
            if case == 'too_short':
                x = 40.-.6*i/10
            if i == 20 and case in ('stop', 'turn'):
                x = 39. if case == 'stop' else 39.2
            dz = h.add(start+i/10, (x, 2., .3), up, -.5)
            if i == 30:
                assert len(h.matches) == int(case == 'clean'), case
                assert h.check.observation is None
            if i < 70 or case != 'clean':
                assert h.link is None and dz == 0., (case, i)
            else:
                assert dz > 0 and h.link[0] == 33.
                assert [v[1] for v in h.matches] == [37., 36., 35., 34., 33.]


def test_short_return_uses_the_departure_without_extrapolating_past_it():
    up = (0., 0., 1.)
    for speed, seconds in ((2., 7), (.6, 13)):
        for bias in (-.8, 0., .8):
            h = ReturnHeight()
            for i in range(10*seconds+1):
                h.add(i/10, (17.-speed*i/10, 0., 0.), up, 0.)
            refs = []
            total = 0.
            for i in range(271):
                remaining = speed*seconds-.6*i/10
                dz = h.add(60+i/10, (17.-remaining, 2., .3), up, .3+bias+total)
                if remaining < -1e-6 or not bias:
                    assert dz == 0.
                total += dz
                if h.link is not None:
                    assert remaining >= -1e-6
                    assert len({hit[1] for hit in h.matches}) >= 5
                    assert abs(h.link[1]-.3) < 1e-9
                    refs.append(h.link[0])
            assert refs[-3:] == [2., 1., 0.]
            if speed == .6:
                assert 3. in refs  # the slow departure needs all four steps
            if bias:
                assert abs(total+bias) < abs(bias)


def test_sloped_start_boundary_is_vertical_in_the_local_frame():
    angle = math.radians(17.)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    up = rot[:, 2]
    origin = np.array([20., -30., 8.])
    for grade in (-.03, .03):
        for step in (-.3, .3):
            h = ReturnHeight()
            for i in range(201):
                x = i/10
                h.add(x, origin + rot @ [x, 0., grade*x], up, grade*x)
            for i in range(201):
                x = 20-i/10
                z = grade*x+step
                h.add(60+i/10, origin + rot @ [x, 2., z], up, z-.8)
            # Both sidewalks reach the boundary at the same horizontal x.
            assert h.link is not None and h.link[0] == 0. and h.rate > 0.
            assert abs(h.link[1]-step) < 1e-9
            z = step-.005*grade
            assert h.add(80.1, origin + rot @ [-.005, 2., z], up, z-.8) == 0.
            assert h.rate == 0.


def test_departure_cannot_borrow_a_stop_turn_or_interrupted_history():
    up = (0., 0., 1.)
    for fault in ('stop', 'turn', 'gap', 'short'):
        h = ReturnHeight()
        for i in range(201):
            if fault == 'gap' and 11 <= i <= 16:
                continue
            x = i/10
            if i < 10 and fault in ('stop', 'turn'):
                x = 1. if fault == 'stop' else 1.5-.5*x
            if fault == 'short' and i <= 40:
                x *= .49
            h.add(i/10, (x, 0., 0.), up, 0.)
        refs = []
        for i in range(221):
            h.add(60+i/10, (20-i/10, 2., .3), up, -.5)
            if h.link is not None:
                refs.append(h.link[0])
        assert refs and min(refs) >= 3


def test_historical_gap_between_keyframes_breaks_the_reverse_baseline():
    up = (0., 0., 1.)
    for speed, intervals in ((.6, 4), (1., 3)):
        h = ReturnHeight()
        for i in range(801):
            # Both 40 s and 41 s keyframes exist, but the intervening
            # pose stream was lost for 0.7 s.
            if not 401 <= i <= 406:
                h.add(i/10, (speed*i/10, 0., 0.), up, 0.)
        assert [r[0] for r in h.track][40:42] == [40., 41.]
        refs = []
        for i in range(601):
            h.add(120+i/10, (speed*(80-i/10), 2., .3), up, -.5)
            if h.link is not None:
                refs.append(h.link[0])
        assert 41+intervals in refs and 36 in refs
        # No baseline crosses the gap. Rebuild five independent votes
        # before using the earlier section of the outbound walk.
        assert not any(36 < t < 41+intervals for t in refs)


def test_extra_outbound_interval_cannot_bridge_a_stop_or_turn():
    up = (0., 0., 1.)
    for short_step in (0., -.15, .1):
        h = ReturnHeight()
        # Each four-second window covers 2 m, but one interval stalls
        # or reverses. The occasional valid three-second walk is isolated.
        x = 0.
        h.add(0., (x, 0., 0.), up, 0.)
        for i in range(800):
            x += (short_step if i//10 % 4 == 3 else .75)/10
            h.add((i+1)/10, (x, 0., 0.), up, 0.)
        for i in range(401):
            assert h.add(120+i/10, (x-i/10, 2., 0.), up, -.8) == 0.
            assert h.link is None


def test_extra_return_interval_cannot_bridge_a_stop_or_turn():
    up = (0., 0., 1.)
    for last_step in (0., -.15, .1):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (i/10, 0., 0.), up, 0.)
        # First confirm a correction. Over the last four intervals the
        # net displacement still exceeds 2 m, but the last step stalls.
        for i in range(201):
            h.add(100+i/10, (60-.8*i/10, 2., 0.), up, -.8)
        assert h.rate > 0.
        for i in range(1, 11):
            h.add(120+i/10, (44-last_step*i/10, 2., 0.), up, -.8)
        assert h.keyframe and not h.link and h.rate == 0.


def test_repeated_height_reference_cannot_restart_or_reverse_a_correction():
    up = (0., 0., 1.)
    for step, height in ((1., -.8), (0., -.8), (1., .1)):
        h = ReturnHeight()
        for i in range(601):
            h.add(i/10, (1.8*i/10, 0., 0.), up, 0.)
        for i in range(231):
            h.add(70+i/10, (108-i/10, 2., 0.), up, -.8)
        assert h.link is not None and h.rate > 0
        votes, rate = list(h.matches), h.rate
        for i in range(1, 11):
            h.add(93+i/10, (85-step*i/10, 2., 0.), up, height)
        assert h.keyframe and h.link is None and list(h.matches) == votes
        if step and height < 0:
            assert 0 < h.rate <= rate
        else:
            assert h.rate == 0.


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


def test_slow_height_warning_and_recovery_do_not_steer_the_map():
    up = (0., 0., 1.)
    for out in (.6, 1., 1.8):
        for back in (.49, .5, .6, .75, .9, 1.):
            h = ReturnHeight()
            for i in range(601):
                h.add(i/10, (out*i/10, 0., 0.), up, 0.)
            for i in range(361):
                bias = -.8 if 50 <= i < 210 else 0.
                assert h.add(80+i/10, (back*i/10, 1., .3), up, .3+bias) == 0.
                assert h.link is None
                if back < .5 or i < 70 or i >= 320:
                    assert not h.check.conflict, (out, back, i)
                elif 150 <= i <= 210:
                    assert h.check.conflict, (out, back, i)


def _open_trip(*, outward=True, returning=True, turn=25, rise=0., interruption=None):
    detector = OpenRevisit()
    rows = []
    for k in range(4*turn+1):
        t = k/2
        back = t > turn
        x = min(t, 2*turn-t)
        height = -.02*t
        if t == turn:
            if interruption == "restart":
                detector.clear()
            if interruption == "missing":
                detector.add(t, (x, 0., float("nan")), (0., 0., 1.), height, False)
        if interruption == "jump" and back:
            height -= .7
        for sub in range(2):
            if interruption == "gap" and t == turn:
                continue
            dt = sub*.25
            z = rise*min(1.,max(0.,(t+dt-turn)/10))
            point = (x+(-dt if back or t==turn else dt), 0., z)
            got = detector.add(t+dt, point, (0.,0.,1.), height+z, returning if back else outward)
            if got is not None:
                rows.append(got)
    return rows


def test_open_revisit_reports_a_sustained_discrepancy_only_on_distinct_matches():
    rows = _open_trip()
    assert len(rows) == 6
    assert [row[-1] for row in rows] == [0, 0, 1, 1, 1, 1]
    np.testing.assert_allclose(rows[-1], (50., 0., 0., -1., 1))
    assert not _open_trip(turn=19)  # time alone cannot replace 40 m of travel
    assert not _open_trip(outward=False)
    assert not _open_trip(returning=False)
    assert not _open_trip(rise=3.)  # same horizontal path on another floor


def test_open_revisit_resets_across_tracking_and_height_discontinuities():
    for cause in ("gap", "restart", "jump", "missing"):
        assert not _open_trip(interruption=cause), cause


def test_slow_height_warning_rejects_stops_repeats_and_ambiguous_evidence():
    up = (0., 0., 1.)
    for fault in ('stop', 'turn', 'repeat', 'mixed', 'uncertain'):
        h = ReturnHeight()
        out = 2. if fault == 'repeat' else 1.
        for i in range(401):
            h.add(i/10, (out*i/10, 0., 0.), up, 0.)
        x = 0.
        for i in range(401):
            if fault in ('stop', 'turn'):
                # Four intervals can span 2 m, but every such window
                # contains a stall; no uninterrupted stretch reaches 2 m.
                short = 0. if fault == 'stop' else -.1
                x += (short if i//10 % 3 == 2 else .75)/10
            else:
                x = .5*i/10
            bias = .8
            if i//10 % 4 == 3:
                bias = {'mixed': -.8, 'uncertain': .4}.get(fault, bias)
            h.add(60+i/10, (x, 1., 0.), up, bias)
            assert not h.check.conflict, (fault, i)


def test_height_warning_needs_fresh_evidence_on_both_sides_of_a_break():
    up = (0., 0., 1.)
    for fault in ('past_gap', 'current_gap', 'height', 'tilt', 'radius', 'far'):
        for initial in (False, True):
            h = ReturnHeight()
            for i in range(401):
                if fault == 'past_gap' and 101 <= i <= 106:
                    continue
                h.add(i/10, (i/10, 0., 0.), up, 0.)
            for i in range(181):
                if fault == 'current_gap' and 101 <= i <= 106:
                    continue
                # Change the evidence at 9 s, interrupt it at 11 s.
                # Neither raising nor clearing may use pre-break votes.
                bias = .8 if (i < 90) == initial else 0.
                y = {'radius': 4., 'far': 8.}.get(fault, 1.) if i == 110 else 1.
                z = .5 if fault == 'height' and i == 110 else 0.
                axis = (.1, 0., math.sqrt(.99)) if fault == 'tilt' and i == 110 else up
                assert h.add(60+i/10, (i/10, y, z), axis, z+bias) == 0.
                if i in (80, 120):
                    assert h.check.conflict == initial, (fault, initial, i)
            assert h.check.conflict != initial, (fault, initial)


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


def test_invalid_height_sample_cannot_poison_history_or_continue_correction():
    up = (0., 0., 1.)
    for bad in (200, 201):  # keyframe and intermediate sample
        for index, value in ((0, math.nan), (0, math.inf), (1, (0., math.nan, 0.)),
                             (1, (0., 0., -math.inf)), (2, (0., math.nan, 1.)),
                             (2, (0., 0., 0.)), (2, (0., 0., 2.)),
                             (3, math.nan), (3, math.inf)):
            h = ReturnHeight()
            for i in range(601):
                h.add(i/10, (i/10, 0., 0.), up, 0.)
            for i in range(bad):
                h.add(100+i/10, (60-i/10, 2., .3), up, -.5)
            assert h.rate > 0 and h.check.conflict
            n, last = len(h.track), h.last
            args = [100+bad/10, (60-bad/10, 2., .3), up, -.5]
            args[index] = value
            assert h.add(*args) == 0.
            assert not h.keyframe and not h.link and h.check.observation is None
            assert not h.matches and not h.check.votes and h.check.conflict
            assert h.rate == 0 and h.last == last and len(h.track) == n
            for i in range(bad+1, bad+111):
                dz = h.add(100+i/10, (60-i/10, 2., .3), up, -.5)
                if i < bad+80:
                    assert dz == 0. and not h.link
            assert h.rate > 0 and np.isfinite(h.track.rows).all()
            assert np.all(np.diff(h.track.rows[:, 0]) > 0)


def test_invalid_timestamp_does_not_hide_an_outage_or_clock_reset():
    for resumed in (0., 200.):
        h = ReturnHeight()
        up = (0., 0., 1.)
        for i in range(101):
            h.add(i/10, (i/10, 0., 0.), up, 0.)
        h.add(math.nan, (10., 0., 0.), up, 0.)
        h.add(resumed, (10., 0., 0.), up, 0.)
        assert len(h.track) == 1 and h.track[0][0] == resumed


def test_height_history_wrap_keeps_time_order_and_exact_age_boundaries():
    h = ReturnHeight()
    up = np.array([0., 0., 1.])
    for i in range(3605):
        h.track.append((i, i, 0., 0., *up, 0., 0.))
    assert len(h.track) == 1800
    assert np.array_equal(h.track.rows[:, 0], np.arange(1805, 3605))
    assert h.track[0][1] == 1805 and h.track[-1][1] == 3604
    h.since = 0.
    # The search includes exactly 1800 s but excludes exactly 30 s.
    for t, x, expected in ((3605., 1805, 1805), (3605.1, 1805, 1806),
                           (3605., 3575, 3574), (3605.1, 3575, 3575)):
        h.check.observation = None
        h._rate(t, np.array([x, 1., 0.]), up, 0.)
        assert h.check.observation[0] == t-expected
    h.last = 3604.
    assert h.add(1., (0., 0., 0.), up, 0.) == 0.
    assert len(h.track) == 1 and h.track[0][0] == 1.
    assert not h.check.votes and h.check.observation is None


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


def test_tilted_scan_pair_uses_the_same_signed_axial_and_angular_coordinates():
    basis = _scan_basis(np.array([0., .8, .6]))
    # Local coordinates (along, across, up) = (3.05, 4, 1).
    point = np.array([[-4., 1.84, 2.63]])
    for shift in (0., -.8, .8):
        xyz = point + np.array([0., .8*shift, .6*shift])
        _, (bins, columns, _) = _project_scan(xyz, np.array([50]), basis)
        np.testing.assert_allclose(bins, [8 + 8*math.atan2(1, 4)/math.pi])
        np.testing.assert_array_equal(columns, [170 + round(10*shift)])


def test_texture_bins_keep_point_weights_and_exclude_unused_returns():
    basis = _scan_basis(np.array([1., 0., 0.]))
    # Interleave an isolated mark, unused intensities, out-of-range
    # points and ordinary returns sharing one of two neighbouring cells.
    xyz = np.array([[3.05, 4., 0.], [5.05, 4., 0.], [3.05, 1.5, 0.],
                    [3.15, 4., 0.], [3.05, 4., 0.], [3.05, 12., 0.],
                    [3.05, 4., 0.], [24., 4., 0.], [3.05, 4., 0.]])
    r = np.array([50, 166, 100, 120, 131, 255, 70, 255, 165], dtype=np.uint8)
    marks, projection = _project_scan(xyz, r, basis)
    distant, full = _texture(projection)
    expected = np.zeros((16, 280))
    expected[8, 170:172] = [-20., 20.]
    np.testing.assert_array_equal(full, expected)
    np.testing.assert_array_equal(distant, expected)
    assert marks.sum() == 4 and marks[4, 290] == 2
    # The remaining bright returns are outside the wall or range limits.
    r[1] = 165
    unmarked, ordinary = _project_scan(xyz, r, basis)
    assert unmarked.shape == marks.shape and unmarked.dtype == marks.dtype
    assert not unmarked.any()
    for grid in _texture(ordinary):
        np.testing.assert_array_equal(grid, expected)
    marks, empty = _project_scan(xyz[:0], r[:0], basis)
    for grid in (marks, *_texture(empty), *_texture(empty, half_strip=True)):
        assert not grid.any()


def test_half_strip_retry_does_not_mutate_or_reproject_the_original_scan():
    rng = np.random.default_rng(59)
    xyz = tunnel(rng)
    r = rng.integers(0, 256, len(xyz), dtype=np.uint8)
    _, projection = _project_scan(xyz, r, _scan_basis(np.array([1., 0., 0.])))
    original = _texture(projection)
    shifted = _texture(projection, half_strip=True)
    assert not np.array_equal(original[1], shifted[1])
    for half, expected in ((True, shifted), (False, original)):
        for actual, grid in zip(_texture(projection, half_strip=half), expected):
            np.testing.assert_array_equal(actual, grid)


def test_narrow_texture_restores_columns_before_masking_and_rechecking():
    for left in (0, 119, 159, 278):
        projection = (np.array([15.75, 15.75]), np.array([left, left+1]),
                      np.array([20, 60], dtype=np.uint8))
        for half, row in ((False, 15), (True, 0)):
            distant, full = _texture(projection, half_strip=half)
            expected = np.zeros((16, 280))
            expected[row, left:left+2] = [-10., 10.]
            np.testing.assert_array_equal(full, expected)
            expected[:, 120:160] = 0.
            np.testing.assert_array_equal(distant, expected)


def test_texture_window_clips_at_both_scan_ends_without_wrapping():
    # One return per bin; use direct means so the reference has no
    # padding or prefix-sum indexing in common with the fast path.
    x = np.arange(280)*.1 - 13.95
    xyz = np.column_stack((x, np.full(len(x), 4.), np.zeros(len(x))))
    r = np.random.default_rng(58).integers(5, 130, len(x), dtype=np.uint8)
    mean = np.array([r[max(0, i-6):i+7].mean() for i in range(len(r))])
    expected = ((r-mean)/2).clip(-24, 24)
    _, projection = _project_scan(xyz, r, _scan_basis(np.array([1., 0., 0.])))
    for half in (False, True):
        distant, full = _texture(projection, half_strip=half)
        np.testing.assert_array_equal(full[8], expected)
        np.testing.assert_array_equal(distant[8, :120], expected[:120])
        np.testing.assert_array_equal(distant[8, 160:], expected[160:])
        assert not distant[:, 120:160].any()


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


def test_stop_evidence_must_extend_beyond_one_patch():
    for shift in (-2, 0, 2):
        x = np.zeros((16, 280))
        x[15, 170:173] = [10., -20., 10.]
        x[0, 172:175] = [10., -20., 10.]  # same patch across the angular seam
        for strip, column, strength, expected in (
                (1, 180, 1., False), (8, 170, .01, False),
                (8, 170, 1., True), (15, 195, 1., True)):
            old = x.copy()
            old[strip, column:column+3] = strength*x[15, 170:173]
            new = np.roll(old, shift, axis=1)
            assert bool(_spread_support(old, new, shift*.1)) == expected
            # A second patch on only one visit is not supporting evidence.
            assert not _spread_support(old, np.roll(x, shift, axis=1), shift*.1)


def test_one_textured_patch_cannot_prove_a_stop_or_override_real_motion():
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    patch = np.array([[4.05, 4., 1.], [4.15, 4., 1.]])
    marks = np.repeat([[5., 4.5, 1.], [-6., -4.5, 1.5], [9., -4.5, 2.]], 12, axis=0)
    for record in (False, True):
        m = Motion()
        levels = np.array([130, 5], dtype=np.uint8)
        for i in range(8):
            assert m.add(i/2, patch, levels, normals, record) == (False, None)
        assert not m.stationary
        # A moving peak still supplies speed, even when support is local.
        assert m.add(4., patch-(1., 0., 0.), levels, normals, record) == (False, .5)
        m = Motion()
        levels = np.r_[levels, np.full(len(marks), 255, np.uint8)]
        for i in range(8):
            result = m.add(i/2, np.vstack((patch, marks)), levels, normals, record)
            assert result == (False, None if i < 4 else 0.)
        moved = np.vstack((patch, marks-(1., 0., 0.)))
        assert m.add(4., moved, levels, normals, record) == (False, None)


def test_shifted_stop_needs_three_consecutive_votes_and_never_bridges_a_gap():
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    # The second patch straddles the seam on the ordinary grid.
    xyz = np.array([[4.05, 4., 1.], [4.15, 4., 1.], [6.05, -4., -.02], [6.15, -4., .08]])
    levels = np.array([80, 10, 80, 10], dtype=np.uint8)
    for record in (False, True):
        for interruption in ('blank', 'one_patch', 'move', 'gap'):
            m = Motion()
            for i in range(7):
                assert m.add(i/2, xyz, levels, normals, record) == (i == 6, None)
                assert not m.stationary
            if interruption == 'gap':
                assert m.add(4., xyz, levels, normals, record) == (False, None)
                assert m._shifted_stops == 0
                continue
            r = levels.copy()
            moved = xyz
            if interruption == 'blank':
                r[:] = 33
            elif interruption == 'one_patch':
                r[-1] = 80
            else:
                moved = xyz + (.8, 0., 0.)
            assert not m.add(3.5, moved, r, normals, record)[0]
            for i in (8, 9, 10):
                assert m.add(i/2, xyz, levels, normals, record) == (i == 10, None)
            assert not m.add(5.5, xyz, levels, normals, record)[0]


def test_half_strip_recheck_recovers_motion_but_cannot_choose_another_shift():
    from tunnel import _confirm_travel
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    points = np.array([[3.05, 4., .033], [3.15, 4., .101],
                       [5.05, 4., -.071], [5.15, 4., -.113],
                       [7.05, 4., -.086], [7.15, 4., -.026]])
    r = np.array([59, 15, 109, 103, 10, 124], dtype=np.uint8)
    basis = _scan_basis(np.array([1., 0., 0.]))
    _, first = _project_scan(points, r, basis)
    for sign in (-1., 1.):
        shifted = points + (sign*.8, 0., .08)
        _, second = _project_scan(shifted, r, basis)
        assert _confirm_travel(sign*.8, first, second)
        for wrong in (-sign*.8, sign*.7, 0.):
            assert not _confirm_travel(wrong, first, second)
        for record in (False, True):
            m = Motion()
            for i in range(4):
                m.add(i/2, points, r, normals, record)
            assert m.add(2., shifted, r, normals, record) == (False, .4)


def test_vertical_bob_cannot_turn_two_unrelated_patches_into_a_stride():
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    # At y=4 the strip boundaries are z=0 and z=1.657. As one pair
    # enters a strip, another pair a metre away leaves it.
    points = np.array([[4.05, 4., -.02], [4.15, 4., .08],
                       [5.05, 4., 1.59], [5.15, 4., 1.64],
                       [-7.05, 4., -.08], [-7.15, 4., -.02],
                       [-4.05, -4., -.02], [-4.15, -4., .08]])
    levels = np.array([70, 10]*4, np.uint8)
    for sign in (-1., 1.):
        xyz = points*(1., 1., sign)
        for record in (False, True):
            for travel in (False, True):
                m = Motion()
                for i in range(7):
                    still, _ = m.add(i/2, xyz, levels, normals, record)
                assert still
                shift = (sign, 0., 0.) if travel else (0., 0., sign*.05)
                result = m.add(3.5, xyz+shift, levels, normals, record)
                assert result == (False, .5 if travel else None)
                assert not m.stationary


def test_expired_wall_votes_cannot_resume_a_stop_after_texture_loss():
    rng = np.random.default_rng(75)
    walls = tunnel(rng)
    normals = faces(walls)
    texture = rng.integers(5, 100, len(walls), dtype=np.uint8)
    marks = np.repeat([[5., 4.5, 1.], [-6., -4.5, 1.5], [9., -4.5, 2.]], 12, axis=0)
    for reflectors in (False, True):
        points = np.vstack((walls, marks)) if reflectors else walls
        levels = np.r_[texture, np.full(len(points)-len(walls), 255, np.uint8)]
        blank = levels.copy()
        blank[:len(walls)] = 33
        for missed in (1, 2):
            m = Motion()
            for i in range(17):
                lost = 8 <= i < 8+missed
                still, speed = m.add(i/2, points, blank if lost else levels, normals)
                # Each untextured scan spoils two pairs, two seconds apart.
                if i in (8, 12):
                    assert speed == (0. if reflectors else None)
                if missed == 1:
                    assert still == (i >= 6)
                else:
                    assert still == (6 <= i <= 8 or i >= 16), (reflectors, i)
                    if i in (9, 13):
                        assert not m.stationary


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


def test_reflector_and_texture_must_agree_before_speed_is_used():
    rng = np.random.default_rng(21)
    walls = tunnel(rng)
    normals = faces(walls)
    marks = np.repeat([[5., 4.5, 1.], [-6., -4.5, 1.5], [9., -4.5, 2.]], 12, axis=0)
    levels = np.r_[rng.integers(5, 100, len(walls), dtype=np.uint8), np.full(len(marks), 255, np.uint8)]
    base = np.vstack((walls, marks))
    for sign in (-1, 1):
        for wall, mark, expected in ((2., 2., 1.), (2., -2., None), (.3, 0., None),
                                     (0., .3, None), (.3, .3, .15)):
            m = Motion()
            for i in range(8):
                still, _ = m.add(i/2, base, levels, normals, record=True)
            assert still and m.trial_still
            moved = np.vstack((walls - (sign*wall, 0., 0.), marks - (sign*mark, 0., 0.)))
            still, speed = m.add(4., moved, levels, normals, record=True)
            assert not still and not m.trial_still and not m.stationary
            if expected is None:
                assert speed is None, (sign, wall, mark, speed)
            else:
                assert abs(speed - expected) < 1e-6, (sign, wall, mark, speed)


def test_near_wall_motion_can_veto_a_reflector_but_never_supply_speed():
    # All ordinary returns are in the +/-2 m strip excluded from the
    # off-centre profile, even after either of the imposed displacements.
    rng = np.random.default_rng(205)
    walls = wall(rng, (-.65, 4.), (.65, 4.), -1., 2., 1200)
    marks = np.repeat([[5.05, 4., 1.], [-6.05, -4., 1.5], [9.05, -4., 2.]], 12, axis=0)
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    levels = rng.integers(5, 100, len(walls), dtype=np.uint8)
    for record in (False, True):
        for sign in (-1, 1):
            for travel, marker, expected in ((1.2, -1.2, None), (.3, 0., None), (1.2, None, None),
                                             (1.2, 1.2, .6), (0., 1.2, .6), (0., 0., 0.)):
                before = walls
                after = walls - (sign*travel, 0., 0.)
                r = levels
                if marker is not None:
                    before = np.vstack((before, marks))
                    after = np.vstack((after, marks - (sign*marker, 0., 0.)))
                    r = np.r_[levels, np.full(len(marks), 255, np.uint8)]
                motion = Motion()
                for i in range(7):
                    still, _ = motion.add(i/2, before, r, normals, record=record)
                    assert not still  # a spot abreast cannot prove a stop
                still, speed = motion.add(3.5, after, r, normals, record=record)
                assert not still and not motion.trial_still
                if expected is None:
                    assert speed is None, (record, sign, travel, marker, speed)
                else:
                    assert abs(speed - expected) < 1e-6, (record, sign, travel, marker, speed)


def test_stronger_full_wall_motion_can_veto_but_not_replace_distant_travel():
    rng = np.random.default_rng(48)
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    near = wall(rng, (-.6, 4.), (.6, 4.), -1., 2., 1200)
    outer = np.array([[4.05, 4., 1.], [4.15, 4., 1.], [6.05, -4., 1.], [6.15, -4., 1.]])
    xyz = np.vstack((near, near*(1., -1., 1.), outer))
    r = np.r_[rng.integers(5, 100, 2*len(near), dtype=np.uint8),
              np.array([60, 30, 30, 60], dtype=np.uint8)]
    changed = r.copy()
    changed[-1] = 33  # still a clear distant peak, weaker than the full wall
    for record in (False, True):
        for sign in (-1., 1.):
            for shift, expected in ((-.8, None), (.3, None), (0., .4), (.4, .4), (.8, .4)):
                m = Motion()
                for i in range(7):
                    still, _ = m.add(i/2, xyz, r, normals, record)
                assert still
                moved = xyz.copy()
                moved[:-4, 0] += sign*shift
                moved[-4:, 0] += sign*.8
                assert m.add(3.5, moved, changed, normals, record) == (False, expected)
                assert not m.stationary


def test_unmatched_strips_reduce_peak_strength_but_cannot_produce_a_match():
    for shared in (False, True):
        old, new = np.zeros((2, 16, 280))
        old[1, 70], new[2, 70] = 3., 4.
        assert _peak(old, new, shared) is None
        # Only strip 5 matches, but both scans have total energy 25.
        old[5, 70], new[5, 70] = 4., 3.
        score = 12. / math.sqrt(25.*25. + 1e-6)
        np.testing.assert_allclose(_peak(old, new, shared), (0., score, score))


def test_shared_texture_score_matches_explicit_overlap_at_each_shift():
    rng = np.random.default_rng(47)
    for shift in (-39, -11, 0, 13, 39):
        old = rng.normal(size=(16, 280))
        new = np.roll(old, shift, axis=1) + rng.normal(scale=.3, size=old.shape)
        old[:, 120:160] = new[:, 120:160] = 0.
        scores = []
        for start in range(81):
            cols = np.arange(200)
            mask = (abs(cols+40-139.5) > 20) & (abs(cols+start-139.5) > 20)
            a, b = old[:, 40:240][:, mask], new[:, start:start+200][:, mask]
            scores.append((a*b).sum()/math.sqrt((a*a).sum()*(b*b).sum()+1e-6))
        best = scores[shift+40]
        runner = max(s for k, s in enumerate(scores) if abs(k-shift-40) > 4)
        np.testing.assert_allclose(_peak(old, new, shared=True), (shift*.1, best, best-runner),
                                   rtol=0., atol=1e-12)


def test_crossing_the_side_strip_requires_two_matching_distant_patches():
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    # A bright contrast pair enters the excluded strip while another
    # leaves it. Neither can support a match on both visits.
    near = np.array([[-2.65, 4., 1.], [-2.55, 4., 1.], [1.35, 4., -1.], [1.45, 4., -1.]])
    outer = np.array([[4.05, 4., 1.], [4.15, 4., 1.], [7.05, -4., 1.], [7.15, -4., 1.]])
    for sign in (-1., 1.):
        for patches in (0, 1, 2):
            points = np.vstack((near, outer[:2*patches]))*(sign, 1., 1.)
            levels = np.array([5, 130, 130, 5]+[60, 30]*patches, dtype=np.uint8)
            for record in (False, True):
                m = Motion()
                for i in range(4):
                    m.add(i/2, points, levels, normals, record)
                moved = points + (sign*1.2, 0., 0.)
                still, speed = m.add(2., moved, levels, normals, record)
                assert not still
                if patches < 2:
                    assert speed is None
                else:
                    assert abs(speed-.6) < 1e-9
                    # The two distant patches still agree with each other
                    # but now disagree with the dominant full-wall shift.
                    moved[len(near):, 0] -= sign*.4
                    assert m.add(2.5, moved, levels, normals, record) == (False, None)


def test_different_patches_crossing_the_side_strip_cannot_renew_a_stop():
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    # Two strong pairs meet two weaker pairs at the same axial bins on
    # opposite visits. The common region still shows the 1.2 m shift.
    points = np.array([(base+dx, 4., 1.) for base in (-3.65, -2.45, 1.25, 2.45)
                       for dx in (0., .1)])
    levels = np.array([60, 30, 130, 5, 130, 5, 60, 30], dtype=np.uint8)
    for sign in (-1., 1.):
        xyz = points*(sign, 1., 1.)
        for record in (False, True):
            m = Motion()
            for i in range(7):
                still, _ = m.add(i/2, xyz, levels, normals, record)
            assert still
            moved = xyz + (sign*1.2, 0., 0.)
            for t in (3.5, 4., 4.5):
                assert m.add(t, moved, levels, normals, record) == (False, None)
                assert not m.stationary


def test_moving_foreground_cannot_cancel_a_stationary_distant_background():
    rng = np.random.default_rng(53)
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    near = wall(rng, (-.6, 4.), (.6, 4.), -1., 2., 1200)
    outer = np.array([[4.05, 4., 1.], [4.15, 4., 1.], [6.05, -4., 1.], [6.15, -4., 1.]])
    xyz = np.vstack((near, near*(1., -1., 1.), outer))
    levels = np.r_[rng.integers(5, 100, 2*len(near), dtype=np.uint8),
                   np.array([60, 30, 30, 60], dtype=np.uint8)]
    changed = levels.copy()
    changed[-1] = 42
    for record in (False, True):
        m = Motion()
        for i in range(7):
            m.add(i/2, xyz, levels, normals, record)
        moved = xyz.copy()
        moved[:-4, 0] += 1.2
        assert m.add(3.5, moved, changed, normals, record) == (True, 0.)
        assert m.stationary[-1] == 3.5


def test_distributed_wall_motion_breaks_a_stop_when_distant_texture_disappears():
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    outer = np.array([[4.05, 4., 1.], [4.15, 4., 1.], [6.05, -4., 1.], [6.15, -4., 1.]])
    patch = np.array([[.05, 4., 1.], [.15, 4., 1.]])
    for both_sides in (False, True):
        near = np.vstack((patch, patch*(1., -1., 1.))) if both_sides else patch
        points = np.vstack((near, outer))
        levels = np.array([130, 5]*(len(near)//2) + [60, 30, 30, 60], dtype=np.uint8)
        obscured = levels.copy()
        obscured[-4:] = 33
        for record in (False, True):
            for shift in (-1.2, 0., 1.2):
                m = Motion()
                for i in range(7):
                    still, speed = m.add(i/2, points, levels, normals, record)
                assert still and speed == 0.
                still, speed = m.add(3.5, points + (shift, 0., 0.), obscured, normals, record)
                assert speed is None
                assert still == (not both_sides or shift == 0.)
                if not still:
                    assert not m.stationary
                    assert not m.add(4., points, levels, normals, record)[0]
                    assert not m.add(4.5, points, levels, normals, record)[0]


def test_half_strip_motion_veto_only_breaks_a_held_stop_with_distributed_support():
    normals = np.repeat([[0., 0., 1.], [0., 1., 0.]], 12, axis=0)
    outer = np.array([[4.05, 4., 1.], [4.15, 4., 1.], [6.05, -4., 1.], [6.15, -4., 1.]])
    # Each near pair straddles the original angular seam. Only the
    # shifted grid sees both points together before and after the bob.
    patch = np.array([[.05, 4., -.02], [.15, 4., .08]])
    for both_sides in (False, True):
        near = np.vstack((patch, patch*(1., -1., 1.))) if both_sides else patch
        points = np.vstack((near, outer))
        levels = np.array([130, 5]*(len(near)//2) + [60, 30, 30, 60], dtype=np.uint8)
        obscured = levels.copy()
        obscured[-4:] = 33
        for record in (False, True):
            for shift in (-1.2, 0., 1.2):
                m = Motion()
                for i in range(7):
                    still, _ = m.add(i/2, points, levels, normals, record)
                assert still
                held = not both_sides or shift == 0.
                moved = points + (shift, 0., .05)
                assert m.add(3.5, moved, obscured, normals, record) == (held, None)
                assert len(m.stationary) == (3 if held else 0)
                assert m.add(4., moved, obscured, normals, record) == (False, None)


def test_slow_texture_motion_releases_stop_without_reflectors():
    rng = np.random.default_rng(43)
    walls = tunnel(rng)
    normals = faces(walls)
    r = rng.integers(5, 100, len(walls), dtype=np.uint8)
    for sign in (-1, 1):
        m = Motion()
        for i in range(8):
            still, _ = m.add(i/2, walls, r, normals)
        assert still
        still, speed = m.add(4., walls - (sign*.3, 0., 0.), r, normals)
        assert not still and not m.stationary and abs(speed - .15) < 1e-6
        # Two more stationary votes cannot immediately revive the old stop.
        for t in (4.5, 5.):
            assert m.add(t, walls, r, normals) == (False, 0.)


def test_motion_pairs_must_keep_the_same_tunnel_axis_between_scans():
    rng = np.random.default_rng(44)
    points = tunnel(rng)
    r = rng.integers(5, 100, len(points), dtype=np.uint8)
    for case in ('alternating', 'turn', 'bend', 'gradual_return'):
        m = Motion()
        for i in range(16):
            degrees = {'alternating': (i % 2)*55,
                       'turn': 70 if i == 8 else 0,
                       'bend': i*2,
                       'gradual_return': max(0, 18-9*abs(i-8))}[case]
            a = math.radians(degrees)
            normals = np.repeat([[0., 0., 1.], [math.sin(a), math.cos(a), 0.]], 12, axis=0)
            still, speed = m.add(i/2, points, r, normals, record=True)
            if case == 'alternating':
                assert (still, speed) == (False, None) and len(m.scans) == 1
            elif case == 'bend' or i < 8:
                assert still == (i >= 6) and speed == (0. if i >= 4 else None)
            else:
                # After the last incompatible axis, rebuild a two-second
                # pair, then accumulate three supported stops from scratch.
                assert speed == (0. if i >= 13 else None), (case, i)
                assert still == (i >= 15) and bool(m.trial_still) == still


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
