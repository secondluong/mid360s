"""Frame arithmetic of map_frame. Needs rospy + numpy, so run it in the container:

    docker exec myview-lidar-bridge-ros bash -c \
      'source /opt/ros/noetic/setup.bash && cd /opt/myview-relay/scripts && python3 test_map_frame.py'
"""

import collections
import contextlib
import math
import os
import struct
import tempfile

import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, PointCloud2, PointField
from std_msgs.msg import Bool, Header

os.environ.pop("ELEVATOR_LOG_DIR", None)   # .env's: the tests' rides are not the board's
import map_frame
import node_kill
from elevator import RideDetector
from map_frame import (ARRIVE_M, BRIDGE_MAX_S, CAR_OUT_M, CAR_OVER, CarWalls, Climb, EXIT_POSES, WALKED_SEEN, WALKED_TRIES, livox_xyz, FLOOR_FIT, FLOOR_SHIFT_M, JOIN_SHIFT_M, FLOOR_WIDE_DEG, IDENTITY, LEVEL_STEP_DEG, LEVEL_WINDOW_S, STUCK_S, Floor,
                       Gyro, MapFrame, Plumb, cloud_xyz, find_floor, heading_off, move_cloud, move_point, q_inv, q_mul,
                       may_fit, q_turn, shift_frame, tie_frames, tie_heading, turn_frame, turn_of, wall_cells, xyz_cloud,
                       RUN_CLOUDS, RUN_LAST, RUN_MAX_DEG, RUN_NEXT, RUN_SEEN, RUN_SHARP, RUN_STEP_M, at_lidar_height, thin, wall_run)


def quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def close(a, b, tol=1e-6):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_rotation_vector_and_quaternion_agree():
    q = q_turn((0.0, 0.0, 0.5))
    assert close(q, quat(0.0, 0.0, 0.5))
    assert close(turn_of(q_mul(q_turn((0.3, -0.2, 0.1)), q_inv(q_turn((0.3, -0.2, 0.1))))), (0.0, 0.0, 0.0))
    assert close(turn_of(q_turn((0.3, -0.2, 0.1))), (0.3, -0.2, 0.1))
    # The long way round comes back as the short one.
    assert close(turn_of(q_turn((0.0, 0.0, 2 * math.pi - 0.2))), (0.0, 0.0, -0.2))


def test_move_point_rotates_all_axes_before_translating():
    q = quat(.37, -.81, 1.42)
    xyz = (1.2, -3.4, 5.6)
    rotated = q_mul(q_mul(q, (*xyz, 0.)), q_inv(q))[:3]
    for offset in ((0., 0., 0.), (7., -2., .53)):
        expected = tuple(r + d for r, d in zip(rotated, offset))
        assert close(move_point((q, offset), *xyz), expected, 1e-12)


def test_move_point_matches_matrix_arithmetic_with_mixed_precision():
    for rotation_type in (float, np.float32, np.float64):
        q = tuple(map(rotation_type, quat(.37, -.81, 1.42)))
        for point_type in (float, np.float32, np.float64):
            x, y, z = map(point_type, (1.2, -3.4, 5.6))
            offset = tuple(map(point_type, (7., -2., .53)))
            expected = tuple(a*x + b*y + c*z + d for (a, b, c), d in zip(map_frame.q_matrix(q), offset))
            actual = move_point((q, offset), x, y, z)
            assert actual == expected
            assert tuple(map(type, actual)) == tuple(map(type, expected))


def test_vertical_acceleration_matches_the_full_rotation_used_during_a_restart():
    for q in (quat(0., 0., 0.), quat(.4, -.7, 1.3), quat(-1.6, .1, -2.4), (0., 1., 0., 0.)):
        for a in ((0., 0., 0.), (0., 0., 9.81), (2., -3., 8.4), (-1., 4., -6.)):
            expected = tuple(x*a[0] + y*a[1] + z*a[2] for x, y, z in map_frame.q_matrix(q))
            assert map_frame.q_rotate(q, *a) == expected
            assert map_frame.q_vertical(q, *a) == expected[2]


def test_tied_frame_puts_the_new_pose_on_the_held_one():
    held, held_q = (12.0, -3.0, 9.4), quat(0.02, 0.03, 2.1)
    new, new_q = (0.03, -0.01, 0.02), quat(0.02, 0.03, 0.0)
    T = tie_frames(held, held_q, new, new_q)
    assert close(move_point(T, *new), held)
    assert close(q_mul(T[0], new_q), held_q)
    # One metre ahead of the new instance is one metre along the held heading.
    assert close(move_point(T, 1.03, -0.01, 0.02), (12.0 + math.cos(2.1), -3.0 + math.sin(2.1), 9.4))


def test_tied_frame_levels_a_map_that_started_tilted():
    # The device is held level; the new Point-LIO believes it is pitched 3°,
    # so its floor climbs. Tied, a point 10 m ahead on that floor is level again.
    T = tie_frames((5.0, 5.0, -7.0), quat(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), quat(0.0, math.radians(3), 0.0))
    ahead = (10 * math.cos(math.radians(3)), 0.0, -10 * math.sin(math.radians(3)))
    assert close(move_point(T, *ahead), (15.0, 5.0, -7.0))


def turn_at(rate, bias, seconds, gyro, t0=0.0, lio=None):
    """Feed a constant turn (rad/s, body frame) with a constant gyro bias."""
    q = lio or (0.0, 0.0, 0.0, 1.0)
    for i in range(int(seconds * 200)):
        t = t0 + (i + 1) / 200
        q = q_mul(q, q_turn([r / 200 for r in rate]))
        gyro.add(t, *[r + b for r, b in zip(rate, bias)])
        if i % 20 == 19:
            gyro.learn(t - 0.05, q_mul(quat(0.1, 0.2, 0.3), q))   # Point-LIO's own frame, stamped late
    return q


def test_scan_orientation_interpolates_both_ends_in_the_body_frame():
    gyro = Gyro()
    pose = quat(.2, -.3, .7)
    for i in range(101):
        gyro.add(i/200, 0., 0., 1.)
    for start, end in ((.102, .153), (.3, .5), (.302, .5), (.102, .103)):
        expected = q_mul(pose, q_turn((0., 0., end-start)))
        assert close(gyro.scan_orientation(start, pose, end), expected, 1e-8)
    # The lookup used by lift and texture tracking still rounds down.
    assert close(gyro.at(.102), q_turn((0., 0., .1)))


def test_scan_orientation_does_not_extrapolate_or_cross_imu_holes():
    gyro = Gyro()
    pose = quat(.2, -.3, .7)
    assert gyro.scan_orientation(0., pose, .05) is pose
    for i in range(101):
        gyro.add(i/200, 0., 0., 1.)
    for start, end in ((.1, .099), (.2, .51), (-.001, .1), (0., .4)):
        assert gyro.scan_orientation(start, pose, end) is pose
    gyro.add(.54, 0., 0., 1.)
    gyro.add(.545, 0., 0., 1.)
    for start, end in ((.45, .545), (.52, .545), (.45, .52)):
        assert gyro.scan_orientation(start, pose, end) is pose
    assert close(gyro.scan_orientation(.54, pose, .545), q_mul(pose, q_turn((0., 0., .005))))
    gyro.add(.8, 0., 0., 1.)
    assert gyro.scan_orientation(.53, pose, .8) is pose
    gyro.add(.805, float('nan'), 0., 1.)
    assert gyro.scan_orientation(.8, pose, .803) is pose
    assert gyro.scan_orientation(.8, pose, .805) is pose


def test_gyro_at_returns_the_last_covered_sample_across_the_search_boundary():
    gyro = Gyro()
    assert gyro.at(0.) is gyro.q
    for i in range(16):
        gyro.hist.append((i // 2, quat(0., 0., .01 * i)))
    for t, index in ((-1., 0), (0., 1), (3., 7), (3.99, 7), (4., 9), (4.01, 9), (8., 15)):
        assert gyro.at(t) is gyro.hist[index][1]
    gyro.hist.clear()
    for i in range(401):
        gyro.add(i / 200, 0., 0., .1)
    assert gyro.at(.99) is gyro.hist[0][1]
    assert gyro.at(1.502) is gyro.hist[100][1]


def test_gyro_small_turns_and_history_at_the_one_second_boundary():
    for angle in (0., 1e-12, 1e-9, 1.1e-9, .3):
        gyro = Gyro()
        gyro.add(0., 0., 0., 0.)
        gyro.add(.125, 0., -8 * angle, 0.)
        assert close(gyro.q, (0., -math.sin(angle / 2), 0., math.cos(angle / 2)), 1e-15)
    held = gyro.q
    gyro.add(1., 0., 0., 2.)  # Do not integrate across a gap.
    assert gyro.q == held and gyro.lost_t == 1. and gyro.hist[0][0] == 0.
    gyro.add(1.125, 0., 0., 0.)
    assert gyro.hist[0] == (.125, held)
    gyro.add(1.126, 0., 0., 0.)
    assert gyro.hist[0] == (1., held)


def test_gyro_learns_its_bias_from_point_lio():
    bias = (-0.033, 0.002, -0.012)   # what the Mid-360 showed on the table
    gyro = Gyro()
    turn_at((0.0, 0.0, 0.0), bias, 20, gyro)
    q = turn_at((0.2, -0.3, 0.8), bias, 40, gyro, t0=20.0)
    assert close(gyro.bias, bias, 2e-3), gyro.bias
    # Then Point-LIO goes away for five seconds of turning.
    before = gyro.q
    truth = (0.0, 0.0, 0.0, 1.0)
    for i in range(1000):
        truth = q_mul(truth, q_turn((0.1 / 200, 0.0, -0.5 / 200)))
        gyro.add(60.0 + (i + 1) / 200, 0.1 + bias[0], bias[1], -0.5 + bias[2])
    off = turn_of(q_mul(q_inv(truth), q_mul(q_inv(before), gyro.q)))
    assert math.degrees(math.sqrt(sum(e * e for e in off))) < 0.6, off


def test_gyro_does_not_learn_from_a_point_lio_jump():
    gyro = Gyro()
    for i in range(2000):
        t = (i + 1) / 200
        gyro.add(t, 0.0, 0.0, 0.0)
        if i % 20 == 19:
            gyro.learn(t, quat(0.0, 0.0, 0.3 * (i // 20)))   # 0.3 rad every 0.1 s
    assert close(gyro.bias, (0.0, 0.0, 0.0))


def test_turned_frame_takes_the_gyro_heading_and_keeps_the_place():
    # Tied in the car; Point-LIO then turned 4° on the way out that the gyro did not.
    ref = quat(0.02, -0.03, 1.2)                       # heading before the car, gyro taken off
    gyro = quat(0.0, 0.0, 0.7)                         # what the gyro has turned since
    raw_q = q_mul(quat(0.0, 0.0, math.radians(4.0)), q_mul(quat(0.02, -0.03, 0.0), gyro))
    T = (quat(0.0, 0.0, 1.2), (5.0, -2.0, -7.1))
    raw = (1.5, 0.4, 0.1)
    angle = heading_off(T, ref, gyro, raw_q)
    assert abs(math.degrees(angle) + 4.0) < 0.05, math.degrees(angle)
    T2 = turn_frame(T, angle, raw)
    assert close(move_point(T2, *raw), move_point(T, *raw))
    want, got = q_mul(ref, gyro), q_mul(T2[0], raw_q)
    assert abs(yaw_of(want) - yaw_of(got)) < 1e-3, (yaw_of(want), yaw_of(got))
    # A point 10 m ahead of the device swings by 10 m × 4°.
    a, b = move_point(T, 11.5, 0.4, 0.1), move_point(T2, 11.5, 0.4, 0.1)
    assert abs(math.dist(a, b) - 10 * math.radians(4.0)) < 0.01
    # Nothing to turn: the frame stays.
    assert abs(heading_off(T2, ref, gyro, raw_q)) < 1e-3


def room(rng, n=40000):
    """Points on the walls, floor and ceiling of an L-shaped lobby with a corridor off it."""
    segs = [((0, 0), (8, 0)), ((8, 0), (8, 5)), ((8, 5), (3, 5)), ((3, 5), (3, 9)), ((3, 9), (0, 9)), ((0, 9), (0, 0)),
            ((8, 2), (20, 2)), ((8, 3.8), (20, 3.8))]
    pts = []
    for (ax, ay), (bx, by) in segs:
        u = rng.random(n // len(segs))
        pts.append(np.stack([ax + (bx - ax) * u, ay + (by - ay) * u, rng.random(len(u)) * 2.8], axis=1))
    flat = np.stack([rng.random(n // 4) * 8, rng.random(n // 4) * 9, np.zeros(n // 4)], axis=1)
    return np.concatenate(pts + [flat, flat + (0, 0, 2.8)])


def seen_again(rng, yaw, d, slope=(0.0, 0.0), z=1.2):
    """The lobby end of room() as a new instance has it: turned by yaw about
    the device, d out, and sloping. Returns (truth, as seen, device there, device as seen)."""
    here = np.array([4.0, 3.0, z])
    true = room(rng, 20000)
    true = true[np.hypot(true[:, 0] - 4, true[:, 1] - 3) < 7]
    T = shift_frame(((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), yaw, here - d, d, slope)   # as seen → truth
    back = (q_inv(T[0]), tuple(-v for v in move_point((q_inv(T[0]), (0.0, 0.0, 0.0)), *T[1])))
    R = np.array([[move_point((back[0], (0, 0, 0)), *e)[i] for e in np.eye(3)] for i in range(3)])
    return true, true @ R.T + back[1], here, here - d


def test_a_floor_seen_again_is_found_where_it_was():
    rng = np.random.default_rng(1)
    floor = Floor(0.0)
    floor.add(room(rng).astype(np.float32), 1.2)
    # Back after two rides: 2.5° and (0.4, -0.3, 0.25) m out, and only the lobby end in view.
    true, off, _, was = seen_again(rng, math.radians(2.5), np.array([0.4, -0.3, 0.25]))
    walls = off[(off[:, 2] > was[2] + 0.2) & (off[:, 2] < was[2] + 1.5), :2]
    yaw, dx, dy, fit = find_floor(floor.cells, walls, was[:2])
    assert abs(math.degrees(yaw) - 2.5) <= 0.5 and abs(dx - 0.4) <= 0.11 and abs(dy + 0.3) <= 0.11, (
        math.degrees(yaw), dx, dy, fit)
    assert fit > 0.8, fit
    # With the plan fitted, the ceiling says how far out the height is.
    T = shift_frame(((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), yaw, was, (dx, dy, 0.0))
    fitted = np.array([move_point(T, *p) for p in off])
    up = floor.height_off(fitted, was[2])
    assert up is not None and abs(up[0] - 0.25) <= 0.03 and up[1:] == (0.0, 0.0), up
    # The frame moved by all that puts the new points on the old ones.
    T = shift_frame(((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), yaw, was, (dx, dy, up[0]))
    back = np.array([move_point(T, *p) for p in off[::400]])
    assert np.abs(back - true[::400]).max() < 0.2, np.abs(back - true[::400]).max()


def test_a_floor_seen_again_turned_further_is_looked_for_further():
    # What the field had after three rides: 7.5° out, with a search to 5°.
    rng = np.random.default_rng(6)
    floor = Floor(0.0)
    floor.add(room(rng).astype(np.float32), 1.2)
    for out in (7.5, -11.0):
        _, off, _, was = seen_again(rng, math.radians(out), np.array([0.4, -0.3, 0.0]))
        walls = off[(off[:, 2] > was[2] + 0.2) & (off[:, 2] < was[2] + 1.5), :2]
        yaw, dx, dy, fit = find_floor(floor.cells, walls, was[:2])
        assert abs(math.degrees(yaw)) == 5.0 and fit < 0.8, (math.degrees(yaw), fit)   # as far as it went
        yaw, dx, dy, fit = find_floor(floor.cells, walls, was[:2], wide_deg=FLOOR_WIDE_DEG)
        assert abs(math.degrees(yaw) - out) <= 0.5 and abs(dx - 0.4) <= 0.11 and abs(dy + 0.3) <= 0.11, (
            math.degrees(yaw), dx, dy, fit)
        assert fit > 0.8, fit
    # The node does look that far: its frame ends up turned by all of it.
    m = MapFrame.__new__(MapFrame)
    m.tunnel = map_frame.Tunnel()
    m.T, m.landed, m.q_hist, m.inst, m.steps = IDENTITY, None, collections.deque(), 0, collections.deque()
    m._back_on_floor([floor], off.astype(np.float32), tuple(was))
    assert abs(math.degrees(turn_of(m.T[0])[2]) + 11.0) < 0.6 and m.refit["floor"] is floor
    assert np.abs(np.array(move_point(m.T, *was)) - (4.0, 3.0, 1.2)).max() < 0.12, move_point(m.T, *was)
    # Within the first range nothing changes, and no further turn is tried.
    _, off, _, was = seen_again(rng, math.radians(2.5), np.array([0.4, -0.3, 0.0]))
    walls = off[(off[:, 2] > was[2] + 0.2) & (off[:, 2] < was[2] + 1.5), :2]
    assert find_floor(floor.cells, walls, was[:2]) == find_floor(floor.cells, walls, was[:2], wide_deg=FLOOR_WIDE_DEG)


def test_a_floor_seen_again_sloping_is_levelled():
    rng = np.random.default_rng(5)
    floor = Floor(0.0)
    floor.add(room(rng).astype(np.float32), 1.2)
    true, off, here, was = seen_again(rng, 0.0, np.array([0.0, 0.0, 0.1]), slope=(0.03, -0.02))
    up = floor.height_off(off, was[2], slope=True)
    assert up is not None and abs(up[1] - 0.03) < 0.004 and abs(up[2] + 0.02) < 0.004, up
    dz = up[0] + up[1] * was[0] + up[2] * was[1]
    assert abs(dz - 0.1) < 0.03, dz
    T = shift_frame(((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), 0.0, was, (0.0, 0.0, dz), up[1:])
    back = np.array([move_point(T, *p) for p in off[::400]])
    assert np.abs(back - true[::400]).max() < 0.08, np.abs(back - true[::400]).max()


def test_ceiling_slope_limit_is_independent_of_map_heading():
    x, y = np.mgrid[-5:5:.2, -5:5:.2].reshape(2, -1) + .1
    ceiling = np.column_stack((x, y, np.full_like(x, 6.)))
    floor = Floor(1.2)
    floor.add(ceiling, 1.2)
    for degrees in (0., 30., 45., 90., 135., 225.):
        a = math.radians(degrees)
        for grade in (.17, .19):
            sx, sy = grade * math.cos(a), grade * math.sin(a)
            seen = ceiling.copy()
            seen[:, 2] -= .2 + sx*x + sy*y
            up = floor.height_off(seen, 1.2, slope=True)
            if grade < map_frame.TOP_SLOPE:
                assert np.allclose(up, (.2, sx, sy)), (degrees, up)
            else:
                assert up is None, (degrees, up)


def test_tilt_levels_a_known_plane_about_the_translated_pivot():
    pivot = np.array([74., -83., 4.2])
    shift = np.array([1., -.4, .3])
    yaw = math.radians(38.)
    for deg in (0., .2, 5., 9.9):
        a = math.radians(deg)
        for heading in (0., .7, -2.4):
            slope = (math.tan(a)*math.cos(heading), math.tan(a)*math.sin(heading))
            move = shift_frame(IDENTITY, yaw, pivot, shift, slope)
            assert close(move_point(move, *pivot), pivot + shift, 1e-10)
            # Construct the 100 m baseline independently of shift_frame.
            direction = heading - yaw
            along = np.array([math.cos(a)*math.cos(direction), math.cos(a)*math.sin(direction), -math.sin(a)])
            end = move_point(move, *(pivot + 100*along))
            expected = pivot + shift + 100*np.array([math.cos(heading), math.sin(heading), 0.])
            assert close(end, expected, 1e-9), (deg, heading, end)


def test_tilt_keeps_the_pivot_fixed_on_an_already_transformed_map():
    m = bare_node(0.)
    m.T = (quat(.13, -.23, 1.4), (23., -17., 8.))
    m.leaned = [0., 0., 0., 0.]
    raw = (300., -450., 17.)
    pivot = move_point(m.T, *raw)
    slopes = ((0., 0.), (1e-12, 0.), (.012, -.031), (-.1, .08))
    for slope in slopes:
        move = shift_frame(IDENTITY, 0., pivot, (0., 0., 0.), slope)
        expected = (q_mul(move[0], m.T[0]), move_point(move, *m.T[1]))
        m._tilt(slope, pivot)
        assert m.T == expected
        assert close(move_point(m.T, *raw), pivot, 1e-10)
    assert m.leaned[:2] == [sum(axis) for axis in zip(*slopes)]


def test_continuous_level_projection_requires_same_slope_and_rotation():
    from unittest.mock import Mock
    m = bare_node(0.)
    m.up = Mock()
    m.up.slope.return_value = (0., 0., 12.)
    first = m._up_in_map(centered=True)
    assert first == (0., 0., 0., 12.)
    m.T = (m.T[0], (10., -5., 2.))
    assert m._up_in_map(centered=True) is first
    m.T = (quat(0., math.radians(5.), 0.), m.T[1])
    rotated = m._up_in_map(centered=True)
    assert abs(rotated[2] - 5.) < 1e-9
    m.up.slope.return_value = (0., 0., 13.)
    assert m._up_in_map(centered=True) == (*rotated[:3], 13.)
    m.up.slope.return_value = (0.1, 0., 13.)
    assert m._up_in_map(centered=True)[0] != rotated[0]
    m.up.slope.return_value = None
    assert m._up_in_map(centered=True) is None


def test_invalid_or_inverted_gravity_cannot_tilt_the_map():
    from unittest.mock import Mock
    m = bare_node(0.)
    m.up = Mock()
    for angle, sx in ((90., 0.), (175., 0.), (0., np.nan), (0., np.inf)):
        m.up.slope.return_value = (sx, 0., 12.)
        before = m.T = (quat(0., math.radians(angle), 0.), (1., 2., 3.))
        assert m._up_in_map() is None
        m._level((0., 0., 0.))
        m._keep_level()
        assert m.T is before
    m.up.where.assert_not_called()


def test_ceiling_limit_is_at_the_aligned_device_not_the_map_origin():
    x, y = np.mgrid[-5:5:.2, -5:5:.2].reshape(2, -1) + .1
    for origin in (0., 80., -80.):
        floor = Floor(1.2)
        top = np.column_stack((origin + x, y, np.full_like(x, 5.)))
        floor.add(top, 1.2)
        for dz in (.25, 1.48, 1.52, 2.):
            # A horizontal fit moves the device 1 m before levelling.
            here = (origin - 1., 0., 1.2)
            observed = top - (1., 0., dz)
            observed[:, 2] -= .03 * x
            up, _ = MapFrame._floor_correction(floor, observed, here, (0., 1., 0., .9), True, False)
            if dz > 1.5:
                assert up == (0., 0., 0.), (origin, dz, up)
            else:
                assert abs(up[0] + origin*up[1] - dz) < .005, (origin, dz, up)
                assert abs(up[1] - .03) < .001, up


def test_diagonal_ceiling_strip_cannot_set_cross_corridor_tilt():
    # Ten metres along each axis, only three cells across. Support for
    # a height translation, not for tilting the rest of the building.
    x, side = np.mgrid[-10:10:.2, -1:2].reshape(2, -1)
    top = np.column_stack((x + .1, x + .1 + side*.2, np.full_like(x, 3.)))
    floor = Floor(1.2)
    floor.add(top, 1.2)
    top[:, 2] -= .25 + side*.02
    up = floor.height_off(top, 1.2, slope=True)
    assert close(up, (.25, 0., 0.)), up


def test_remote_ceiling_patch_cannot_give_a_corridor_false_width():
    x = np.arange(-12., 12., .2) + .1
    for diagonal in (False, True):
        strip = np.vstack([np.column_stack((x, (x if diagonal else x*0) + d)) for d in (-.2, 0., .2)])
        patch = np.array([(-18.9 + .2*k, 22.1) for k in range(4)])
        xy = np.vstack((strip, patch))
        top = np.column_stack((xy, np.full(len(xy), 4.)))
        floor = Floor(1.2)
        floor.add(top, 1.2)
        top[:, 2] -= .2
        top[-4:, 2] -= .35
        # These four cells alone make the short-axis spread exceed 2 m.
        assert np.linalg.eigvalsh(np.cov(xy.T, bias=True))[0] >= map_frame.TOP_REACH_M**2
        assert close(floor.height_off(top, 1.2, slope=True), (.2, 0., 0.))
        # Too much variation even for a vertical translation: do nothing.
        top[:len(strip), 2] -= .03 * strip[:, 0]
        assert floor.height_off(top, 1.2, slope=True) is None


def test_broad_ceiling_is_refitted_without_a_remote_patch():
    x, y = np.mgrid[-4:4:.2, -4:4:.2].reshape(2, -1) + .1
    xy = np.vstack((np.column_stack((x, y)), [[20.1 + .2*k, 12.1] for k in range(6)]))
    top = np.column_stack((xy, np.full(len(xy), 4.)))
    floor = Floor(1.2)
    floor.add(top, 1.2)
    top[:, 2] -= .2 + .012*xy[:, 0] - .015*xy[:, 1]
    top[-6:, 2] -= .09  # within the residual gate but well outside the room
    assert close(floor.height_off(top, 1.2, slope=True), (.2, .012, -.015))


def test_ceiling_maxima_match_single_scan_keys_even_with_distant_returns():
    rng = np.random.default_rng(74)
    for dtype in (np.float32, np.float64):
        # Several observations in each cell, including negative coordinates.
        xy = np.mgrid[-40:40, -15:15].reshape(2, -1).T * map_frame.TOP_CELL + .03
        top = np.column_stack((xy, rng.uniform(2.1, 3., len(xy)))).astype(dtype)
        lower = top.copy()
        lower[:, 2] -= .2
        dense = np.vstack((lower, top, lower))
        rng.shuffle(dense)
        for extra in ([], [[-5000., 5000., 2.5]]):
            extra = np.asarray(extra, dtype=dtype).reshape(-1, 3)
            # A single outlier must not cause a room-sized grid to grow
            # to the size of a city. Both paths produce sorted packed keys.
            expected = map_frame.top_cells(np.vstack((top, extra)), 0.)
            actual = map_frame.top_cells(np.vstack((dense, extra)), 0.)
            for got, want in zip(actual, expected):
                assert got.dtype == want.dtype
                np.testing.assert_array_equal(got, want)
        assert not len(map_frame.top_cells(dense, 5.)[0])


def test_wall_window_reuses_unique_cells_without_counting_outside_the_window():
    # The observation stops at the 32 m window, but old walls just beyond
    # it can still be within reach. Repeated points get no extra votes.
    xy = np.array([[-15.95, .05]] * 500 + [[15.95, .05], [.05, .05], [16.05, .05], [-16.05, .05]])
    window = map_frame.WallWindow(xy, (0., 0.))
    center = wall_cells(np.array([[.05, .05, 1.]]), 0.)
    edges = wall_cells(np.array([[-16.05, .05, 1.], [16.05, .05, 1.]]), 0.)
    assert window.coverage(center, 0.) == 1/3
    assert window.coverage(edges, 0.) == 0.
    assert window.coverage(edges, .1) == 2/3
    assert window.coverage(center, .1) == 1/3
    assert window.coverage(set(), .1) == 0.
    assert may_fit(edges, xy[:0], (0., 0.), 1.) == 0.
    assert may_fit(edges, xy, (100., 100.), 1.) == 0.


def test_wall_window_covers_rotated_outer_cells_and_their_neighbours():
    rng = np.random.default_rng(57)
    for limit, shift in ((16, 1.5), (6, 2.5)):
        for sign in (-1, 1):
            pivot = rng.uniform(-100, 100, 2)
            xy = rng.uniform(-15.9, 15.9, (500, 2))
            angle = math.radians(sign * limit)
            c, s = math.cos(angle), math.sin(angle)
            moved = xy @ np.array([[c, s], [-s, c]]) + pivot + (shift, -shift)
            moved[:, 0] += map_frame.CELL
            cells = wall_cells(np.column_stack((moved, np.ones(len(xy)))), 0.)
            window = map_frame.WallWindow(xy + pivot, pivot, limit)
            assert window.coverage(cells, shift) == 1.
            assert window.coverage(set(), shift) == 0.


def distant_walls(spacing, degrees, dy):
    x = np.linspace(12.7, 15.65, 200)
    xy = np.vstack([np.column_stack((x, y + .25*np.sin(5*x + 2*y))) for y in (-spacing, 0., spacing)])
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    drawn = xy @ np.array([[c, s], [-s, c]]) + (0., dy)
    z = np.ones(len(xy))
    return np.column_stack((xy, z)), set(wall_cells(np.column_stack((drawn, z)), 0.))


def test_lift_does_not_skip_a_second_floor_when_only_distant_walls_are_visible():
    xyz, cells = distant_walls(.4, 15., 1.2)
    nearest, landing = Floor(0.), Floor(1.9)
    nearest.cells = set(wall_cells(xyz - (20., 0., 0.), 0.))
    landing.cells = cells
    # The old precheck assumed walls 8 m away and discarded this floor.
    reach = FLOOR_SHIFT_M + math.radians(FLOOR_WIDE_DEG) * 8
    assert may_fit(cells, xyz[:, :2], (0., 0.), reach) < FLOOR_FIT
    with given(map_frame, LOOP_GUARD="true"):
        floor, fit = bare_node(0.)._which_floor([nearest, landing], xyz, (0., 0., 0.), FLOOR_SHIFT_M, [])
    assert floor is landing and np.allclose(fit, (math.radians(15.), 0., 1.2, 1.))


def test_stair_search_continues_when_first_pass_only_meets_lift_threshold():
    xyz, cells = distant_walls(1., 5.5, 2.3)
    narrow = find_floor(cells, xyz[:, :2], (0., 0.), 3., 2.5, .25)
    assert FLOOR_FIT <= narrow[3] < map_frame.WALKED_FIT
    m, floor = bare_node(0.), Floor(0.)
    floor.cells, floor.seen = cells, WALKED_SEEN
    m.floors = [floor]
    with given(map_frame, LOOP_GUARD="true"):
        move = m._walked_back({}, xyz, (0., 0., 0.))
    assert move is not None and np.allclose(move[1], (0., 2.3, 0.))
    assert abs(math.degrees(turn_of(move[0])[2]) - 5.5) < 1e-6


def test_opposite_edges_of_the_floor_window_are_not_neighbours():
    y = np.arange(120)*.1 - 5.97
    for axis in (0, 1):
        for sign in (-1., 1.):
            wall = np.empty((len(y), 2))
            wall[:, axis], wall[:, 1-axis] = sign*15.75, y
            cells = wall_cells(np.column_stack((wall, np.ones_like(y))), 0.)
            for check in (None, map_frame.LoopCheck()):
                opposite = wall.copy()
                opposite[:, axis] *= -1
                found = find_floor(cells, opposite, (0., 0.), turn_deg=0., check=check)
                assert found[3] == 0., found
                if check is not None:
                    assert max(check.score, check.rival) < 1e-6
            # A real shift on the same edge still fits.
            moved = wall.copy()
            moved[:, axis] -= sign*.5
            found = find_floor(cells, moved, (0., 0.), turn_deg=0.)
            assert found[axis+1] == sign*.5 and found[3] == 1., found


def clipped_view():
    rng = np.random.default_rng(123)
    center = rng.uniform(-3., 3., (160, 2))
    edge = rng.uniform([14.9, -15.8], [15.8, -8.5], (1500, 2))
    angle = math.radians(12.)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, s], [-s, c]])
    return center, edge, rot


def test_rotating_unmatched_walls_out_of_view_cannot_place_a_floor():
    center, edge, rot = clipped_view()
    floor = Floor(0.)
    floor.cells = set(wall_cells(np.column_stack((center @ rot, np.ones(len(center)))), 0.))
    xy = np.vstack((center, edge))
    xyz = np.column_stack((xy, np.ones(len(xy))))
    total = len(wall_cells(np.column_stack((xy @ rot, xyz[:, 2])), 0.))
    # The surviving patch alone used to give a unique, 100% placement.
    assert len(floor.cells) > map_frame.LoopCheck.MIN_CELLS
    reports = []
    m = bare_node(0.)
    with given(map_frame, LOOP_GUARD="true"):
        _, fit = m._which_floor([floor], xyz, (0., 0., 0.), FLOOR_SHIFT_M, reports)
    assert reports[0][2] == "no_fit" and fit[3] < FLOOR_FIT
    assert fit[3] == reports[0][-2] == len(floor.cells) / total
    assert m._lay_on(floor, xyz, (0., 0., 0.), None, FLOOR_SHIFT_M, False, found=fit) is None
    assert m.T == IDENTITY


def test_clipped_wall_counts_once_and_always_distant_points_do_not_count():
    center, edge, rot = clipped_view()
    # Mirror the scene to exercise the opposite edge and signed bin keys.
    for sign in (-1., 1.):
        pivot = np.array([37.25, -83.75])
        drawn = sign * center @ rot + pivot
        cells = wall_cells(np.column_stack((drawn, np.ones(len(drawn)))), 0.)
        once = sign * np.vstack((center, edge[:20])) @ rot + pivot
        total = len(wall_cells(np.column_stack((once, np.ones(len(once)))), 0.))
        xy = sign * np.vstack((center, np.repeat(edge[:20], 10, axis=0), edge + 40)) + pivot
        check = map_frame.LoopCheck()
        fit = find_floor(cells, xy, pivot, 16., step_deg=2., check=check)
        assert check.cells == len(cells) and check.status == "unique"
        assert fit[3] == check.score == len(cells) / total > map_frame.WALKED_FIT
        assert np.allclose(fit[:3], (math.radians(12.), 0., 0.))


def test_a_plain_corridor_does_not_slide_the_map_along_itself():
    rng = np.random.default_rng(2)
    u = rng.random(20000) * 30
    walls = np.concatenate([np.stack([u, np.zeros_like(u)], axis=1), np.stack([u, np.full_like(u, 1.8)], axis=1)])
    cells = set(wall_cells(np.concatenate([walls, np.full((len(walls), 1), 1.0)], axis=1), 0.0).tolist())
    near = walls[np.abs(walls[:, 0] - 15) < 6] + (0.0, 0.3)       # the same corridor, drawn 0.3 m to the side
    for wide in (0.0, FLOOR_WIDE_DEG):
        yaw, dx, dy, fit = find_floor(cells, near, np.array([15.0, 0.9]), wide_deg=wide)
        assert abs(dx) <= 0.11 and abs(dy + 0.3) <= 0.11 and abs(math.degrees(yaw)) <= 0.5, (
            math.degrees(yaw), dx, dy)


def repeated_bays(columns=False):
    """Identical door recesses or rows of square pillars, 3.2 m apart."""
    u = np.arange(0.025, 0.6, 0.05)
    if columns:
        bay = [(x, y+b) for b in (-3, 0, 3) for a in u
               for x, y in ((a, 0.05), (a, 0.65), (0.05, a), (0.65, a))]
    else:
        bay = [(a, b) for a in np.arange(0.025, 3.2, 0.05) for b in (-1.05, 1.05)
               if a > 0.6] + [(a, 1.65) for a in u] + [(0.05, 1.05+a) for a in u]
    return np.array([(x+3.2*k, y, 1.0) for k in range(-4, 5) for x, y in bay])


def test_loop_guard_for_repeated_corridors_and_columns():
    for columns in (False, True):
        old = repeated_bays(columns)
        cells = set(wall_cells(old, 0.))
        # In truth 3.6 m off. Only the WRONG bay is in the correction
        # range, but the wider diagnostic search can still see its twin.
        observed = old[(old[:, 0] >= 0) & (old[:, 0] < 9.6), :2] - (3.6, 0.3)
        check = map_frame.LoopCheck()
        best = find_floor(cells, observed, (0., 0.), check=check)
        assert best[3] > 0.95 and abs(best[1]-0.4) < 0.11, best
        assert check.status == "ambiguous" and check.rival > 0.9, vars(check)
        assert best == find_floor(cells, observed, (0., 0.))


def test_cropped_floor_search_preserves_all_competing_positions():
    # Compare to a full 32 m window plus padding, regardless of where the
    # observations lie. Check every rival score, not just the winning pose.
    def full(x, y, pivot, degrees, reach):
        n = round(2 * map_frame.FLOOR_HALF_M / map_frame.CELL)
        start = np.floor(np.asarray(pivot) / map_frame.CELL).astype(int) - n//2
        return tuple((v, n, n + 2*(reach+1)) for v in start)

    def measure():
        check = map_frame.LoopCheck()
        fit = find_floor(cells, observed, pivot, 6., 2.5, 1., 12., check)
        return fit, check

    rng = np.random.default_rng(154)
    pivot = np.array([48.23, -22.37])
    for sign in (-1., 1.):
        for axis in (0, 1):
            points = repeated_bays(columns=axis == 1)
            points[:, :2] += pivot
            cells = wall_cells(points, 0.)
            observed = points[sign * (points[:, 0] - pivot[0]) > 4., :2] - (sign*.4, .2)
            # Include a thin band straddling the original window edge.
            edge = rng.uniform(-2., 2., (300, 2)) + pivot
            edge[:, axis] += sign*15.5
            observed = np.vstack((observed, edge))
            actual, check = measure()
            with given(map_frame, _floor_window=full):
                expected, reference = measure()
            assert actual == expected, (actual, expected)
            assert (check.status, check.cells, check.turns) == (reference.status, reference.cells, reference.turns)
            np.testing.assert_array_equal(check.peaks, reference.peaks)


def test_off_center_floor_window_skips_empty_space_but_not_the_opposite_search_margin():
    # Looking down a side corridor should not allocate the full window.
    pivot = (0., 0.)
    x, y = np.array([10., 14.]), np.array([-.3, .3])
    rows, cols = map_frame._floor_window(x, y, pivot, 0., 50)
    assert rows[2] < 200 and cols[2] < 160, (rows, cols)
    assert rows[0] <= 49 and rows[0]+rows[1] == 160
    assert map_frame._floor_window(x+10, y, pivot, 0., 50) is None


def test_loop_guard_defers_a_bad_lift_fit_and_does_not_switch_storeys():
    import io

    old = repeated_bays()
    floor, other = Floor(0.), Floor(2.2)
    floor.add(old, 0.)
    obs = old[(old[:, 0] >= 0) & (old[:, 0] < 9.6)] - (3.6, 0.3, 0.)
    for mode in ("false", "watch", "true"):
        m = bare_node(0.)
        m.imu_t, m.boot, m.gen = 5., 1, 0
        m.log = map_frame.RideLog.__new__(map_frame.RideLog)
        m.log.f, m.log.t0 = io.StringIO(), None
        with given(map_frame, LOOP_GUARD=mode, ALONG_WALLS=True):
            m._back_on_floor([floor, other], obs, (0., 0., 0.))
            if mode == "true":
                assert m.T == IDENTITY and m.refit["floors"] == [floor, other]
                fallback = []
                m._along_walls = lambda *a: fallback.append(a)
                held(m, obs, (0., 0., 0.))
                assert not fallback and m.T == IDENTITY
            else:
                assert abs(m.T[1][0]-0.4) < 0.11 and "floors" not in m.refit
            assert (",ambiguous," in m.log.f.getvalue()) == (mode != "false")


def test_loop_guard_rejects_sparse_and_limit_but_keeps_a_unique_fit():
    rng = np.random.default_rng(44)
    floor = Floor(1.2)
    floor.add(room(rng).astype(np.float32), 1.2)
    for shift, expected in ((0.4, "unique"), (1.5, "boundary")):
        _, off, _, was = seen_again(rng, math.radians(2), np.array([shift, -0.3, 0.0]))
        walls = off[(off[:, 2] > 1.4) & (off[:, 2] < 2.7), :2]
        check = map_frame.LoopCheck()
        found = find_floor(floor.cells, walls, was[:2], check=check)
        assert found[3] > 0.9 and check.status == expected, (found, check.status)
    check = map_frame.LoopCheck()
    find_floor(floor.cells, walls[:40], was[:2], check=check)
    assert check.status == "sparse"


def test_loop_guard_retries_after_a_repeated_bay_on_stairs_or_restart():
    m, floor = bare_node(0.), Floor(0.)
    old = repeated_bays()
    floor.add(old, 0., inst=0)
    floor.seen = WALKED_SEEN
    m.inst, m.floors = 1, [floor]
    obs = old[(old[:, 0] >= 0) & (old[:, 0] < 9.6)] - (3.6, 0.3, 0.)
    with given(map_frame, LOOP_GUARD="true"):
        assert m._lay_on(floor, obs, (0., 0., 0.), (5., 16., 0.5), 2.5, True, level=False) is None
        m.refit = {"clouds": [], "walked": WALKED_TRIES, "seen": []}
        held(m, obs, (0., 0., 0.))
        assert m.T == IDENTITY and m.refit["walked"] == WALKED_TRIES-1
        assert floor.inst == 0 and floor.tried is None


def test_floor_replay_requires_unseen_support_to_propose_a_change():
    from replay_floor import compare, keys

    rng = np.random.default_rng(45)
    reference = room(rng)
    reference = reference[(reference[:, 2] > 1.4) & (reference[:, 2] < 2.7), :2]
    rng.shuffle(reference)
    cells = set(keys(reference))
    visit = reference.copy() - (0.4, -0.3)
    status, _, _, scores = compare(cells, visit)
    assert status == "candidate" and scores[1] > 0.95
    # The first part can be fitted perfectly, the next is somewhere else.
    visit[2*len(visit)//3:] += 30
    assert compare(cells, visit)[0] == "no_gain"


def test_height_is_not_taken_from_a_ceiling_hardly_seen():
    rng = np.random.default_rng(4)
    floor = Floor(0.0)
    floor.add(room(rng).astype(np.float32), 1.2)
    corner = room(rng, 4000)
    corner = corner[np.hypot(corner[:, 0], corner[:, 1]) < 1.5]
    assert floor.height_off(corner, 1.2) is None


def test_another_place_does_not_fit():
    rng = np.random.default_rng(3)
    floor = Floor(0.0)
    floor.add(room(rng).astype(np.float32), 1.2)
    other = rng.random((3000, 2)) * 12 - 2
    assert find_floor(floor.cells, other, np.array([4.0, 3.0]))[3] < 0.5
    assert find_floor(floor.cells, other, np.array([4.0, 3.0]), wide_deg=FLOOR_WIDE_DEG)[3] < 0.5


def bare_node(z):
    """A MapFrame without a node: only what a ride touches, the device at height z."""
    m = MapFrame.__new__(MapFrame)
    m.tunnel = map_frame.Tunnel()
    m.T, m.bridge, m.ride_z0, m.arriving, m.beside, m.floors = IDENTITY, None, None, None, [], []
    m.landings, m.landed, m.stop, m.steps = [], None, None, collections.deque()
    m.boarding = m.shaft = None
    m.open_height = map_frame.OpenHeight()
    m.z_out, m.late_step, m.leaving = None, 0.0, None
    m.up, m.leaned, m.refit, m.level_t = None, [0.0, 0.0, 0.0, 0.0], None, 0.0
    m._up_projection = None
    m.q_hist, m.car, m.inst, m.det = collections.deque(), CarWalls(), 0, RideDetector()
    m.walls, m.runs, m.run_at, m.raw_mono = [], [], None, 0.0
    m.smoke, m.smoke_run = None, 0
    m.stairs, m.imu_t = None, None
    m.last = {"x": 3.0, "y": 4.0, "z": z}
    return m


def walked(m, xyz, z):
    """What on_cloud does with a cloud once it is published."""
    m.last["z"] = z
    m._floor_at(z).add(xyz, z, m.inst)


def test_a_ride_seen_only_when_over_moves_the_height_and_the_floor():
    rng = np.random.default_rng(7)
    m = bare_node(1.1)
    walked(m, room(rng, 4000).astype(np.float32), 1.1)
    top = m.floors[0]
    m._rode_unseen(-7.4)
    assert abs(m.last["z"] + 6.3) < 1e-9 and close(move_point(m.T, 3.0, 4.0, 1.1), (3.0, 4.0, -6.3))
    walked(m, room(rng, 4000).astype(np.float32) - (0, 0, 7.4), -6.3)
    assert len(m.floors) == 2 and abs(m.floors[1].level + 6.3) < 1e-9
    # Back up, 0.3 m short by the accelerometer: the floor known from before, at the height
    # the device had in the car there, though it was carried lower for most of the walk.
    for _ in range(20):
        walked(m, room(rng, 4000).astype(np.float32) - (0, 0, 7.4), -6.6)
    walked(m, room(rng, 4000).astype(np.float32) - (0, 0, 7.4), -6.3)
    assert top.lift_z == 1.1 and m.floors[1].level < -6.5
    m._rode_unseen(7.1)
    assert abs(m.last["z"] - 1.1) < 1e-9 and m._floor_at(m.last["z"]) is top
    assert m.arriving is None and m.ride_z0 is None and len(m.floors) == 2
    # And down again, to the height it left that floor at.
    m._rode_unseen(-7.6)
    assert abs(m.last["z"] + 6.3) < 1e-9


def test_a_floor_s_level_is_the_height_it_was_walked_at_not_the_one_the_device_lay_at():
    rng = np.random.default_rng(21)
    cloud = room(rng, 2000).astype(np.float32)
    floor = Floor(0.0)
    for _ in range(600):                               # switched on and left lying: two minutes of scans, one place
        floor.add(cloud, 0.0, 0, (3.0 + rng.normal(0, 0.01), 4.0 + rng.normal(0, 0.01)))
    assert floor.level == 0.0 and floor.seen == 600 and floor.paces == 1
    for i in range(1, 61):                             # picked up and carried off, a scan every 0.25 m
        floor.add(cloud, 0.9, 0, (3.0 + 0.25 * i, 4.0))
    assert floor.seen == 660 and floor.paces == 61 and 0.88 < floor.level < 0.9, floor.level
    for _ in range(600):                               # standing at the lift, and set down there
        floor.add(cloud, 0.3, 0, (18.0, 4.0))
    assert 0.87 < floor.level < 0.9, floor.level
    # Where the device was is not always known (scans held back and fitted later): those count.
    floor.add(cloud, 0.9, 0)
    assert floor.paces == 62


def test_a_ride_seen_only_when_over_ends_at_the_height_its_floor_was_walked_at():
    # The field: an hour lying on the floor of a room, 100 m about that storey at 0.9 m,
    # down the stairs, and back up by a lift that was boarded walking: seen only when over,
    # 0.3 m too far by the accelerometer, and to a storey no ride had ended on before.
    rng = np.random.default_rng(22)
    cloud = room(rng, 2000).astype(np.float32)
    m = bare_node(0.0)

    def scan(x, y, z, shift=0.0):
        m.last.update(x=x, y=y, z=z)
        m._floor_at(z).add(cloud + (0, 0, shift), z, m.inst, (x, y))   # as on_cloud has it

    for _ in range(600):
        scan(3.0, 4.0, 0.0)
    for i in range(1, 61):
        scan(3.0 + 0.25 * i, 4.0, 0.9)
    top = m.floors[0]
    for i in range(1, 41):
        scan(18.0 - 0.25 * i, 4.0, -6.5, -7.4)             # the storey two down, reached by the stairs
    assert len(m.floors) == 2 and top.lift_z is None
    m._rode_unseen(7.7)
    assert m._floor_at(m.last["z"]) is top and abs(m.last["z"] - 0.9) < 0.05, m.last["z"]


def test_a_floor_reached_by_the_stairs_is_the_floor_a_lift_comes_back_to():
    # What went wrong in the field: down two floors by the stairs, two more
    # by lift, and up four by lift. Counted in rides that is two floors above
    # the start, where nothing was mapped, so the map was not laid back on.
    rng = np.random.default_rng(8)
    m = bare_node(1.1)
    cloud = room(rng, 4000).astype(np.float32)
    for _ in range(50):
        walked(m, cloud, 1.1)
    top = m.floors[0]
    for z in np.arange(1.1, -6.3, -0.15):          # the stairs, a cloud every 0.15 m down
        walked(m, cloud + (0, 0, z - 1.1), z)
    for _ in range(50):
        walked(m, cloud - (0, 0, 7.4), -6.3)       # two floors down, and a walk there
    stairs = len(m.floors)
    assert 3 <= stairs <= 8 and abs(m._floor_at(-6.3).level + 6.3) < 0.3, [f.level for f in m.floors]
    assert abs(top.level - 1.1) < 0.4
    m.ride_z0 = m.last["z"]
    m._ride_ended(-7.5)                            # a lift, to a floor not seen before
    assert m.arriving is None and abs(m.last["z"] + 13.8) < 1e-9
    walked(m, cloud - (0, 0, 14.9), -13.8)
    assert len(m.floors) == stairs + 1
    m.ride_z0 = m.last["z"]
    m._ride_ended(14.8)                            # and up to where the walk began
    assert m.arriving is top and abs(m.last["z"] - 1.0) < 1e-9


def test_a_ride_from_where_one_ended_is_counted_from_the_height_that_one_ended_at():
    # The field again: from a floor walked first, down two floors by the stairs, down to the
    # street by lift, 160 m round the block, and up by the same lift to where the walk began.
    # Point-LIO came back to the car 1.3 m higher than it had left it.
    rng = np.random.default_rng(9)
    cloud = room(rng, 4000).astype(np.float32)

    def trip(landings):
        m = bare_node(0.0)
        for _ in range(50):
            walked(m, cloud, 0.0)
        top = m.floors[0]
        for z in np.arange(0.0, -7.0, -0.15):
            walked(m, cloud + (0, 0, z), z)
        walked(m, cloud - (0, 0, 7.0), -7.0)
        m.last.update(x=-12.0, y=2.6)                  # into the car
        m.ride_z0 = m._landing(-12.0, 2.6, -7.0)[2] if landings else -7.0
        m._ride_ended(-25.38)
        assert abs(m.last["z"] + 32.38) < 1e-9 and m.arriving is None
        for z in np.linspace(-32.38, -31.07, 60):      # round the block, drifting up
            walked(m, cloud - (0, 0, 32.38), z)
        m.last.update(x=-11.84, y=2.53)                # and into the car again
        m.ride_z0 = m._landing(-11.84, 2.53, -31.07)[2] if landings else -31.07
        m._ride_ended(32.6)
        return m, top

    # As it was: 1.5 m over the floor, which is no floor that was walked on.
    m, top = trip(False)
    assert abs(m.last["z"] - 1.53) < 1e-6 and m.arriving is None
    # From the height the ride down ended at: the floor the walk began on.
    m, top = trip(True)
    assert abs(m.last["z"] - 0.22) < 1e-6 and m.arriving is top, (m.last["z"], m.arriving)
    assert [[round(v, 2) for v in at] for at in m.landings] == [[-12.0, 2.6, -7.0], [-12.0, 2.6, -32.38], [-11.84, 2.53, 0.22]]
    assert m.landed is m.landings[2]


def test_the_node_counts_a_ride_from_the_landing_it_begins_at():
    m = bare_node(-31.07)
    m.landings = [[-12.0, 2.6, -32.38], [-12.0, 2.6, -7.0]]
    m.last.update(x=-11.84, y=2.53, q=(0.0, 0.0, 0.0, 1.0), off=(0.0, 0.0, 0.0, 1.0), stamp=rospy.Time(5.0), child="body")
    m.z_hist, m.q_hist, m.gyro, m.raw_seq, m._kill_lio = [(5.0, -31.07)], [], Gyro(), 7, (lambda: None)
    m._ride_started(6.0)
    assert m.ride_z0 == -32.38 and m.bridge["z"] == -31.07 and len(m.landings) == 2
    # What is published goes from where it was to the ride's height in steps, not at once.
    m.z_out, m.det = -31.07, collections.namedtuple("Det", "h v seen")(0.0, 0.0, 0.0)
    out = [m._height(-31.07) for _ in range(12)]
    assert max(abs(b - a) for a, b in zip([-31.07] + out, out)) <= 0.15 + 1e-9 and abs(out[-1] + 32.38) < 1e-9, out
    m._ride_ended(32.6)
    assert abs(m.bridge["z"] - 0.22) < 1e-9 and m.landed is m.landings[2]
    # The next ride leaves the landing behind: nothing is moved for it any more.
    m.bridge = None
    m.last.update(x=-11.9, y=2.5, z=0.3)
    m.z_hist = [(8.0, 0.3)]
    m._ride_started(9.0)
    assert m.landed is None and abs(m.ride_z0 - 0.22) < 1e-9


def test_out_of_a_lift_car_goes_by_how_far_the_car_ridden_in_reached():
    # The field: a car 1.5 m by 1.56 m with a wall that mirrors reached 2.2 to 2.57 m, where the others
    # reach 1.1 to 1.7 m and 2.5 m told a car from the lobby before it. Standing in that one the device
    # was in a car and out of it by turns.
    m = bare_node(0.4)
    m.last.update(q=(0.0, 0.0, 0.0, 1.0), off=quat(0.0, 0.0, 0.05), stamp=rospy.Time(20.0), child="body")
    m.z_hist, m.gyro, m.raw_seq, m._kill_lio = [(20.0, 0.4)], Gyro(), 7, (lambda: None)
    # Walked up to it with 6 m about, in through the door 4 s before it starts, Point-LIO turning 3° there.
    for i in range(200):
        t = i / 10.0
        m.q_hist.append((t, quat(0.0, 0.0, 0.05 if t >= 16.0 else 0.0), 2.45 + 0.012 * (i % 11) if t >= 16.0 else 6.0))
    assert m.out_m == CAR_OUT_M == 2.5 and sum(h[2] > m.out_m for h in m.q_hist if h[0] >= 16.0) > 10
    m.det.car_reach = 2.57
    m._ride_started(20.0)
    assert abs(m.out_m - CAR_OVER * 2.57) < 1e-9
    # The heading carried through the ride is that of the last pose before the door, not of one in the car.
    assert abs(m.bridge["q_t"] - 15.9) < 1e-9 and close(m.bridge["q"], (0.0, 0.0, 0.0, 1.0)), m.bridge
    # A car as most are changes nothing; a ride seen only when over tells as much as one seen to start;
    late = bare_node(0.4)
    late.det.car_reach = 1.5
    late._car_seen()
    assert late.out_m == 2.5
    late.z_hist, late.det.car_reach = [(5.0, 0.4)], 3.0
    late._rode_unseen(7.9)
    assert abs(late.out_m - CAR_OVER * 3.0) < 1e-9
    # and a new map, which may be of another building, begins with cars as they mostly are.
    m.gen, m.boot, m.trail, m.z_hist = 0, 1, collections.deque(), collections.deque()
    m._new_map("asked")
    assert m.out_m == 2.5


def test_a_landing_is_one_storey_and_one_lift():
    m = bare_node(0.0)
    assert m._landing(0.0, 0.0, 0.0) == [0.0, 0.0, 0.0]
    # Next storey, same car: another landing. So is the same height at a lift 20 m off.
    assert m._landing(0.3, -0.2, 2.9) == [0.3, -0.2, 2.9]
    assert m._landing(20.0, 0.0, 0.4) == [20.0, 0.0, 0.4]
    assert len(m.landings) == 3
    # The same car again, 1.3 m off in height and a little in plan; the car beside it; neither is new.
    assert m._landing(0.4, 0.1, 1.3) == [0.0, 0.0, 0.0]
    assert m._landing(2.4, 0.5, 1.7) == [0.3, -0.2, 2.9]
    assert len(m.landings) == 3
    # A new map knows none.
    m.gen, m.boot, m.det, m.trail, m.z_hist, m.q_hist = 0, 1, RideDetectorStub(), collections.deque(), collections.deque(), collections.deque()
    m._new_map("asked")
    assert m.landings == [] and m.landed is None


def test_a_ride_from_the_floor_the_last_one_ended_on_is_counted_from_there_if_no_stairs_were_walked():
    # The field: down to the street by lift, 90 m out of doors and back at a run, and up by the
    # car across the lobby, 5.6 m from the one come down in. Point-LIO came back 2.4 m lower.
    def trip(walk, board=(6.4, 10.4)):
        m = bare_node(-3.5)
        m.last.update(x=2.4, y=14.2)
        m.ride_z0 = m._landing(2.4, 14.2, -18.5, True)[2]
        m._ride_ended(-14.0)
        assert abs(m.last["z"] + 32.5) < 1e-9 and m.stop == [2.4, 14.2, -32.5]
        for x, y, z in walk:
            m._on_one_floor(x, y, z)
        m.last.update(x=board[0], y=board[1], z=walk[-1][2])
        return m, m._landing(board[0], board[1], walk[-1][2], True)[2]

    out = [(2.4 - d, 14.2, -32.5 - 2.4 * d / 90) for d in np.arange(0.0, 45.0, 0.4)]
    back = [(2.4 - 45.0 + d, 14.2, -32.5 - 1.2 - 2.4 * d / 90) for d in np.arange(0.0, 45.0, 0.4)]
    m, z0 = trip(out + back)
    assert abs(z0 + 32.5) < 1e-9 and len(m.landings) == 2, z0
    m.ride_z0 = z0
    m._ride_ended(32.9)
    assert abs(m.last["z"] - 0.4) < 1e-9
    # Standing about does not make a path of the pose's wandering, nor stairs of it.
    rng = np.random.default_rng(3)
    m, z0 = trip(out + back + [(2.4 + 0.03 * a, 14.2 + 0.03 * b, -34.9 + 0.03 * c) for a, b, c in rng.normal(size=(3000, 3))])
    assert abs(z0 + 32.5) < 1e-9 and m.steps[-1][0] < 110.0
    # A ride ending there is another matter: where it comes out is what was to be found.
    assert m._landing(6.4, 10.4, -34.9)[2] == -34.9
    # Down the stairs meanwhile, 2.4 m in 9 m of path: the storey below.
    stairs = [(2.4 + 0.5 * d, 14.2, -32.5) for d in np.arange(0.0, 6.0, 0.4)] + \
             [(5.4 + 0.2 * d, 16.0, -32.5 - 2.4 * d / 9) for d in np.arange(0.0, 9.0, 0.3)]
    m, z0 = trip(stairs)
    assert m.stop is None and abs(z0 + 34.9) < 0.1 and len(m.landings) == 3
    # No stairs, but 30 m off at the end, or more than a storey lower: not the landing left.
    m, z0 = trip(out[:80], board=(2.4 - 32.0, 14.2))
    assert m.stop is not None and abs(z0 - out[79][2]) < 1e-9
    m, z0 = trip([(2.4 - d, 14.2, -32.5 - 3.0 * d / 90) for d in np.arange(0.0, 90.0, 0.4)], board=(6.4, 10.4))
    assert m.stop is not None and abs(z0 + 35.49) < 0.02, z0
    # The frame laid on a floor mapped before goes up or down; the device has not.
    m, _ = trip(out[:20])
    assert len(m.steps) == 20
    m._lay_on(Floor(0.0), np.zeros((0, 3), np.float32), (0.0, 0.0, 0.0), None, 1.0, False, found=(0.0, 0.0, 0.0, 1.0))
    assert not m.steps and m.stop is not None


class RideDetectorStub:
    seen = 0.0

    def reset(self):
        pass


def test_a_landing_reached_for_the_first_time_goes_where_the_floor_is_fitted():
    # Up to a floor mapped before and never ridden to: the landing is put down where dead
    # reckoning has the device, and moves with the frame when the walls say where that is.
    rng = np.random.default_rng(1)
    m = bare_node(0.0)
    floor = Floor(0.0)
    floor.add(room(rng).astype(np.float32), 1.2)
    _, off, _, was = seen_again(rng, math.radians(2.5), np.array([0.4, -0.3, 0.25]))
    m.last.update(x=float(was[0]), y=float(was[1]), z=float(was[2]))
    m.ride_z0 = was[2] - 10.0
    m._ride_ended(10.0)
    assert m.landed is m.landings[0] and close(m.landed, was)
    m._back_on_floor([floor], off.astype(np.float32), tuple(was))
    assert np.abs(np.array(m.landings[0]) - (4.0, 3.0, 1.2)).max() < 0.12, m.landings
    # One known from before stays where it is.
    m.landed = None
    kept = list(m.landings[0])
    m.T = IDENTITY
    m._back_on_floor([floor], off.astype(np.float32), tuple(was))
    assert m.landings[0] == kept


def stairwell(rng, n=6000):
    """Points on the walls of a stairwell 12 m along the corridor from room()'s lobby."""
    segs = [((20, 0), (23, 0)), ((23, 0), (23, 6)), ((23, 6), (20, 6)), ((20, 6), (20, 0))]
    pts = []
    for (ax, ay), (bx, by) in segs:
        u = rng.random(n // len(segs))
        pts.append(np.stack([ax + (bx - ax) * u, ay + (by - ay) * u, rng.random(len(u)) * 2.8], axis=1))
    return np.concatenate(pts)


def test_a_lift_stopping_between_two_floors_is_at_the_one_whose_walls_are_seen():
    # The field: a floor walked, the stairs down from it, a lift from two floors below to the
    # street, 156 m out of doors and the lift back up. Point-LIO had sunk 1.8 m out there, the
    # ride came out 1.9 m under the floor the walk began on, 12° round, and 0.2 m from where
    # the stairs had been walked: the lobby was looked for in the stairwell, and nowhere else.
    rng = np.random.default_rng(3)
    m = bare_node(1.2)
    for _ in range(60):
        walked(m, room(rng, 6000).astype(np.float32), 1.2)
    top = m.floors[0]
    for z in np.arange(1.2, -6.2, -0.15):              # the stairs: a floor every 1.2 m of them
        walked(m, (stairwell(rng) + (0, 0, z - 1.2)).astype(np.float32), z)
    stairs = [f for f in m.floors if f is not top]
    assert len(stairs) >= 3 and all(f.cells for f in stairs), [f.level for f in stairs]
    _, off, _, was = seen_again(rng, math.radians(12.0), np.array([1.3, -0.4, 1.9]))
    m.last.update(x=float(was[0]), y=float(was[1]), z=float(was[2]))
    m.ride_z0 = was[2] - 32.57
    m._ride_ended(32.57)
    # By height it is on the stairs, and the floor above is one of those it may be instead.
    assert m.arriving in stairs, ([f.level for f in m.floors], was)
    assert top in m.beside and all(abs(f.level - was[2]) < ARRIVE_M for f in m.beside)
    assert m.beside == sorted(m.beside, key=lambda f: abs(f.level - was[2]))
    # The lobby's walls could not be the stairwell's however they were turned, and that is seen without trying.
    walls = off[(off[:, 2] > was[2] + 0.2) & (off[:, 2] < was[2] + 1.5), :2]
    assert may_fit(stairs[0].cells, walls, was[:2], FLOOR_SHIFT_M + 2.2) < FLOOR_FIT
    assert may_fit(top.cells, walls, was[:2], FLOOR_SHIFT_M + 2.2) > 0.9
    m._back_on_floor([m.arriving] + m.beside, off.astype(np.float32), tuple(was))
    assert m.refit["floor"] is top and "floors" not in m.refit
    assert abs(math.degrees(turn_of(m.T[0])[2]) - 12.0) < 0.6, math.degrees(turn_of(m.T[0])[2])
    assert np.abs(np.array(move_point(m.T, *was)) - (4.0, 3.0, 1.2)).max() < 0.15, move_point(m.T, *was)
    # The landing the ride ended at goes up with it.
    assert m.landed is not None and abs(m.landed[2] - 1.2) < 0.15, m.landed


def test_a_lift_stopping_where_no_floor_fits_leaves_the_frame_and_tries_them_all_again():
    rng = np.random.default_rng(4)
    m = bare_node(1.2)
    for _ in range(60):
        walked(m, room(rng, 6000).astype(np.float32), 1.2)
    top = m.floors[0]
    for z in np.arange(1.2, -2.0, -0.15):
        walked(m, (stairwell(rng) + (0, 0, z - 1.2)).astype(np.float32), z)
    # Out of a lift somewhere else on this storey: none of it seen before.
    other = stairwell(rng).astype(np.float32) + (30.0, 40.0, -1.9)
    m.last.update(x=52.0, y=43.0, z=-0.7)
    m.ride_z0 = -10.7
    m._ride_ended(10.0)
    floors = [m.arriving] + m.beside
    assert top in floors and len(floors) >= 2
    m._back_on_floor(floors, other, (52.0, 43.0, -0.7))
    assert m.T[0] == IDENTITY[0] and close(m.T[1], (0.0, 0.0, 0.0))
    assert m.refit["floors"] == floors and m.refit["floor"] is floors[0]
    # Ten seconds on the lobby has come into view: fitted then, by the same choice.
    _, off, _, was = seen_again(rng, math.radians(-7.0), np.array([-1.8, 1.1, 1.9]))
    m.refit["clouds"] = [off.astype(np.float32)]
    m.last.update(x=float(was[0]), y=float(was[1]), z=float(was[2]))
    m._fit_again(Header(frame_id="map"))
    assert m.refit is None
    assert abs(math.degrees(turn_of(m.T[0])[2]) + 7.0) < 0.6, math.degrees(turn_of(m.T[0])[2])
    assert np.abs(np.array(move_point(m.T, *was)) - (4.0, 3.0, 1.2)).max() < 0.15, move_point(m.T, *was)


def test_a_floor_at_this_height_that_fits_is_taken_without_looking_at_the_others():
    rng = np.random.default_rng(5)
    here, there = Floor(1.2), Floor(-1.0)
    here.add(room(rng).astype(np.float32), 1.2)
    there.add(room(rng).astype(np.float32) - (0, 0, 2.2), -1.0)   # built alike, a short storey down
    _, off, _, was = seen_again(rng, math.radians(2.5), np.array([0.4, -0.3, 0.25]))
    m = bare_node(1.2)
    seen, real = [], map_frame.find_floor
    map_frame.find_floor = lambda cells, *a, **k: seen.append(cells) or real(cells, *a, **k)
    try:
        m._back_on_floor([here, there], off.astype(np.float32), tuple(was))
        assert seen == [here.cells] and m.refit["floor"] is here
        # The other way round it is the other one: of two alike, the nearer.
        m.T = IDENTITY
        m._back_on_floor([there, here], off.astype(np.float32) - (0, 0, 2.2), (was[0], was[1], was[2] - 2.2))
        assert m.refit["floor"] is there
    finally:
        map_frame.find_floor = real


def test_repeated_floor_at_mid_height_defers_lift_and_stair_loops():
    rng = np.random.default_rng(130)
    upper, lower = Floor(1.2), Floor(-1.8)
    xyz = room(rng).astype(np.float32)
    upper.add(xyz, 1.2)
    lower.add(xyz - (0, 0, 3), -1.8)
    upper.seen = lower.seen = WALKED_SEEN
    _, off, _, was = seen_again(rng, math.radians(2), np.array([0.4, -0.3, 1.5]))
    m = bare_node(was[2])
    m.floors = [upper, lower]
    assert m._walked_back({}, off, tuple(was)) is None and m.T == IDENTITY
    m._back_on_floor(m.floors, off.astype(np.float32), tuple(was))
    assert m.T == IDENTITY and m.refit["floors"] == m.floors
    # Height alone is ambiguous, but the second plan no longer matches.
    lower.cells = set(wall_cells(xyz + (35, 0, -3), -1.8))
    m._back_on_floor(m.floors, off.astype(np.float32), tuple(was))
    assert m.T != IDENTITY and "floors" not in m.refit


def test_stationary_lift_stop_eases_only_the_published_height():
    # The recorded car was still at the stop, but removing the residual
    # vertical velocity changed the reported height by 1.864 m in one pose.
    with a_node() as (m, dev):
        dev.go(2.0)
        m.leaving = {"car": True, "poses": 0, "mono": None, "off": [], "clouds": []}
        m.ride_z0 = m.last["z"]
        target = m.ride_z0 - 23.535
        m.z_out = target - 1.864
        heights = [m.z_out]
        events = iter([[("stop", -23.535)]])
        m.det.add_imu = lambda *args: next(events, [])
        for _ in range(6):
            m.reach, m.reach_t = 1.8, dev.t
            dev.go(0.1)
            heights.append(dev.shown()[3])
            assert abs(m.last["z"] - target) < 1e-9 and m.stop[2] == target
            assert m.z_hist[-1][1] == m.last["z"] and not m.late_step
        assert np.allclose(np.diff(heights), [0.4, 0.4, 0.4, 0.4, 0.264, 0.0])
        assert heights[-1] == m.last["z"] and "settle" not in m.leaving


def test_lift_stop_does_not_delay_an_exit_or_bridge_a_gap():
    with a_node() as (m, dev):
        dev.go(2.0)
        t = m.imu_t
        m.reach_t, m.reach = t, 1.8
        m.leaving = {"car": True, "settle": (t, 1.0)}
        assert abs(m._landing_output(t, 0.0) - 0.6) < 1e-9
        m.raw_speed = 0.83  # recorded wearer already walking at the stop
        assert m._landing_output(t, 0.0) == 0.0 and "settle" not in m.leaving
        m.raw_speed = 0.0
        for stop, reach_t, reach, target in (
                (t, t, m.out_m + 0.1, 1.0), (t, None, 1.8, 1.0),
                (t, t - 0.5, 1.8, 1.0), (t - 0.5, t, 1.8, 1.0),
                (t, t, 1.8, 0.3), (t, t, 1.8, 3.2)):
            m.leaving["settle"] = (stop, 0.0)
            m.reach_t, m.reach = reach_t, reach
            assert m._landing_output(t, target) == target and "settle" not in m.leaving
        m.leaving["settle"] = (t, 1.0)
        m._imu_break(t + 0.4, "gap")
        assert "settle" not in m.leaving


def test_a_ride_seen_only_when_over_still_draws_its_way_down():
    m = bare_node(1.1)
    assert m._height(1.1) == 1.1
    m._rode_unseen(-11.8)
    # Point-LIO's height is the new floor's at once; what is published goes there in steps.
    out = [m._height(m.last["z"] + 0.01 * i) for i in range(40)]
    steps = [abs(b - a) for a, b in zip([1.1] + out, out)]
    assert max(steps) <= 0.4 + 1e-9 and 25 <= sum(s > 0.2 for s in steps) <= 31, steps
    assert m.late_step == 0.0 and abs(out[-1] - (1.1 - 11.8 + 0.39)) < 1e-9
    # One floor takes its two seconds, not less: a trajectory of two points is no line.
    m._rode_unseen(3.4)
    out = [m._height(m.last["z"]) for i in range(30)]
    assert 18 <= sum(b != a for a, b in zip(out, out[1:])) + 1 <= 23 and out[-1] == m.last["z"]
    # A ride that starts before it has got there starts from the floor, not from half-way.
    m._rode_unseen(-3.4)
    m._height(m.last["z"])
    m.z_hist, m.leaving, m.q_hist, m.gyro, m.raw_seq = [(5.0, m.z_out)], None, [], Gyro(), 7
    m.last.update(q=(0.0, 0.0, 0.0, 1.0), off=(0.0, 0.0, 0.0, 1.0), stamp=rospy.Time(5.0), child="body")
    m._kill_lio = lambda: None
    m._ride_started(6.0)
    assert m.ride_z0 == m.last["z"] and m.late_step == 0.0


def carried(plumb, slope, seconds, speed_up=0.0, t0=100.0):
    """Feed plumb a walk in a frame where a level floor falls by slope (m/m
    along x, y): the device turning and nodding as it goes, stepping at
    1.7 Hz, and gaining speed_up m/s along x over the walk. Returns where it
    ends."""
    n = math.sqrt(slope[0] ** 2 + slope[1] ** 2 + 1)
    up = (slope[0] / n, slope[1] / n, 1 / n)             # which way is up, in the frame
    w, step = 2 * math.pi * 1.7, 2.0                     # the steps: 2 m/s² back and forth
    push = speed_up / seconds
    at = (0.0, 0.0)
    for i in range(int(seconds * 200) + 1):
        t = i / 200
        q = quat(0.15 * math.sin(3 * t), 0.2 * math.cos(2 * t), 0.5 * t)   # body in the map
        if i % 20 == 0:
            at = (0.3 * t + push * t * t / 2 - step / w / w * math.sin(w * t), -step / w / w * math.cos(1.3 * w * t) / 1.69)
            plumb.add_pose(t0 + t - 0.05, *at, 0.1)      # stamped a little behind the IMU, as they are
        f = (9.81 * up[0] + push + step * math.sin(w * t), 9.81 * up[1] + step * math.cos(1.3 * w * t), 9.81 * up[2])
        plumb.add(t0 + t, q, *move_point((q_inv(q), (0.0, 0.0, 0.0)), *f))
    return at + (0.1,)


def test_the_accelerometer_says_how_the_map_is_tilted():
    for slope in ((0.04, -0.015), (-0.06, 0.07), (0.0, 0.0)):
        plumb = Plumb(100.0)
        carried(plumb, slope, 10.0)
        got = plumb.slope()
        # To 0.35°: the steps do not average out of a window that ends in the middle of one.
        assert got is not None and math.hypot(got[0] - slope[0], got[1] - slope[1]) < 0.006, (slope, got)
        # And when it was so: half-way through what was read, the first two seconds left out.
        assert abs(got[2] - (100.0 + (Plumb.SKIP_S + 10.0) / 2)) < 0.6, got
    # Walking off from a standstill is not a tilt: 1.5 m/s gained in 8 s would read as 1.1°.
    plumb = Plumb(100.0)
    carried(plumb, (0.0, 0.0), 8.0, speed_up=1.5)
    got = plumb.slope()
    assert math.hypot(*got[:2]) < 0.006, got
    raw = [sum(r[k] for r in plumb.rows) / sum(r[5] for r in plumb.rows) for k in (2, 4)]
    assert raw[0] / raw[1] > 0.015, raw
    # Only the last seconds count, and too few say nothing.
    plumb = Plumb(100.0)
    carried(plumb, (0.0, 0.0), 30.0)
    assert len(plumb.rows) == Plumb.MAX_S and plumb.track[-1][0] - plumb.track[0][0] > Plumb.MAX_S
    got = plumb.slope(8, 6.0)
    assert got is not None and abs(got[2] - 125.5) < 0.6 and plumb.slope(8, 9.5) is None, got
    assert abs(plumb.where(got[2])[0] - got[2]) < 0.11 and plumb.where(0.0) == plumb.track[0]
    plumb = Plumb(100.0)
    carried(plumb, (0.04, 0.0), Plumb.SKIP_S + Plumb.MIN_S - 1.0)
    assert plumb.slope() is None
    # Nor do samples without a pose near them: a Point-LIO that has stopped talking.
    plumb = Plumb(100.0)
    plumb.add_pose(100.0, 0.0, 0.0)
    plumb.add(103.0, (0.0, 0.0, 0.0, 1.0), 0.0, 0.0, 9.81)
    assert plumb.slope() is None and not plumb.rows


def test_continuous_level_does_not_read_turning_as_tilt():
    # A level circle at 1 m/s. Poses arrive 100 ms behind the IMU.
    plumb = Plumb(0.)
    w = math.pi / 6
    for i in range(4001):
        t = i / 200
        if i >= 20 and i % 20 == 0:
            s = (i - 20) / 200
            plumb.add_pose(s, math.sin(w*s)/w, -math.cos(w*s)/w)
        plumb.add(t, IDENTITY[0], -w*math.sin(w*t), w*math.cos(w*t), 9.81)
    once = plumb.slope()
    assert math.hypot(*plumb.slope(LEVEL_WINDOW_S)[:2]) > 0.0005
    x, y, mid = plumb.slope(LEVEL_WINDOW_S, centered=True)
    assert math.hypot(x, y) < 0.00005
    # Neither the partial last row nor the preceding second is bracketed.
    assert abs(mid - (2. + 18.995) / 2) < 1e-8
    assert plumb.slope() == once
    plumb.add_pose(21., 1., 2.)
    assert plumb.slope(LEVEL_WINDOW_S, centered=True) is None


def test_continuous_level_where_keeps_exact_or_preceding_pose_after_history_rolls():
    up = Plumb(0.)
    for i in range(251):
        up.add_pose(i / 10 + .002 * (i % 5), i, -i)
        if i not in (0, 7, 8, 9, 250):
            continue
        track = list(up.track)
        assert up.where(-1.) is track[0]
        assert up.where(100.) is track[-1]
        for j, row in enumerate(track):
            assert up.where(row[0]) is row
            assert up.where(row[0] - .01) is track[max(0, j - 1)]
    assert up.track[0][0] > 0.


def test_continuous_level_speed_uses_last_pose_at_or_before_target():
    for hz in (8, 10, 12, 20):
        up = Plumb(0.)
        for i in range(30):
            t = i / hz + (0.002 if i % 3 == 1 else 0.)
            x, y = i * i, -i
            up.add_pose(t, x, y)
            if i < 6:
                continue
            target = t - Plumb.SPEED_S
            was = next((r for r in reversed(up.track) if r[0] <= target), up.track[0])
            dt = t - was[0]
            if dt >= 0.6 * Plumb.SPEED_S:
                assert up.v == ((x - was[1]) / dt, (y - was[2]) / dt)
        up.add_pose(t + 1., 0., 0.)
        assert up.v is None and len(up.track) == 1


def test_continuous_level_never_extrapolates_endpoint_speeds():
    plumb = Plumb(0.)
    for i in range(101):
        t = i / 10
        plumb.add_pose(t, 2*t, -t)
    assert close(plumb._centered_speed(.15), (2., -1.))
    assert close(plumb._centered_speed(9.85), (2., -1.))
    # A lost pose clears the track. Speed estimates can resume close to
    # its new beginning, but no IMU window may use the old positions.
    plumb.add_pose(11., 0., 0.)
    plumb.add_pose(11.3, .3, 0.)
    for i in range(1201):
        # Delayed IMU samples: the first velocity would need a pose at 10.95.
        t = 11.1 + i / 200
        if i >= 60 and i % 20 == 0:
            plumb.add_pose(t, t - 11., 0.)
        plumb.add(t, IDENTITY[0], 0., 0., 9.81)
    assert plumb.slope() is not None
    assert plumb.slope(centered=True) is None


def test_continuous_level_reuses_only_a_still_bracketed_unchanged_window():
    up = Plumb(0.)
    for i in range(99):
        up.add_pose(i / 10, 0., 0.)
    for i in range(941):
        up.add(i / 100, IDENTITY[0], .2, 0., 9.81)
    first = up.slope(centered=True)
    assert first is not None and up.slope(centered=True) is first
    assert up.slope(least=8., centered=True) is None
    assert up.slope() is not first  # trailing velocity is not cached
    up.defer(9.5, IDENTITY[0], 1., 0., 9.81)
    up.catch_up((9.4, IDENTITY[0]), 9.6)
    later = up.slope(centered=True)
    assert later[0] > first[0] and later[2] > first[2]
    up.add(10., IDENTITY[0], 1., 0., 9.81)
    assert up.slope(centered=True) is later  # newest row not bracketed yet
    for i in range(99, 103):
        up.add_pose(i / 10, 0., 0.)
    full = up.slope(centered=True)
    shorter = up.slope(last=5, centered=True)
    assert full[2] > later[2] and shorter[2] > full[2]
    for i in range(103, 271):
        up.add_pose(i / 10, 0., 0.)
    assert up.slope(last=5, centered=True) is None  # first speed no longer covered


def test_continuous_level_drops_cached_gravity_on_repeated_timestamps_after_reset():
    up = Plumb(0.)
    for x in (.3, -.3):
        for i in range(101):
            up.add_pose(i / 10, 0., 0.)
        for i in range(951):
            up.add(i / 100, IDENTITY[0], x, 0., 9.81)
        assert up.slope(centered=True)[0] * x > 0.


def test_continuous_level_first_covered_pose_starts_the_cooldown():
    for gravity in (9.81, 0.):
        m = bare_node(1.2)
        m.up, m.T, m.level_t = Plumb(0.), IDENTITY, 0.
        m.leaned = [0.] * 4
        attempts = []
        for i in range(3301):
            t = i / 200
            if i % 20 == 0:
                m.up.add_pose(t, 0., 0.)
            m.up.add(t, IDENTITY[0], .3, 0., gravity)
            if i % 20 == 0:
                last = m.level_t
                m._maybe_keep_level(t)
                if last != m.level_t:
                    attempts.append(m.level_t)
        # The row ending at 14.995 needs poses through 15.145. Before
        # that the preceding row covers just 12 s, not the required 12.8.
        assert attempts == [15.2, 15.5, 15.7, 16., 16.2, 16.5], attempts
        assert (m.T != IDENTITY) == bool(gravity)
        assert m.up.first_level == (not gravity)
        m.up.add_pose(18., 0., 0.)
        m._maybe_keep_level(18.)
        assert m.level_t == 16.5 and not m.up.has_level_window()
        assert m.up.level_due is None and m.up.first_level


def test_continuous_level_limits_tilt_by_elapsed_time_without_catching_up_after_a_pause():
    m = bare_node(1.2)
    m.T, m.up = IDENTITY, Plumb(0.)
    m.up.add_pose(20., 0., 0.)
    m.up.has_level_window = lambda: True
    steps = []
    m._tilt = lambda slope, pivot: steps.append(math.degrees(math.atan(math.hypot(*slope))))
    m._up_in_map = lambda *args, **kwargs: None
    m._maybe_keep_level(20.)
    assert not steps and m.up.first_level
    m._up_in_map = lambda *args, **kwargs: (.02, 0., 1.15, 20.)
    for t in (20.25, 20.25, 20.55, 20.74, 20.75, 23., 23.01, 23.25):
        m._maybe_keep_level(t)
    # First valid reading, then 0.30s, 0.20s, a pause capped at 0.50s, 0.25s.
    assert close(steps, [.2, .06, .04, .1, .05], 1e-9), steps
    assert m.up.level_due == 23.5
    m.up = Plumb(1.)
    m.up.add_pose(1., 0., 0.)
    m.up.has_level_window = lambda: True
    m._maybe_keep_level(1.)
    assert len(steps) == 6 and abs(steps[-1] - .2) < 1e-9


def test_continuous_level_does_not_replace_an_already_level_transform():
    m = bare_node(1.2)
    m.T, m.up = IDENTITY, Plumb(0.)
    m._up_in_map = lambda *args, **kwargs: (1e-12, 0., 6e-11, 0.)
    m._keep_level()
    assert m.T is IDENTITY and not m.up.first_level


def test_continuous_level_late_pose_recovers_each_sample_once_in_its_orientation():
    up = Plumb(0.)
    for i in range(31):
        up.add_pose(i / 10, 0., 0.)
    q = quat(0., 0., math.pi / 2)
    up.defer(3.42, q, 1., 0., 9.81)
    up.defer(3.54, IDENTITY[0], 2., 0., 9.81)
    up.add_pose(3.1, 0., 0.)
    up.catch_up((3.1, q), 3.55)
    assert len(up.pending) == 1 and up.rows[0][5] == 1
    assert close(up.rows[0][2:5], (-1., 0., 9.81))
    up.add_pose(3.2, 0., 0.)
    up.catch_up((3.2, q), 3.56)
    up.catch_up((3.2, q), 3.57)
    assert not up.pending and up.rows[0][5] == 2
    assert close(up.rows[0][2:5], (-1., 2., 19.62))


def test_continuous_level_pending_is_bounded_and_cannot_cross_a_pose_gap():
    up = Plumb(0.)
    for i in range(31):
        up.add_pose(i / 10, 0., 0.)
    for i in range(500):
        up.defer(3.41 + i / 10000, IDENTITY[0], 0., 0., 9.81)
    assert len(up.pending) == 64
    up.add_pose(3.1, 0., 0.)
    up.catch_up((3.1, IDENTITY[0]), 3.8)
    assert not up.pending and not up.rows
    up.defer(3.82, IDENTITY[0], 0., 0., 9.81)
    up.add_pose(3.7, 0., 0.)
    assert not up.pending and not up.rows


def test_a_frame_tied_tilted_is_levelled_where_the_device_stands():
    # The pose a ride began with was pitched and rolled a few degrees more than
    # the device was; the new instance, level in itself, was tied to it.
    lean = q_turn((math.radians(1.5), math.radians(-4.0), 0.0))
    here = (12.0, -3.0, 9.4)
    T = tie_frames(here, q_mul(lean, quat(0.0, 0.0, 2.1)), (0.5, 0.2, 0.1), quat(0.0, 0.0, 0.3))
    floor = [(0.5 + dx, 0.2 + dy, 0.1) for dx, dy in ((10.0, 0.0), (0.0, 10.0), (-7.0, 4.0))]   # level, in truth
    assert max(abs(move_point(T, *p)[2] - here[2]) for p in floor) > 0.6
    m = bare_node(9.4)
    m.T = T
    m.up = Plumb(100.0)                      # of the new instance, in its own frame: straight up
    carried(m.up, (0.0, 0.0), 9.0, speed_up=0.8)
    m._level((0.5, 0.2, 0.1))
    assert close(move_point(m.T, 0.5, 0.2, 0.1), here)
    assert max(abs(move_point(m.T, *p)[2] - here[2]) for p in floor) < 0.04, [move_point(m.T, *p) for p in floor]
    assert abs(yaw_of(m.T[0]) - yaw_of(T[0])) < math.radians(0.2)
    # A frame that is level stays as it is: the instance leans, and was tied the other way by as much.
    # So does any frame the accelerometer has said too little about.
    up = move_point((q_inv(T[0]), (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0)
    for slope, seconds in (((up[0] / up[2], up[1] / up[2]), 9.0), ((0.0, 0.0), 3.0), (None, 0.0)):
        m.T = T
        m.up = slope and Plumb(100.0)
        if slope:
            carried(m.up, slope, seconds)
        m._level((0.5, 0.2, 0.1))
        assert close(m.T[0], T[0], 2e-3) and close(m.T[1], T[1], 0.03), (slope, m.T, T)
    # Nor is a tilt believed that no pose has ever had.
    m.up = Plumb(100.0)
    carried(m.up, (0.3, 0.0), 9.0)
    m._level((0.5, 0.2, 0.1))
    assert m.T == T


def test_levelling_gives_back_the_height_lost_on_the_way_out_of_the_car():
    # Tied 3° off, the device walks 9 m from the car along a level floor, and in the map sinks as it goes.
    lean = q_turn((math.radians(1.0), math.radians(-2.8), 0.0))
    here, tied, raw_q = (12.0, -3.0, 9.4), (0.5, 0.2, 0.1), quat(0.0, 0.0, 0.3)
    held_q = q_mul(lean, quat(0.0, 0.0, 2.1))
    m = bare_node(9.4)
    m.T = tie_frames(here, held_q, tied, raw_q)
    now = (-1.55, -8.56, 0.1)
    assert abs(move_point(m.T, *now)[2] - here[2]) > 0.3
    m.up = Plumb(100.0)
    carried(m.up, (0.0, 0.0), 9.0)
    m.gyro, m.q_hist = Gyro(), collections.deque()
    m.leaving = {"q": held_q, "q_t": None, "poses": EXIT_POSES - 1, "mono": 0.0, "off": [], "clouds": [],
                 "tied": tied, "car": True}
    m._leave_car(1.0, True, 100.0, now, raw_q)
    # Level again about the car, where the height was known: the floor walked since is at that height.
    assert m.leaving is None
    assert close(move_point(m.T, *tied), here, 1e-3) and abs(move_point(m.T, *now)[2] - here[2]) < 0.04, m.T


def test_a_map_that_leans_as_it_goes_is_kept_level():
    # Point-LIO's own frame has come to lean 1.3°: walking on along x, the height sinks 2 cm a metre.
    lean = (0.02, -0.01)
    m = bare_node(1.1)
    m.T = (quat(0.0, 0.0, 0.0), (5.0, 6.0, 7.0))
    m.up = Plumb(100.0)
    now = carried(m.up, lean, LEVEL_WINDOW_S + 6.0)
    t_mid = m.up.slope(LEVEL_WINDOW_S, centered=True)[2]
    then = m.up.where(t_mid)[1:]
    assert 6.0 < m.up.track[-1][0] - t_mid < 10.0 and now[0] - then[0] > 2.0
    was = [move_point(m.T, *p) for p in (then, now)]
    read = m._up_in_map(LEVEL_WINDOW_S, centered=True)
    assert math.hypot(read[0] - lean[0], read[1] - lean[1]) < 0.006 and 1.0 < read[2] < 1.6, read
    # One go takes off no more than a fifth of a degree, about where the device was when that was read.
    m._keep_level()
    step = math.tan(math.radians(LEVEL_STEP_DEG))
    left = m._up_in_map(LEVEL_WINDOW_S, centered=True)
    assert abs(math.hypot(*read[:2]) - math.hypot(*left[:2]) - step) < 1e-4, (read, left)
    assert close(move_point(m.T, *then), was[0], 1e-9)
    # In the end the frame is level, and the steps taken since have the height they lost.
    for _ in range(12):
        m._keep_level()
    assert math.hypot(*m._up_in_map(LEVEL_WINDOW_S, centered=True)[:2]) < 1e-6
    assert close(move_point(m.T, *then), was[0], 1e-9) and abs(yaw_of(m.T[0])) < 1e-3
    rose = move_point(m.T, *now)[2] - was[1][2]
    should = read[0] * (now[0] - then[0]) + read[1] * (now[1] - then[1])
    assert should > 0.04 and abs(rose - should) < 1e-3, (rose, should)
    assert math.hypot(m.leaned[0] - read[0], m.leaned[1] - read[1]) < 1e-4, m.leaned
    # Level, it is left alone; and nothing is done on less than most of the window.
    T = m.T
    m._keep_level()
    assert close(m.T[0], T[0], 1e-9) and close(m.T[1], T[1], 1e-9)
    m.T, m.up = IDENTITY, Plumb(100.0)
    carried(m.up, lean, Plumb.SKIP_S + 0.6 * LEVEL_WINDOW_S)
    m._keep_level()
    assert m.T == IDENTITY


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def test_batched_wall_angles_are_identical_to_full_histograms():
    rng = np.random.default_rng(413)
    # A batch can straddle the two axes, or end with just one direction.
    for n, count, cell, far in ((800, 90, .03, 2.5), (7999, 90, .03, 2.5), (2500, 90, .08, 20),
                                (4000, 17, .03, 2.5), (5500, 9, .03, 2.5), (16385, 1, .05, 15)):
        xy = rng.uniform(-0.7*far, 0.7*far, (n, 2))
        xy[:3] = [[0., 0.], [cell, -cell], [-cell, 0.]]
        a = np.radians(np.arange(count) if count == 90 else (np.arange(count) - count//2) * .05)
        x, y = xy[:, :1], xy[:, 1:]
        c, s = np.cos(a), np.sin(a)
        w = np.concatenate((x*c+y*s, y*c-x*s), axis=1)
        span = int(2*far/cell)+4
        idx = np.floor(w/cell).astype(np.int64)+span//2+np.arange(2*count)*span
        h = np.bincount(idx.ravel(), minlength=2*count*span).reshape(2*count, span)
        score = ((h[:, 1:]+h[:, :-1])**2).sum(axis=1)
        np.testing.assert_array_equal(map_frame.bunched(xy, a, cell, far), score[:count]+score[count:])


def test_batched_wall_angles_at_signed_bin_and_buffer_boundaries():
    # Three directions fit exactly at the limit; one extra point changes
    # the batch size. Exercise both shared float64 and separate float32 storage.
    for dtype, limit in ((np.float64, 24576), (np.float32, 16384)):
        cell = dtype(.05)
        edge = np.arange(-40, 41, dtype=dtype) * cell
        values = np.stack((np.nextafter(edge, dtype(-np.inf)), edge,
                           np.nextafter(edge, dtype(np.inf))), axis=1).ravel()
        # Read both directions from a strided, reversed angle grid.
        angles = np.radians(np.arange(-2., 2.5, .5, dtype=dtype))[::-2]
        angles.setflags(write=False)
        for n in (limit // 3, limit // 3 + 1, limit + 1):
            xy = np.resize(values, (n, 3))[::-1, :2]
            xy.setflags(write=False)
            expected = []
            for c, s in zip(np.cos(angles), np.sin(angles)):
                x, y = xy.T
                score = 0
                for w in (x*c + y*s, y*c - x*s):
                    bins = np.floor(w / cell).astype(np.intp) + 100
                    h = np.bincount(bins, minlength=200)
                    score += np.sum((h[1:] + h[:-1])**2, dtype=np.int64)
                expected.append(score)
            np.testing.assert_array_equal(map_frame.bunched(xy, angles, cell, 4.), expected)
            np.testing.assert_array_equal(
                map_frame.bunched(xy, angles, cell, 4., per_direction=True), expected)


def test_car_wall_batches_match_default_for_full_and_partial_batches():
    walls = CarWalls()
    rng = np.random.default_rng(293)
    for dtype in (np.float64, np.float32):
        for n in (800, 2999, 3000, 3001, 4096, 4097, 7999):
            xy = rng.uniform(-1.5, 1.5, (n, 3)).astype(dtype)[::-1, :2]
            xy[::7] = [-walls.BIN, walls.BIN]
            xy[:4] = [[walls.far, 0.], [-walls.far, 0.], [0., walls.far], [0., -walls.far]]
            xy.setflags(write=False)
            for count in (1, 8, 9, 17, 20, 21, 90):
                angles = np.radians(np.arange(count, dtype=dtype))
                expected = map_frame.bunched(xy, angles, walls.BIN, walls.far)
                np.testing.assert_array_equal(walls.bunched(xy, angles), expected)


def test_car_fine_scores_preserve_ties_and_require_an_exact_centre():
    walls = CarWalls()
    xy = np.zeros((walls.LEAST, 2))
    calls = []

    def tied(points, angles):
        calls.append(angles.copy())
        return np.ones(len(angles))

    walls.bunched = tied
    for count in (9, 21):
        mid = count // 2
        fine = 1. + np.radians((np.arange(count) - mid) * .05)
        fine.setflags(write=False)
        scores = walls._fine_scores(xy, fine, 1., 1.)
        np.testing.assert_array_equal(calls.pop(), np.delete(fine, mid))
        np.testing.assert_array_equal(scores, np.ones(count))
        assert scores.argmax() == 0
        scores = walls._fine_scores(xy, fine, 1., 2.)
        assert scores.argmax() == mid and scores[mid] == 2.
        assert len(calls.pop()) == count - 1
        # A one-ulp difference can move points across a histogram boundary.
        scores = walls._fine_scores(xy, fine, np.nextafter(1., np.inf), 2.)
        np.testing.assert_array_equal(calls.pop(), fine)
        np.testing.assert_array_equal(scores, np.ones(count))


def test_wall_angle_search_handles_empty_and_read_only_inputs():
    a = np.radians([-2., -.05, 0., .05, 2.])
    xy = np.array([[.03, -.03, 1.], [-.06, .09, 2.], [0., 0., 3.]], np.float32)[:, :2]
    xy.setflags(write=False)
    a.setflags(write=False)
    np.testing.assert_array_equal(map_frame.bunched(xy[:0], a, .03, 2.5), np.zeros(len(a)))
    assert map_frame.bunched(xy, a[:0], .03, 2.5).shape == (0,)
    expected = map_frame.bunched(xy.astype(np.float64), a, .03, 2.5)
    np.testing.assert_array_equal(map_frame.bunched(xy, a, .03, 2.5), expected)


def test_idle_wall_search_resumes_on_motion_and_does_not_block_odom():
    with a_node() as (m, dev):
        dev.go(2)
        m.reach = 1.
        rng = np.random.default_rng(5)
        xyz = rng.uniform(-1, 1, (5000, 3)).astype(np.float32)
        car = m.car
        calls = []
        def flat(points, angles):
            assert not m.lock.locked()
            calls.append(len(angles))
            return np.ones(len(angles))
        car.bunched = flat
        for i in range(20):
            m.on_scan(wire(dev.t+i/10, xyz))
        assert 10 <= calls.count(90) <= 14 and not car.rows
        before = calls.count(90)
        m.raw_speed = 1.0
        for i in range(5):
            m.on_scan(wire(dev.t+2+i/10, xyz))
        assert calls.count(90) == before + 5


def test_cloud_moves_like_points_and_keeps_other_fields():
    names = ["x", "y", "z", "intensity"]
    msg = PointCloud2(height=1, width=3, point_step=24, row_step=72, is_bigendian=False)
    msg.fields = [PointField(n, off, PointField.FLOAT32, 1) for n, off in zip(names, (0, 4, 8, 16))]
    raw = np.zeros(3, dtype={"names": names, "formats": ["<f4"] * 4, "offsets": [0, 4, 8, 16], "itemsize": 24})
    raw["x"], raw["y"], raw["z"], raw["intensity"] = [1, 0, -2], [0, 1, 5], [0.5, 1.5, -1], [7, 8, 9]
    msg.data = raw.tobytes()
    T = (quat(0.0, 0.0, math.pi / 2), (10.0, 20.0, 3.0))
    move_cloud(msg, T)
    out = np.frombuffer(msg.data, dtype=raw.dtype)
    for i in range(3):
        want = move_point(T, float(raw["x"][i]), float(raw["y"][i]), float(raw["z"][i]))
        assert close((out["x"][i], out["y"][i], out["z"][i]), want, 1e-5)
    assert list(out["intensity"]) == [7, 8, 9]


def test_padded_big_endian_cloud_preserves_rows_and_non_xyz_bytes():
    msg = PointCloud2(height=2, width=1, point_step=16, row_step=20, is_bigendian=True)
    msg.fields = [PointField(n, 4*i, PointField.FLOAT32, 1) for i, n in enumerate("xyz")]
    msg.data = b"".join(struct.pack(">fff", x, 0, 1) + b"padding!" for x in (1, 3))
    assert abs(map_frame.scan_reach(msg, 0, 0)-2.6) < 1e-5
    move_cloud(msg, (IDENTITY[0], (1, 2, 3)))
    assert map_frame.cloud_xyz(msg).tolist() == [[2, 2, 4], [4, 2, 4]]
    assert msg.data[12:20] == msg.data[32:40] == b"padding!"
    msg.data = struct.pack(">f", float("inf")) + msg.data[4:]
    assert map_frame.cloud_xyz(msg).tolist() == [[4, 2, 4]]
    assert map_frame.scan_reach(msg, 0, 2) == 4


# ── Point-LIO restarting where nobody planned it ─────────────────────


class Clock:
    """Stands in for the time module inside map_frame."""

    def __init__(self):
        self.t = 5000.0

    def monotonic(self):
        return self.t

    def time(self):
        return 1.7e9 + self.t


class Sent:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        if isinstance(msg, Odometry):
            p = msg.pose.pose.position
            o = msg.pose.pose.orientation
            msg = (msg.header.frame_id, p.x, p.y, p.z, (o.x, o.y, o.z, o.w), msg.header.stamp.to_sec())
        self.msgs.append(msg)


@contextlib.contextmanager
def a_node(keep=True, level_new=False, keep_level=False, along_walls=False, smoke=True, ride_wait=0.0, tunnel=True):
    """A MapFrame as main() makes it, acting on what it sees, with no ROS behind it.
    Whatever the board's own config/common.env says of these switches. ride_wait: how long after a lift ride is
    known Point-LIO is restarted for it (RIDE_RESTART_WAIT_S; at once, unless that is what is looked at)."""
    was = (map_frame.time, rospy.Publisher, rospy.Subscriber, map_frame.ACT, map_frame.KEEP_MAP, map_frame.LEVEL_NEW,
           map_frame.KEEP_LEVEL, map_frame.ALONG_WALLS, map_frame.SMOKE, map_frame.TUNNEL_HOLD)
    waited, map_frame.RIDE_RESTART_WAIT_S = map_frame.RIDE_RESTART_WAIT_S, ride_wait
    clock = map_frame.time = Clock()
    rospy.Publisher, rospy.Subscriber = (lambda *a, **k: Sent()), (lambda *a, **k: None)
    map_frame.ACT, map_frame.KEEP_MAP, map_frame.LEVEL_NEW, map_frame.KEEP_LEVEL = True, keep, level_new, keep_level
    map_frame.ALONG_WALLS, map_frame.SMOKE, map_frame.TUNNEL_HOLD = along_walls, keep and smoke, tunnel
    try:
        m = MapFrame()
        m.in_thread = False   # the map is looked for out of smoke then and there
        m.kills = []
        m._kill_lio = lambda: m.kills.append(clock.t)
        yield m, Carried(m, clock)
    finally:
        (map_frame.time, rospy.Publisher, rospy.Subscriber, map_frame.ACT, map_frame.KEEP_MAP,
         map_frame.LEVEL_NEW, map_frame.KEEP_LEVEL, map_frame.ALONG_WALLS, map_frame.SMOKE, map_frame.TUNNEL_HOLD) = was
        map_frame.RIDE_RESTART_WAIT_S = waited


class Carried:
    """What a node is fed by a device carried about level: the IMU at 200 Hz,
    shaken while it is walked with, and every 0.1 s a pose (and a scan of
    `world`, if there is one) from whichever Point-LIO is running, in that
    instance's own frame."""

    def __init__(self, m, clock, world=None):
        self.m, self.clock, self.world = m, clock, world
        self.t = 100.0                   # the lidar's clock
        self.at = (0.0, 0.0, 1.2)        # where the device really is,
        self.heading = 0.0               # and which way it faces
        self.seq = 0
        self.origin, self.yaw0 = (0.0, 0.0, 0.0), 0.0    # the running instance's frame, in the world
        self.worst = 0.0                 # the furthest a pose given out has been from the device, in plan
        self.sway = 0.0                  # rad: how far the wearer's trunk rolls to either side, once a second
        self.vz = 0.0                    # m/s: up or down the stairs
        self.scans = False               # the lidar's own scans of `world` are fed as well (on_scan)
        self.texture = False             # fixed reflectivity patches on the walls
        self.blind = False               # in smoke: those scans hold the smoke about the lidar and nothing else
        self.gyro_off = 0.0              # rad/s the gyro reads about the vertical with the device at rest
        self.lean = None                 # how the running instance's frame is tilted in the world, a quaternion,
        self.bent_at = None              # about this place in the world (x, y, z); its origin if none

    def restart(self, yaw0=0.0):
        """A new instance: its frame starts where the device is, turned by yaw0."""
        self.seq, self.origin, self.yaw0 = 0, self.at, yaw0

    def raw(self, pts, leaning=True):
        c, s = math.cos(-self.yaw0), math.sin(-self.yaw0)
        d = np.asarray(pts, np.float64) - self.origin
        d = np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)
        if self.lean is None or not leaning:
            return d
        about = 0.0 if self.bent_at is None else self.raw([self.bent_at], leaning=False)[0]
        return (d - about) @ np.asarray(map_frame.q_matrix(self.lean)) + about   # its inverse, by rows

    def go(self, seconds, v=(0.0, 0.0), lio=True, imu=True, turn=0.0, pose=None, rise=0.0, march=False):
        """Carry on for so long at v m/s, turning at `turn` rad/s, the way walked
        turning too, and going up at `rise` m/s. lio: Point-LIO is speaking.
        pose: what it says instead of the truth, (x, y, z) in its frame."""
        vx, vy = v
        walking = march or math.hypot(vx, vy) > 0.05
        for _ in range(int(round(seconds * 10))):
            for i in range(20):
                self.heading += turn / 200
                was = self.vz
                self.vz += max(-0.0025, min(0.0025, rise - self.vz))   # 0.5 m/s² onto the stairs and off them
                self.at = (self.at[0], self.at[1], self.at[2] + self.vz / 200)
                if imu:
                    t = self.t + (i + 1) / 200
                    msg = Imu()
                    msg.header.stamp = rospy.Time.from_sec(t)
                    g = 9.81 + (3.0 * math.sin(2 * math.pi * 2.0 * t) if walking else 0.0) + (self.vz - was) * 200
                    roll = self.roll(t)
                    msg.linear_acceleration.y = g * math.sin(roll)
                    msg.linear_acceleration.z = g * math.cos(roll)
                    msg.angular_velocity.x = self.sway * 2 * math.pi * math.cos(2 * math.pi * t)
                    msg.angular_velocity.y = turn * math.sin(roll)
                    msg.angular_velocity.z = turn * math.cos(roll) + self.gyro_off
                    self.m.on_imu(msg)
            c, s = math.cos(turn * 0.1), math.sin(turn * 0.1)
            vx, vy = c * vx - s * vy, s * vx + c * vy
            self.t += 0.1
            self.clock.t += 0.1
            self.at = (self.at[0] + vx * 0.1, self.at[1] + vy * 0.1, self.at[2])
            if self.scans and self.blind:
                puff = np.random.default_rng(self.seq).normal(0.0, 0.1, (500, 3)).astype(np.float32)
                self.m.on_scan(wire(self.t - 0.1, np.concatenate([puff, np.zeros((19500, 3), np.float32)])))
            elif self.scans and self.world is not None:
                # In the lidar's own frame, as the device faced half way through the scan.
                near = self.world[np.hypot(self.world[:, 0] - self.at[0], self.world[:, 1] - self.at[1]) < 14]
                c, s = math.cos(turn * 0.05 - self.heading), math.sin(turn * 0.05 - self.heading)
                d = near - self.at
                r = (near[:, 0] * 713 % 90).astype(np.uint8) if self.texture else None
                self.m.on_scan(wire(self.t - 0.1, np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1],
                                                            d[:, 2]], axis=1), reflectivity=r))
            if lio:
                x, y, z = pose or self.raw([self.at])[0]
                if self.world is not None:
                    near = self.world[np.hypot(self.world[:, 0] - self.at[0], self.world[:, 1] - self.at[1]) < 14]
                    self.m.raw_xy = (x, y)   # the pose is out before the scan
                    self.m.on_cloud(xyz_cloud(rospy.Header(stamp=rospy.Time.from_sec(self.t)), self.raw(near)))
                msg = Odometry()
                msg.header.seq, msg.header.stamp = self.seq, rospy.Time.from_sec(self.t - 0.05)
                msg.child_frame_id = "body"
                p, o = msg.pose.pose.position, msg.pose.pose.orientation
                p.x, p.y, p.z = float(x), float(y), float(z)
                o.x, o.y, o.z, o.w = quat(self.roll(self.t - 0.05), 0.0, self.heading - self.yaw0)
                if self.lean is not None:
                    o.x, o.y, o.z, o.w = q_mul(q_inv(self.lean), (o.x, o.y, o.z, o.w))
                self.seq += 1
                self.m.on_odom(msg)
            said = len(self.m.pub_odom.msgs)
            self.m.tick()
            if lio or len(self.m.pub_odom.msgs) > said:
                self.worst = max(self.worst, math.dist(self.shown()[1:3], self.off()[:2]))

    def roll(self, t):
        return self.sway * math.sin(2 * math.pi * t)

    def off(self):
        """Where the device is, as the first instance had it."""
        return tuple(np.subtract(self.at, self.first)) if hasattr(self, "first") else self.at

    def shown(self):
        """The last pose the node gave out: (map name, x, y, z, q, stamp)."""
        return self.m.pub_odom.msgs[-1]


def wire(stamp, xyz, name=b"livox_frame", reflectivity=None):
    """A livox CustomMsg of these points as rospy hands one on unread (AnyMsg)."""
    pts = np.zeros(len(xyz), map_frame.LIVOX_POINT)
    pts["x"], pts["y"], pts["z"] = np.asarray(xyz, np.float32).T
    if reflectivity is not None:
        pts["r"] = reflectivity
    sec = int(stamp)
    msg = rospy.AnyMsg()
    msg._buff = (struct.pack("<IIII", 7, sec, int(round((stamp - sec) * 1e9)), len(name)) + name
                 + struct.pack("<QIB3x", 0, len(pts), 192) + struct.pack("<I", len(pts)) + pts.tobytes())
    msg._connection_header = {"type": "livox_ros_driver2/CustomMsg"}
    return msg


def a_car(rng, at, half=0.8):
    """Points on the four walls of a lift car about `at`."""
    side = np.column_stack([rng.uniform(-half, half, 4000), np.full(4000, half), rng.uniform(0.0, 2.3, 4000)])
    car = np.concatenate([side * (1, 1, 1), side * (1, -1, 1), side[:, [1, 0, 2]], side[:, [1, 0, 2]] * (-1, 1, 1)])
    return car + (at[0], at[1], 0.0)


def test_a_scan_is_read_as_the_lidar_sent_it():
    xyz = np.array([[1.5, -2.0, 0.25], [0.0, 0.0, 0.0], [-7.25, 3.0, 1.0]], np.float32)
    stamp, got = livox_xyz(wire(1796710950.25, xyz)._buff)
    assert abs(stamp - 1796710950.25) < 1e-6 and got.dtype == np.float32 and (got == xyz).all()
    stamp, got = livox_xyz(wire(12.5, xyz[:0], name=b"")._buff)
    assert stamp == 12.5 and got.shape == (0, 3)


def test_livox_packed_coordinates_keep_wire_stride_and_own_their_copy():
    # Pack independently of the decoder's dtype, including nonzero dt/tag/line.
    raw = (struct.pack("<IIII3sQIB3xI", 7, 12, 500000000, 3, b"lid", 0, 2, 192, 2)
           + struct.pack("<IfffBBB", 13, 1., -0., -3., 47, 8, 2)
           + struct.pack("<IfffBBB", 29, 4., 5., 6., 192, 7, 1))
    stamp, xyz, r = livox_xyz(raw, True)
    assert stamp == 12.5 and r.tolist() == [47, 192]
    assert xyz.flags.f_contiguous and xyz.flags.writeable
    assert xyz.tolist() == [[1., 0., -3.], [4., 5., 6.]] and np.signbit(xyz[0, 1])
    xyz[0, 0] = 9.
    assert livox_xyz(raw)[1][0, 0] == 1.
    with np.testing.assert_raises(ValueError):
        livox_xyz(raw[:-1])


def test_livox_range_boundaries_and_reflectivity_survive_bad_returns():
    half, two = np.float32(0.5), np.float32(2)
    xyz = np.array([[0, 0, half], [np.nextafter(half, np.float32(0)), 0, 0],
                    [0, -two, 0], [0, 0, -np.nextafter(two, np.float32(0))],
                    [0, 0, 0]], np.float32)
    levels = [255, 0, 7, 126, 1]
    bad = np.array([[np.nan, 0, 0], [1, np.inf, 0], [0, 2, -np.inf]], np.float32)
    for points, values in ((xyz, levels), (np.insert(xyz, [0, 2, 5], bad, axis=0),
                                           [9, 255, 0, 8, 7, 126, 1, 6])):
        buff = wire(42.125, points, name=b"a", reflectivity=values)._buff
        stamp, got, intensity = livox_xyz(buff, True)
        assert stamp == 42.125 and np.array_equal(got, xyz)
        assert intensity.dtype == np.uint8 and intensity.tolist() == levels
        assert np.array_equal(livox_xyz(buff)[1], xyz)
        assert map_frame.range_counts(got) == (3, 1)
        t, decoded, r, counts = map_frame._livox_scan(buff)
        assert t == stamp and np.array_equal(decoded, got)
        assert r.tolist() == levels and counts == (3, 1)
        t, decoded, r, counts = map_frame._livox_scan(buff, count_distant=False)
        assert t == stamp and np.array_equal(decoded, got)
        assert r.tolist() == levels and counts == (3, None)
    _, got, intensity = livox_xyz(wire(12, bad)._buff, True)
    assert got.shape == (0, 3) and intensity.shape == (0,)


def test_livox_scan_keeps_finite_points_whose_squared_range_overflows():
    large = np.finfo(np.float32).max
    buff = wire(42., [[large, 0, 0], [np.inf, 0, 0], [0, 0, 2]], reflectivity=[1, 2, 3])._buff
    with np.errstate(over="ignore"):
        stamp, xyz, intensity, counts = map_frame._livox_scan(buff)
        assert map_frame._livox_scan(buff, count_distant=False)[3] == (1, None)
    assert stamp == 42. and xyz.tolist() == [[large, 0., 0.], [0., 0., 2.]]
    assert intensity.tolist() == [1, 3] and counts == (1, 1)


def in_a_car(walls, seconds, runs_off, turn=lambda t: 0.0, tilt=(0.05, -0.08), every=0.1, rng=None):
    """Feed CarWalls so many seconds in a lift car, the device held tilted and
    turned as `turn` says (rad, at t), the gyro running off `runs_off` rad/s
    about the vertical. Returns (when it began, when it ended)."""
    rng = rng or np.random.default_rng(2)
    car = a_car(rng, (0.3, -0.2)) - (0.0, 0.0, 1.2)        # the device off the middle of it, 1.2 m up
    lean = quat(tilt[0], tilt[1], 0.0)
    t0 = 500.0
    for i in range(int(seconds / every)):
        t = t0 + i * every
        body = q_mul(quat(0.0, 0.0, turn(t - t0)), lean)                    # the device in the car
        said = q_mul(quat(0.0, 0.0, turn(t - t0) + runs_off * (t - t0)), lean)   # and as the gyro has it
        R = np.array([map_frame.move_point((q_inv(body), (0.0, 0.0, 0.0)), *e) for e in np.eye(3)]).T
        for _ in range(int(every * 200)):
            walls.add_imu(*(R @ (0.0, 0.0, 9.81)))
        pts = car[rng.random(len(car)) < 0.5] @ R.T + rng.normal(0.0, 0.01, (1, 3))
        walls.add_scan(t, pts.astype(np.float32), said)
    return t0, t0 + seconds


def test_car_basis_matches_right_handed_frame_for_level_and_tilted_scans():
    rng = np.random.default_rng(316)
    for dtype in (np.float32, np.float64):
        for v in (*np.eye(3), *-np.eye(3), *rng.normal(size=(64, 3))):
            up = (v / np.linalg.norm(v)).astype(dtype)
            ref = np.eye(3, dtype=dtype)[np.argmin(np.abs(up))]
            e1 = ref - (ref @ up) * up
            e1 /= np.linalg.norm(e1)
            up.setflags(write=False)
            e1.setflags(write=False)
            expected = np.stack([e1, np.cross(up, e1), up])
            actual = map_frame._car_basis(e1, up)
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


def test_car_projection_matches_whole_scan_at_split_boundaries():
    rng = np.random.default_rng(286)
    rotation = np.asarray(map_frame.q_matrix(quat(.17, -.32, .45)))
    # Include a single-point remainder for a fixed 8192-point split,
    # plus ordinary column-major scans and the filtered row-major path.
    for n in (0, 1, 8192, 8193, 16385, 19968, 20001, 24576, 24577):
        cloud = np.asfortranarray(rng.normal(size=(n, 3)).astype(np.float32))
        for xyz in (cloud, np.ascontiguousarray(cloud), cloud[::-1], cloud.astype(np.float64)):
            xyz.setflags(write=False)
            expected = xyz.astype(np.float64) @ rotation.T
            actual = map_frame._car_projection(xyz, rotation)
            assert actual.dtype == np.float64 and not np.shares_memory(xyz, actual)
            if xyz is cloud and 8192 < n <= 24576:
                assert actual.flags.f_contiguous
                np.testing.assert_array_equal(np.hypot(actual[:, 0], actual[:, 1]),
                                              np.hypot(expected[:, 0], expected[:, 1]))
            np.testing.assert_array_equal(actual, expected)


def test_car_wall_sampling_filters_before_striding_in_scan_order():
    for n in (799, 800, 7999, 8000, 8001, 11999, 12000, 12001, 20000):
        walls = CarWalls()
        samples = []

        def score(xy, angles):
            samples.append(xy)
            return np.ones(len(angles))

        walls.bunched = score
        band = walls.BAND_M
        valid = np.column_stack((np.ones(n), np.linspace(-.5, .5, n), np.zeros(n)))
        valid[::3, 0] = -1.25
        valid[0, 2] = np.nextafter(-band, 0.)
        valid[1, 2] = np.nextafter(band, 0.)
        # Insert excluded points between valid ones so striding the raw
        # scan, or including either exact boundary, changes the result.
        edges = [[walls.NEAR_M, 0., 0.], [walls.far, 0., 0.],
                 [1., 0., -band], [1., 0., band]]
        xyz = np.vstack((valid[:1], edges, valid[1:]))
        xyz.setflags(write=False)
        walls.add_scan(1., xyz, (0., 0., 0., 1.), gravity=(0., 0., 1.))
        if n < walls.LEAST:
            assert not samples
        else:
            expected = valid[::max(1, n // walls.MOST), :2]
            assert samples
            for xy in samples:
                assert xy.flags.f_contiguous and xy is samples[0]
                np.testing.assert_array_equal(xy, expected)


def test_car_reach_matches_linear_percentile_without_reordering_ranges():
    walls = CarWalls()
    rng = np.random.default_rng(280)
    for n in (*range(walls.LEAST - 1, walls.LEAST + 10), 19999, 20000):
        visible = rng.uniform(.31, 20., n)
        r = np.r_[visible, 0., walls.NEAR_M, np.nan][::-1]
        r.setflags(write=False)
        seen = r > walls.NEAR_M
        expected = None if n < walls.LEAST else np.percentile(visible, 80)
        assert walls._reach(r, seen) == expected
    walls._LINEAR_REACH = False
    assert walls._reach(r, seen) == expected


def test_car_reach_at_the_search_threshold():
    # The two ranks either side of the percentile straddle the gate.
    for n in range(1002, 1007):
        walls = CarWalls()
        i = int((n - 1) * .8)
        xyz = np.zeros((n, 3))
        xyz[:i + 1, 0] = np.nextafter(walls.far, -np.inf)
        xyz[i + 1:, 0] = np.nextafter(walls.far, np.inf)
        expected = np.percentile(xyz[:, 0], 80)
        reach = walls.add_scan(1., xyz, (0., 0., 0., 1.), gravity=(0., 0., 1.))
        assert reach == expected
        assert (bool(walls.rows) or walls.misses > 0) == (expected <= walls.far)


def test_the_walls_of_a_lift_car_show_how_far_the_gyro_has_run_off():
    # Standing, then turning round to face the door and back: the gyro 0.1 °/s ahead all the while.
    turn = lambda t: 0.0 if t < 10 else min(3.0, 0.5 * (t - 10)) if t < 25 else max(0.5, 3.0 - 0.4 * (t - 25))
    for rate in (0.1, -0.15, 0.0):
        walls = CarWalls()
        t0, t1 = in_a_car(walls, 40.0, math.radians(rate), turn)
        got = walls.turned(t0, t1)
        # Less the second at either end that the first and the last of it are the middle of.
        assert got is not None and abs(math.degrees(got) - rate * 38.0) < 0.25, (rate, math.degrees(got))
        # Since half way: half of it.
        assert abs(math.degrees(walls.turned(t0 + 20.0, t1)) - rate * 18.0) < 0.25
    # Too short a look says nothing; nor do walls further off than a car's, or what is no box at all.
    walls = CarWalls()
    t0, t1 = in_a_car(walls, 3.0, 0.002)
    assert walls.turned(t0, t1) is None
    rng = np.random.default_rng(4)
    hall, heap = CarWalls(), CarWalls()
    for i in range(300):
        for w in (hall, heap):
            w.add_imu(0.0, 0.0, 9.81)
        far = hall.add_scan(500.0 + 0.1 * i, (a_car(rng, (0.0, 0.0), 6.0) - (0, 0, 1.2)).astype(np.float32), (0.0, 0.0, 0.0, 1.0))
        heap.add_scan(500.0 + 0.1 * i, rng.uniform(-1.5, 1.5, (6000, 3)).astype(np.float32), (0.0, 0.0, 0.0, 1.0))
    assert far > 2.5 and not hall.rows and hall.turned(500.0, 530.0) is None
    assert len(heap.rows) < 30 and heap.turned(500.0, 530.0) is None
    # More than a gyro runs off is something else turning: not believed.
    walls = CarWalls()
    t0, t1 = in_a_car(walls, 20.0, math.radians(1.0))
    assert walls.turned(t0, t1) is None


def test_the_heading_through_a_ride_is_put_right_by_the_car_walls():
    """Held still in the car the gyro reads otherwise than it did at a walk,
    and the heading it carries from the door to eight seconds out of the car
    runs off with it: 3° here. The car's walls say by how much."""
    for scans in (True, False):
        with a_node() as (m, dev):
            rng = np.random.default_rng(9)
            lobby = dev.world = room(rng, 60000)
            dev.at, dev.scans = (1.5, 2.6, 1.2), scans
            dev.restart()
            dev.first = dev.origin
            dev.go(20.0)
            dev.go(5.0, v=(0.5, 0.0))
            # Into the car, and round to face the door.
            dev.world, dev.gyro_off = a_car(rng, dev.at), math.radians(0.1)
            dev.go(6.0, turn=0.5)
            m._ride_started(dev.t)
            assert m.bridge and m.kills
            dev.go(4.0, lio=False)
            dev.restart(yaw0=1.0)
            dev.go(18.0)
            m._ride_ended(-9.0)
            dev.go(2.0)
            # Out on the floor below, built like the one above.
            dev.world, dev.gyro_off = lobby, 0.0
            dev.go(10.0, v=(0.3, 0.1))
            assert m.leaving is None and m.joins == 0 and m.gen == 0
            off = math.degrees((yaw_of(dev.shown()[4]) - dev.heading + math.pi) % (2 * math.pi) - math.pi)
            if scans:
                assert len(m.car.rows) > 250 and abs(off) < 0.4, off
            else:
                assert 2.6 < off < 3.4, off


def test_a_point_lio_restarted_in_mid_walk_goes_on_in_the_same_map():
    with a_node() as (m, dev):
        dev.go(20.0)                                    # the stack coming up, the device lying still
        dev.go(10.0, v=(1.0, 0.5))
        name, before = dev.shown()[0], len(m.pub_odom.msgs)
        assert close(dev.shown()[1:4], dev.at, 1e-6)
        # The memory guard kills it, and the wearer walks on, round a corner. Nothing for a
        # second; then the pose goes on as the wearer was going, turning with the gyro.
        dev.go(0.8, v=(1.0, 0.5), lio=False)
        assert len(m.pub_odom.msgs) == before and m.bridge is None
        dev.worst = 0.0
        dev.go(3.7, v=(1.0, 0.5), lio=False, turn=0.3)
        held = dev.shown()
        assert m.bridge and not m.kills and len(m.pub_odom.msgs) - before >= 34
        assert held[0] == name and held[5] > 134.0 and abs(held[3] - 1.2) < 1e-6
        assert dev.worst < 0.3 and math.dist(held[1:3], (10.0, 5.0)) > 3.5, (dev.worst, held)
        assert abs(yaw_of(held[4]) - dev.heading) < 0.01 and abs(dev.heading - 1.11) < 1e-6
        # The new instance has its own origin and its own idea of north. Same map, from where the pose had got to.
        dev.restart(yaw0=2.0)
        dev.go(0.5, v=(-0.6, 0.9))
        assert m.bridge is None and m.joins == 1 and m.gen == 0 and m.frame == name
        dev.go(12.0, v=(-0.6, 0.9))
        assert m.leaving is None and all(msg[0] == name for msg in m.pub_odom.msgs)
        assert dev.worst < 0.6 and abs(yaw_of(dev.shown()[4]) - 1.11) < 0.01, (dev.worst, dev.shown())
    # As it was before, and still is with MAP_KEEP_ON_RESTART=false: a new map, which MyView clears for.
    with a_node(keep=False) as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.0, 0.5))
        name = dev.shown()[0]
        dev.go(4.5, lio=False)
        dev.restart(yaw0=2.0)
        dev.go(1.0)
        assert m.gen == 1 and m.joins == 0 and dev.shown()[0] != name and close(dev.shown()[1:3], (0.0, 0.0), 0.01)


def test_a_new_instance_is_tied_level_on_a_wearer_whose_trunk_sways():
    """The held orientation is the last pose's, carried by the gyro from that
    pose's own time: read off the gyro a second later, when the hold begins,
    the sample of then was gone and the frame was tied some degrees off."""
    for silent in (1.3, 3.7):
        with a_node() as (m, dev):
            dev.go(20.0)
            dev.sway = 0.15                             # 0.94 rad/s as it passes upright
            dev.go(10.0, v=(1.0, 0.5))
            dev.go(silent, v=(1.0, 0.5), lio=False)
            assert m.bridge
            dev.restart(yaw0=2.0)
            dev.go(0.5, v=(1.0, 0.5))
            assert m.bridge is None and m.joins == 1
            x, y, z = map_frame.move_point((m.T[0], (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0)
            assert math.degrees(math.atan2(math.hypot(x, y), z)) < 0.5, (silent, x, y, z)
            # And the pose given out leans as the trunk does, not by what the tie got wrong.
            tilt = map_frame.move_point((dev.shown()[4], (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0)
            assert abs(math.degrees(math.asin(-tilt[1])) - math.degrees(dev.roll(dev.t - 0.05))) < 0.5, tilt


def tilt_of(q):
    """Degrees between what q makes of straight up and straight up."""
    x, y, z = move_point((q, (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0)
    return math.degrees(math.atan2(math.hypot(x, y), z))


def test_a_held_pose_that_point_lio_left_tipped_over_is_set_upright_before_the_tie():
    """In the field Point-LIO's pose ran away at 8 m/s; the pose held was one
    from when it was already going, 16° over, the new instance was tied to it
    as it stood, and 16° is more than the levelling afterwards believes."""
    for over, silent, upright in ((16.0, 5.0, True), (16.0, 2.5, False), (5.0, 5.0, False)):
        with a_node() as (m, dev):
            dev.go(20.0)
            dev.go(10.0, v=(1.0, 0.0))
            # Point-LIO tips over, the wearer walking on level as before; then it is gone.
            dev.lean = quat(math.radians(over), 0.0, 0.0)
            dev.go(2.0, v=(1.0, 0.0))
            assert abs(tilt_of(dev.shown()[4]) - over) < 0.1
            dev.go(silent, v=(1.0, 0.0), lio=False)
            assert m.bridge and abs(tilt_of(dev.shown()[4]) - over) < 0.1
            dev.lean = None
            dev.restart(yaw0=2.0)
            dev.go(0.5, v=(1.0, 0.0))
            assert m.bridge is None and m.joins == 1
            if upright:
                # Held long enough for the accelerometer to say, and beyond what the levelling would believe.
                assert tilt_of(m.T[0]) < 0.5 and tilt_of(dev.shown()[4]) < 0.5, (over, silent, tilt_of(m.T[0]))
                assert abs(yaw_of(dev.shown()[4]) - dev.heading) < 0.01
            else:
                # Too short to say, or little enough for the levelling: tied as it stood.
                assert abs(tilt_of(m.T[0]) - over) < 0.5, (over, silent, tilt_of(m.T[0]))
            if over < 10.0:
                dev.go(12.0, v=(1.0, 0.0))
                assert m.leaving is None and tilt_of(m.T[0]) < 0.5, tilt_of(m.T[0])
    # In a lift car as anywhere: a map left tipped over does not get through the next ride.
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.0, 0.0))
        dev.lean = quat(0.0, math.radians(16.0), 0.0)
        dev.go(3.0)
        m._ride_started(dev.t)
        assert m.bridge and m.bridge["ride"] and len(m.kills) == 1
        dev.go(4.5, lio=False)
        dev.lean = None
        dev.restart(yaw0=-0.7)
        dev.go(0.5)
        assert m.bridge is None and tilt_of(m.T[0]) < 0.5, tilt_of(m.T[0])


def test_continuous_level_node_recovers_only_in_the_same_walk():
    with a_node(keep_level=True) as (m, dev):
        dev.go(4.)
        stamp = m.raw_off[0]
        dev.go(.4, lio=False)
        assert m.up.pending
        last = m.up.pending[-1][0]
        msg = Odometry()
        msg.header.seq = dev.seq
        msg.header.stamp = rospy.Time.from_sec(stamp + .1)
        msg.pose.pose.position.z = dev.at[2]
        msg.pose.pose.orientation.w = 1.
        m.on_odom(msg)
        assert not m.up.pending and m.up.rows[-1][1] == last
        dev.go(.1, lio=False)
        assert m.up.pending
        m.ride_z0 = 0.
        msg.header.seq += 1
        msg.header.stamp = rospy.Time.from_sec(stamp + .2)
        m.on_odom(msg)
        assert not m.up.pending and m.up.rows[-1][1] < m.imu_t
        m.ride_z0 = None
        dev.go(.1, lio=False)
        assert m.up.pending
        m._imu_break(m.imu_t, "gap")
        assert m.up is None and m.raw_off is None


def test_odom_uses_one_gyro_sample_for_both_offsets_with_or_without_bias_learning():
    with a_node(keep_level=True) as (m, dev):
        at = m.gyro.at
        stamps = []

        def sample(t):
            stamps.append(t)
            return at(t)

        m.gyro.at = sample
        for outside in (False, True):
            m.reach = m.out_m + 1. if outside else 1.
            stamps.clear()
            dev.go(.1, turn=.5)
            t = dev.t - .05
            assert stamps == [t]
            assert (m.gyro.ref is not None) == outside
            assert m.raw_off[0] == t
            assert close(m.raw_off[1], q_mul(quat(0., 0., dev.heading), q_inv(at(t))))
            assert close(m.last["off"], q_mul(m.last["q"], q_inv(at(t))))


def test_the_node_keeps_the_map_level_as_it_goes_when_asked_to():
    """MAP_KEEP_LEVEL: Point-LIO's own frame leans 2°, and a level floor walked along sinks 3.5 cm a metre in it."""
    ends = {}
    for keep_level in (False, True):
        with a_node(keep_level=keep_level) as (m, dev):
            dev.go(20.0)
            dev.lean = quat(0.0, math.radians(-2.0), 0.0)
            dev.go(60.0, v=(1.0, 0.0))
            ends[keep_level] = (dev.shown()[3] - 1.2, tilt_of(m.T[0]))
    assert abs(ends[False][0]) > 1.8 and ends[False][1] < 1e-6, ends
    assert abs(ends[True][0]) < 0.5 and abs(ends[True][1] - 2.0) < 0.3, ends


def stairs(c, seconds, rise, t, z, v, poses=True, rest=9.84):
    """Feed a Climb so many seconds of a wearer going up at `rise` m/s, bobbing
    2 cm with every step: the accelerometer at 200 Hz, a pose every 0.1 s
    stamped 0.05 s behind. Returns (t, z, v) at the end."""
    kept = collections.deque(maxlen=20)
    for i in range(int(round(seconds * 200))):
        t += 0.005
        new = rise + 0.02 * 4 * math.pi * math.sin(4 * math.pi * (t - 100.0))
        c.add(t, rest + (new - v) / 0.005)
        v = new
        z += v * 0.005
        kept.append((t, z))
        if poses and i % 20 == 19 and len(kept) > 10:
            c.pose(*kept[-11])
    return t, z, v


def test_climb_uses_the_last_height_at_or_before_a_delayed_pose():
    for stamp in (1.125, 1.15):
        c = Climb()
        c.pose(1., 3.)
        c.rest = 9.81
        c.was.extend([(1.125, 3.2), (1.125, 3.), (1.175, 3.4)])
        c.pose(stamp, 3.)
        assert (c.z, c.v, c.rest, c.off_t) == (3., 0., 9.81, 1.)
        assert len(c.was) == 3


def test_climb_resets_instead_of_using_future_or_stale_heights():
    for stamp in (1.05, 1.5):
        c = Climb()
        c.pose(1., 3.)
        c.rest = 9.81
        c.was.extend([(1.1, 3.), (1.2, 3.1)])
        c.pose(stamp, 3.2)
        assert not c.was and (c.z, c.v, c.off_t) == (3.2, 0., stamp)


def test_the_accelerometer_says_how_far_the_stairs_went():
    c = Climb()
    t, z, v = stairs(c, 20.0, 0.0, 100.0, 1.2, 0.0)
    assert c.sure() and abs(c.rest - 9.84) < 0.01
    # A level floor: nothing to speak of, and less than is acted on.
    t, z1, v = stairs(c, 3.5, 0.0, t, z, v, poses=False)
    assert abs(c.since_pose() - (z1 - c.pose_z)) < 0.03 and abs(c.since_pose()) < Climb.LEAST_M / 3
    # Down a flight, Point-LIO gone half way; and gone on a landing, the next flight begun meanwhile.
    t, z, v = stairs(c, 8.0, -0.25, t, z1, v)
    assert c.sure()
    t, z2, v = stairs(c, 3.5, -0.25, t, z, v, poses=False)
    assert abs(c.since_pose() - (z2 - c.pose_z)) < 0.05 and c.since_pose() < -0.8, c.since_pose()
    t, z, v = stairs(c, 8.0, 0.0, t, z2, v)
    assert c.sure()
    t, z3, v = stairs(c, 3.5, -0.25, t, z, v, poses=False)
    assert abs(c.since_pose() - (z3 - c.pose_z)) < 0.05 and c.since_pose() < -0.8, c.since_pose()
    # The frame moved under it (levelled, laid on a floor, a ride seen late): not gone by until it has caught up.
    t, z, v = stairs(c, 1.0, 0.0, t, z3 + 0.3, v)
    assert not c.sure()
    t, z, v = stairs(c, 6.0, 0.0, t, z, v)
    assert c.sure()


def test_the_held_pose_goes_down_the_stairs_with_the_wearer():
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.0, 0.0))
        dev.go(6.0, v=(0.5, 0.0), rise=-0.25)
        assert abs(dev.shown()[3] - dev.at[2]) < 1e-6 and dev.at[2] < 0.0
        name = dev.shown()[0]
        dev.go(3.7, v=(0.5, 0.0), rise=-0.25, lio=False)    # Point-LIO gone, half way down the flight
        assert m.bridge and m.bridge["climbing"] and abs(dev.shown()[3] - dev.at[2]) < 0.1, (dev.shown(), dev.at)
        dev.restart(yaw0=2.0)
        dev.go(0.5, v=(0.5, 0.0), rise=-0.25)
        assert m.bridge is None and m.joins == 1 and dev.shown()[0] == name
        assert abs(dev.shown()[3] - dev.at[2]) < 0.1, (dev.shown(), dev.at)
        dev.go(10.0, v=(0.5, 0.0))
        assert abs(dev.shown()[3] - dev.at[2]) < 0.1, (dev.shown(), dev.at)
    # On a level floor the height is left as it was, to the millimetre, whatever the accelerometer made of the steps.
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.0, 0.0))
        dev.go(3.7, v=(1.0, 0.0), lio=False)
        assert m.bridge and m.bridge["climb"] and not m.bridge["climbing"] and abs(dev.shown()[3] - 1.2) < 1e-6


def test_the_held_pose_stops_when_the_wearer_does():
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.2, 0.0))
        dev.go(5.0, lio=False)                          # stopped dead as Point-LIO went
        assert m.bridge and dev.shown()[1] - 12.0 < 1.0, dev.shown()
        was = dev.shown()[1]
        dev.go(3.0, lio=False)
        assert dev.shown()[1] - was < 0.05
    # Not walking to begin with: held where it was.
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.2, 0.0))
        dev.go(3.0)
        dev.go(5.0, v=(1.0, 0.0), lio=False)
        assert m.bridge and close(dev.shown()[1:4], (12.0, 0.0, 1.2), 1e-6), dev.shown()


def test_runaway_window_keeps_strict_speed_and_duration_limits():
    with a_node() as (m, dev):
        p = Odometry().pose.pose.position
        p.x = p.y = p.z = 0.
        assert m._ran_away(0., p) is None and m.raw_speed == 0.
        p.z = 0.5 * map_frame.MAX_SPEED
        assert m._ran_away(0.5, p) is None and m.fast_t == 0.5
        # Alternate endpoints so each half-second displacement is exact.
        for i in range(2, 6):
            p.z = (i % 2) * 0.5 * map_frame.MAX_SPEED
            assert m._ran_away(i * 0.5, p) is None
            assert m.raw_speed == map_frame.MAX_SPEED and m.fast_t == 0.5
        p.z = 0.
        assert m._ran_away(3., p) == map_frame.MAX_SPEED
        p.y = 0.5 * map_frame.SLOW_RUN * map_frame.MAX_SPEED
        assert m._ran_away(3.5, p) is None and m.fast_t is None
        p.x = map_frame.MAX_SPEED
        assert m._ran_away(4., p) == 2 * map_frame.MAX_SPEED
        assert m._ran_away(5., p) is None and m.raw_speed == 0.


def test_a_pose_that_runs_away_is_not_passed_on():
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.0, 0.0))
        name = dev.shown()[0]
        # Smoke: nothing for the lidar to hold on to, and the pose leaves. The wearer walks on.
        far = [10.0, 0.0, 1.2]
        dev.worst = 0.0
        for i in range(25):
            far[0] += 40.0 * (i + 1)
            dev.go(0.1, v=(1.0, 0.0), pose=tuple(far))
        assert m.kills and len(m.kills) == 1 and m.bridge and m.bridge["killed"] is not None
        assert dev.worst < 0.3, dev.worst
        # Nor is what it saw from out there.
        sent = len(m.pub_cloud.msgs)
        m.raw_xy = (0.0, 0.0)
        m.on_cloud(xyz_cloud(rospy.Header(), np.array([[900.0, 3.0, 1.0]] * 50, np.float32)))
        assert len(m.pub_cloud.msgs) == sent
        # It would not die at the first asking: asked again, once. The wearer has stopped to see what is up.
        for i in range(60):
            far[0] += 1000.0
            dev.go(0.1, pose=tuple(far))
        assert len(m.kills) == 2 and dev.worst < 1.0, dev.worst
        dev.go(3.0, lio=False)
        dev.restart(yaw0=-1.0)
        dev.go(10.0, v=(0.0, 1.0))
        assert m.gen == 0 and m.joins == 1 and len(m.kills) == 2 and dev.shown()[0] == name
        assert dev.worst < 1.0 and abs(dev.shown()[2] - 9.6) < 0.02, (dev.worst, dev.shown())   # its first poses are let go


def says(dev, xyz, stamp=None, q=(0.0, 0.0, 0.0, 1.0)):
    """Point-LIO says this, whatever the device does."""
    msg = Odometry()
    msg.header.seq, msg.header.stamp = dev.seq, rospy.Time.from_sec(dev.t - 0.05 if stamp is None else stamp)
    msg.child_frame_id = "body"
    p, o = msg.pose.pose.position, msg.pose.pose.orientation
    p.x, p.y, p.z = xyz
    o.x, o.y, o.z, o.w = q
    dev.seq += 1
    dev.m.on_odom(msg)


def test_duplicate_or_delayed_poses_cannot_hide_a_stall():
    with a_node() as (m, dev):
        dev.go(2)
        stamp, mono, count = m.raw_trail[-1][0], m.raw_mono, len(m.pub_odom.msgs)
        for i in range(14):
            dev.clock.t += 0.1
            says(dev, (20, 10, 5), stamp=stamp - (i%2)*0.1)
            m.tick()
        assert m.raw_mono == mono and m.bridge and not m.kills
        assert all(close(p[1:4], dev.at) for p in m.pub_odom.msgs[count:])


def test_pose_guard_keeps_range_and_stamp_boundaries_and_rejects_overflow():
    with a_node() as (m, dev):
        p = Odometry().pose.pose.position
        q = (0., 0., 0., 1.)
        m.raw_trail.append((10., 0., 0., 0.))
        limit = map_frame.MAX_RANGE
        p.x, p.y, p.z = -limit, limit, 0.
        stamp = 10. - map_frame.STAMP_BACK_S
        assert m._no_pose(stamp, p, q) is None
        assert m._no_pose(stamp - .01, p, q).startswith("is stamped")
        p.x, p.z = limit + 1., -limit - 2.
        assert m._no_pose(stamp, p, q) == "is %.3g m from where its map began" % (limit + 2.)
        assert m._no_pose(stamp, p, (1e154, 1e154, 0., 0.)) == "has an orientation that is none"
        assert m._no_pose(stamp, p, (1e154, 1e154, math.inf, 0.)) == "is not a number"


def test_what_is_no_pose_at_all_is_not_passed_on():
    # As it came lying on a desk: one pose stamped 0.1 s and 15755 km off, then poses 1e17 m off
    # stamped as they should be. Here the wearer is walking.
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.0, 0.0))
        name, sent, dev.worst = dev.shown()[0], len(m.pub_odom.msgs), 0.0
        says(dev, (15755051.474, -383626.263, 10581183.042), stamp=0.1, q=(0.682, -0.237, 0.345, 0.599))
        assert len(m.pub_odom.msgs) == sent and len(m.kills) == 1
        assert m.bridge and close((m.bridge["x"], m.bridge["y"], m.bridge["z"]), dev.at, 1e-6), m.bridge
        dev.go(1.0, v=(1.0, 0.0), pose=(-4.626e16, -7.113e16, 1.151e17))     # until it has gone
        dev.go(3.0, v=(1.0, 0.0), lio=False)
        dev.restart(yaw0=0.5)
        dev.go(10.0, v=(1.0, 0.0))
        assert m.gen == 0 and m.joins == 1 and len(m.kills) == 1 and dev.shown()[0] == name
        assert dev.worst < 1.0 and close(dev.shown()[1:4], dev.at, 1.0), (dev.worst, dev.shown(), dev.at)
        assert all(abs(c) < 100.0 for sent in m.pub_odom.msgs for c in sent[1:4])
    # Not a number, no rotation, or stamped before the pose before it: none is a pose.
    for no_pose in (dict(xyz=(float("nan"), 0.0, 1.2)), dict(xyz=(10.0, 0.0, 1.2), q=(0.0, 0.0, 0.0, 0.0)),
                    dict(xyz=(10.0, 0.0, 1.2), q=(1e154, 1e154, 0.0, 0.0)),
                    dict(xyz=(10.0, 0.0, 1.2), q=(0.0, 0.0, float("inf"), 1.0)), dict(xyz=(10.0, 0.0, 1.2), stamp=0.1)):
        with a_node() as (m, dev):
            dev.go(20.0)
            dev.go(10.0, v=(1.0, 0.0))
            sent = len(m.pub_odom.msgs)
            says(dev, **no_pose)
            assert len(m.pub_odom.msgs) == sent and len(m.kills) == 1 and m.bridge, no_pose
            assert close((m.bridge["x"], m.bridge["y"], m.bridge["z"]), (10.0, 0.0, 1.2), 1e-6), m.bridge
    # A stamp a little before the last is only two scans out of order.
    with a_node() as (m, dev):
        dev.go(20.0)
        says(dev, (0.0, 0.0, 1.2), stamp=dev.t - 0.3)
        dev.go(1.0)
        assert not m.kills and m.bridge is None
    # The first thing a new instance says, and the last of one held for a pause.
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(5.0, v=(1.0, 0.0))
        m._restart_for(m._hold(dev.clock.t, "tried here", False), dev.clock.t)
        dev.go(3.0, v=(1.0, 0.0), lio=False)
        dev.restart()
        says(dev, (3e9, 0.0, 0.0))
        dev.go(10.0, v=(1.0, 0.0))
        assert m.joins == 1 and len(m.kills) == 1 and dev.worst < 1.0, (m.joins, m.kills, dev.worst)
        dev.go(2.0, v=(1.0, 0.0), lio=False)            # the board busy with something else
        assert m.bridge and m.bridge["killed"] is None
        says(dev, (3e9, 0.0, 0.0))
        assert len(m.kills) == 2 and m.bridge["killed"] is not None
        dev.go(3.0, v=(1.0, 0.0), lio=False)
        dev.restart()
        dev.go(10.0, v=(1.0, 0.0))
        assert m.joins == 2 and len(m.kills) == 2 and m.gen == 0 and dev.worst < 1.5, (m.joins, m.kills, dev.worst)
    # With nothing to go on from it is only not passed on.
    with a_node() as (m, dev):
        says(dev, (3e9, 0.0, 0.0))
        says(dev, (float("nan"), 0.0, 0.0))
        assert not m.pub_odom.msgs and not m.kills and m.last is None
        dev.go(5.0)
        assert close(dev.shown()[1:4], dev.at, 1e-6)


def test_point_lio_putting_itself_right_by_a_metre_is_not_running_away():
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(5.0, v=(1.0, 0.0))
        # Out of a lift car, the doors open: its pose steps 1.2 m sideways between two scans, and it walks on.
        dev.origin = (dev.origin[0], dev.origin[1] - 1.2, dev.origin[2])
        dev.go(5.0, v=(1.0, 0.0))
        assert not m.kills and m.bridge is None and m.gen == 0
        assert close(dev.shown()[1:4], (10.0, 1.2, 1.2), 1e-6), dev.shown()
        # Leaving at 6 m/s and no faster, it is given two seconds; then the pose is back where
        # it was before that, and goes on at the wearer's walk.
        far = list(dev.raw([dev.at])[0])
        for i in range(19):
            far[0] += 0.6
            dev.go(0.1, v=(1.0, 0.0), pose=tuple(far))
        assert not m.kills and dev.shown()[1] > 20.0
        for i in range(8):
            far[0] += 0.6
            dev.go(0.1, v=(1.0, 0.0), pose=tuple(far))
        assert len(m.kills) == 1 and m.bridge and abs(dev.shown()[1] - dev.at[0]) < 0.8, (dev.shown(), dev.at)
        assert abs(dev.shown()[2] - 1.2) < 0.01
    # Leaving slowly, as one started in mid-walk did: 1.5 m/s² on top of the wearer's walk. By the time
    # it is no walker's speed it is metres out; the pose goes back to before it began to gain.
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(10.0, v=(1.0, 0.0))
        far, v = list(dev.raw([dev.at])[0]), 1.0
        while not m.kills:
            v += 0.15
            far[0] += v * 0.1
            dev.go(0.1, v=(1.0, 0.0), pose=tuple(far))
        assert 5.0 < v < 10.0 and far[0] - dev.at[0] > 8.0, (v, far, dev.at)
        assert m.bridge and abs(dev.shown()[1] - dev.at[0]) < 0.6, (dev.shown(), dev.at)
        assert abs(math.hypot(*m.bridge["v"]) - 1.0) < 0.15, m.bridge["v"]


def test_a_point_lio_that_only_paused_is_gone_on_with_and_one_long_silent_is_not():
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(5.0, v=(1.0, 0.0))
        dev.go(2.0, v=(1.0, 0.0), lio=False)            # the board busy with something else
        assert m.bridge and close(dev.shown()[1:4], dev.at, 0.2), dev.shown()
        dev.go(1.0, v=(1.0, 0.0))
        assert m.bridge is None and not m.kills and m.joins == 0 and m.T == IDENTITY
        assert close(dev.shown()[1:4], (8.0, 0.0, 1.2), 1e-6)
        # Five seconds without a scan: where it has got to it cannot know. A new one, from where the pose is held.
        dev.go(5.0, v=(1.0, 0.0), lio=False)
        dev.go(1.0, v=(1.0, 0.0))
        assert len(m.kills) == 1 and close(dev.shown()[1:4], dev.at, 0.2), dev.shown()
        dev.go(3.0, lio=False)
        dev.restart()
        dev.go(1.0, v=(1.0, 0.0))
        assert m.joins == 1 and m.gen == 0 and close(dev.shown()[1:4], dev.at, 1.0), (dev.shown(), dev.at)
        # One that says nothing at all is restarted unasked, but not before another's restart of it could be over.
        dev.go(STUCK_S - 0.5, lio=False)
        assert len(m.kills) == 1
        dev.go(1.0, lio=False)
        assert len(m.kills) == 2
        dev.go(30.0, lio=False)
        assert len(m.kills) == 2


def test_the_map_is_kept_however_long_point_lio_is_away():
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(5.0, v=(1.0, 0.0))
        name = dev.shown()[0]
        # The lidar's cable: no scans, and no IMU either, so nothing to walk the pose on by. It is
        # held where it was for a while, and then nothing is said.
        dev.go(BRIDGE_MAX_S + 1.5, lio=False, imu=False)
        said = len(m.pub_odom.msgs)
        dev.go(60.0, lio=False, imu=False)
        assert len(m.pub_odom.msgs) == said and m.bridge and m.bridge["silent"] and not m.lost
        # Plugged in again.
        dev.restart(yaw0=0.3)
        dev.go(1.0)
        assert m.gen == 0 and m.joins == 1 and dev.shown()[0] == name
        assert close(dev.shown()[1:4], (5.0, 0.0, 1.2), 0.01), dev.shown()


def test_with_the_imu_away_too_only_the_heading_is_tied():
    # Held level and facing 2.1; the new instance has the device rolled 25° and facing 0.3.
    held, held_q = (12.0, -3.0, 9.4), quat(0.0, 0.0, 2.1)
    new, new_q = (0.5, 0.2, 0.1), quat(math.radians(25), 0.0, 0.3)
    T = tie_heading(held, held_q, new, new_q)
    assert close(move_point(T, *new), held)
    # Up in the new instance is up in the map, which tie_frames would have tipped by those 25°.
    assert close(move_point((T[0], (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
    assert abs(move_point((tie_frames(held, held_q, new, new_q)[0], (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0)[2] - 1.0) > 0.05
    assert abs(yaw_of(q_mul(T[0], new_q)) - 2.1) < 0.05


def test_asked_to_start_again_it_is_a_new_map():
    with a_node() as (m, dev):
        dev.go(20.0)
        dev.go(5.0, v=(1.0, 0.0))
        name = dev.shown()[0]
        dev.go(4.0, lio=False)
        dev.restart(yaw0=1.0)
        dev.go(2.0, v=(1.0, 0.0))
        assert m.T != IDENTITY and m.leaving
        m.on_recalibrate(Bool(data=False))
        assert m.gen == 0
        m.on_recalibrate(Bool(data=True))               # the entrypoint, when the stack is up
        assert m.gen == 1 and m.T == IDENTITY and m.last is None and m.leaving is None and not m.floors
        dev.go(1.0, v=(1.0, 0.0))
        raw = dev.raw([dev.at])[0]
        assert dev.shown()[0] != name and close(dev.shown()[1:4], raw, 1e-6) and m.bridge is None


def test_a_map_begun_on_a_wearer_walking_is_levelled_once_and_its_scans_kept_until_then():
    # The board switched on in the hand, out of doors, the wearer walking: Point-LIO took half a
    # second of his strides for straight down, and its map lay 2.5° off for the 150 m to the lift.
    rng = np.random.default_rng(31)
    lean = q_turn((math.radians(2.0), math.radians(-1.5), 0.0))

    def begun(walking, lean, asked=True):
        with a_node(level_new=asked) as (m, dev):
            dev.world, dev.lean, dev.at = room(rng, 60000), lean, (1.0, 1.0, 1.2)
            v = (0.4, 0.05) if walking else (0.0, 0.0)
            dev.go(1.0, v=v, lio=False)                  # the IMU is heard before Point-LIO is
            dev.restart()
            dev.go(9.5, v=v)
            early = (asked and m.fresh is not None, len(m.pub_cloud.msgs), m.T == IDENTITY)
            dev.go(1.0, v=v)
            assert m.fresh is None
            sent = len(m.pub_cloud.msgs)
            dev.go(8.0, v=(0.4, 0.05))
            return m, dev, early, sent

    # In the map as Point-LIO has it a level floor climbs or sinks; levelled, it is at the height it began at.
    m, dev, early, sent = begun(True, lean)
    assert early == (True, 0, True) and sent >= 1, (early, sent)
    assert abs(dev.raw([dev.at])[0][2]) > 0.15 and abs(dev.shown()[3]) < 0.04, (dev.raw([dev.at])[0], dev.shown())
    assert close(move_point(m.T, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 5e-3)       # about where it began
    # What was kept back is drawn level too, and all of it: the floor seen in the first seconds lies flat.
    first = cloud_xyz(m.pub_cloud.msgs[0])
    low = float(first[:, 2].min())                 # 1.2 m under the device; tilted, 0.3 m lower at the far end
    assert len(first) > 5000 and -1.27 < low < -1.13, (len(first), low)
    assert m.floors and len(m.floors[0].cells) > 300
    # Begun level on a walker, or the device lying still: nothing is turned, and lying still nothing is kept back.
    m, dev, early, sent = begun(True, None)
    assert early == (True, 0, True) and sent >= 1 and close(m.T[0], IDENTITY[0], 3e-3), m.T
    m, dev, early, sent = begun(False, None)
    assert early[1] >= 90 and m.T == IDENTITY
    # Lying still but its map off level all the same (the IMU away as Point-LIO started): levelled, nothing kept.
    m, dev, early, sent = begun(False, lean)
    assert early[1] >= 90 and abs(dev.shown()[3]) < 0.04, dev.shown()
    # Not asked for (MAP_LEVEL_NEW), the map is as Point-LIO has it, and drawn from its first scan.
    m, dev, early, sent = begun(True, lean, asked=False)
    assert early[1] >= 90 and m.T == IDENTITY and abs(dev.shown()[3] - dev.raw([dev.at])[0][2]) < 1e-6
    # A ride in those seconds, or a Point-LIO come up again: that one is levelled where it is tied on.
    with a_node(level_new=True) as (m, dev):
        dev.lean = lean
        dev.go(1.0, v=(0.4, 0.05), lio=False)
        dev.restart()
        dev.go(5.0, v=(0.4, 0.05))
        assert m.fresh and m.fresh["clouds"] is not None
        dev.go(4.0, v=(0.4, 0.05), lio=False)
        dev.restart()
        dev.go(1.0, v=(0.4, 0.05))
        assert m.leaving and m.fresh is None
    # And a new map begins it again.
    with a_node(level_new=True) as (m, dev):
        dev.go(20.0)
        assert m.fresh is None and not m.fresh_due
        m.on_recalibrate(Bool(data=True))
        assert m.fresh_due
        dev.lean = lean
        dev.restart()
        dev.go(11.0, v=(0.4, 0.05))
        dev.go(8.0, v=(0.4, 0.05))
        assert abs(dev.shown()[3]) < 0.04 and abs(dev.raw([dev.at])[0][2]) > 0.15


def in_the_lobby(m, dev, rng):
    """Walked into the lobby of room(), Point-LIO killed there, the wearer
    turning off while it is away: the pose walked straight on is 1.7 m out."""
    dev.world = room(rng, 60000)
    dev.at = (1.5, 2.6, 1.2)
    dev.restart()                                   # the first instance: its origin where the device lies
    dev.first = dev.origin
    dev.go(20.0)
    dev.go(5.0, v=(0.5, 0.0))
    assert m.floors and len(m.floors[0].cells) > 300, len(m.floors[0].cells)
    dev.go(4.0, v=(0.2, 0.3), lio=False)


def test_the_walls_drawn_before_put_right_what_the_walking_on_got_wrong():
    with a_node() as (m, dev):
        in_the_lobby(m, dev, np.random.default_rng(9))
        sent = len(m.pub_cloud.msgs)
        dev.restart(yaw0=0.4)
        dev.go(0.5, v=(-0.2, 0.1))
        assert m.joins == 1 and 1.4 < math.dist(dev.shown()[1:3], dev.off()[:2]) < 2.0, (dev.off(), dev.shown())
        # Eight seconds on the walls seen since are laid on those drawn before.
        dev.go(4.0, v=(-0.2, 0.1))
        assert len(m.pub_cloud.msgs) == sent and m.leaving
        dev.go(5.0, v=(-0.2, 0.1))
        assert m.leaving is None and m.refit is None
        assert math.dist(dev.shown()[1:4], dev.off()) < 0.2, (dev.off(), dev.shown())
        # What was held back is out, where the walls are.
        assert len(m.pub_cloud.msgs) > sent
        got = cloud_xyz(m.pub_cloud.msgs[sent]) + dev.first
        walls = got[(got[:, 2] > 0.5) & (got[:, 2] < 2.3)]
        assert len(walls) > 2000
        truth = set(wall_cells((dev.world).astype(np.float32), 0.0).tolist())
        near = truth | {k + d for k in truth for d in (1, -1, 1 << 32, -(1 << 32))}
        on = np.isin(wall_cells(walls.astype(np.float32), 0.0), np.fromiter(near, np.int64, len(near))).mean()
        assert on > 0.9, on
        assert m.gen == 0


def test_walls_that_do_not_fit_at_first_are_tried_again_with_what_is_seen_next():
    with a_node() as (m, dev):
        in_the_lobby(m, dev, np.random.default_rng(11))
        dev.restart(yaw0=-0.7)
        # For its first seconds the new instance sees a place that is not the one drawn: smoke, a door shut on it.
        real, dev.world = dev.world, room(np.random.default_rng(5), 30000)[:, [1, 0, 2]] * (1.7, 0.6, 1.0) + (3.0, 1.0, 0.0)
        for _ in range(EXIT_POSES + 10):
            if m.leaving is not None or m.bridge:
                dev.go(0.1, v=(-0.2, 0.1))
        assert m.leaving is None and m.refit and m.refit["join"] == JOIN_SHIFT_M
        assert 1.4 < math.dist(dev.shown()[1:3], dev.off()[:2]) < 2.0, (dev.off(), dev.shown())   # left as tied
        sent = len(m.pub_cloud.msgs)
        dev.world = real
        dev.go(11.0, v=(-0.1, -0.2))
        assert m.refit is None and len(m.pub_cloud.msgs) > sent
        assert math.dist(dev.shown()[1:4], dev.off()) < 0.25 and m.gen == 0, (dev.off(), dev.shown())


def test_a_point_lio_back_as_the_wearer_steps_into_a_lift_is_settled_once_out_of_it():
    with a_node() as (m, dev):
        in_the_lobby(m, dev, np.random.default_rng(9))
        dev.restart(yaw0=0.4)
        dev.go(3.0, v=(-0.2, 0.1))
        assert m.joins == 1 and m.leaving and 0 < m.leaving["poses"] < EXIT_POSES
        # The doors shut: four walls 0.8 m off, and nothing else, for as long as the ride takes.
        rng = np.random.default_rng(3)
        side = np.column_stack([rng.uniform(-0.8, 0.8, 4000), np.full(4000, 0.8), rng.uniform(0.0, 2.3, 4000)])
        car = np.concatenate([side * (1, 1, 1), side * (1, -1, 1), side[:, [1, 0, 2]], side[:, [1, 0, 2]] * (-1, 1, 1)])
        dev.world = car + (dev.at[0], dev.at[1], 0.0)
        counted, T, sent = m.leaving["poses"], m.T, len(m.pub_cloud.msgs)
        dev.go(12.0)
        assert m.leaving and m.leaving["poses"] <= counted + 1 and m.T == T and len(m.pub_cloud.msgs) == sent
        # It was a ride, as is known when the car stops. What was seen until then is of the floor that was left.
        m._rode_unseen(-3.3)
        assert m.leaving and not m.leaving["clouds"] and m.arriving is None
        # Out on a floor never seen: nothing to fit, the frame goes on as it was tied.
        dev.world = room(np.random.default_rng(5), 30000)[:, [1, 0, 2]] * (1.7, 0.6, 1.0) + (3.0, 1.0, 0.0)
        dev.go(10.0, v=(0.2, 0.0))
        assert m.leaving is None and m.refit is None and m.gen == 0 and len(m.pub_cloud.msgs) > sent
        assert 1.4 < math.dist(dev.shown()[1:3], dev.off()[:2]) < 2.0, (dev.off(), dev.shown())
        assert abs(dev.shown()[3] - (dev.off()[2] - 3.3)) < 0.05, dev.shown()
        assert len(m.floors) == 2


def behind_glass(dev, seconds, rise, part, since, x=0.0):
    """In a lift car with glass walls for so long, going up at `rise` m/s:
    the running Point-LIO has `part` of the height gained since the device
    was at `since` (its truth and what Point-LIO said there), and is x m out
    in plan."""
    for _ in range(int(round(seconds * 10))):
        at = dev.raw([dev.at], leaning=False)[0]
        dev.go(0.1, rise=rise, pose=(at[0] + x, at[1], since[1] + part * (dev.at[2] - since[0])))


def up_behind_glass(m, dev, rng, lean=None):
    """Out of the lobby into a lift car with glass walls and up in it at 1 m/s,
    until the ride is known and the Point-LIO started for it has come up and
    left. lean: how Point-LIO's pose tips over as the shaft goes by. Returns
    where the device stands, in the map."""
    dev.world = room(rng, 60000)
    dev.at = (1.5, 2.6, 1.2)
    dev.restart()
    dev.first = dev.origin
    dev.go(20.0)
    dev.go(5.0, v=(0.5, 0.0))
    dev.world = a_car(rng, dev.at, half=1.3)
    dev.go(6.0)
    here, since = dev.off(), (dev.at[2], dev.raw([dev.at])[0][2])
    m.stop = [here[0] + 6.0, here[1], -0.2]   # a ride ended over there, and Point-LIO's height has crept 0.2 m since
    m.landings = [m.stop]
    # The car sets off. For five seconds it is anything: stairs, by what Point-LIO's height does.
    dev.lean, dev.bent_at = lean, dev.at
    behind_glass(dev, 3.5, 1.0, 0.57, since)
    assert not m.bridge and not m.kills and m.stop is None and 1.1 < dev.shown()[3] < 1.6, (m.stop, dev.shown())
    behind_glass(dev, 1.5, 1.0, 0.57, since)
    # A ride: Point-LIO is 1 m behind the accelerometer and the wearer stands still. Counted from the
    # height before the push, on the floor the last ride ended on after all, and from where the push ended.
    assert m.bridge and m.bridge["glass"] and len(m.kills) == 1 and m.ride_z0 == -0.2, (m.bridge, m.ride_z0)
    assert len(m.landings) == 1 and m.stop is m.landings[0] and abs(m.det.seen - 1.5) < 0.2, (m.landings, m.det.seen)
    assert all(abs(f.level) < 0.3 for f in m.floors), [f.level for f in m.floors]
    dev.go(4.0, rise=1.0, lio=False)
    assert abs(dev.shown()[3] - (dev.off()[2] - 0.2)) < 0.5, (dev.shown(), dev.off())   # a third of a second behind
    # The next instance comes up in the car, sees the shaft go by like the last and leaves. Not heard.
    dev.restart(yaw0=1.0)
    behind_glass(dev, 2.0, 1.0, 0.5, (dev.at[2], 0.0))
    for k in range(20):
        behind_glass(dev, 0.1, 1.0, 0.5, (dev.at[2], 0.0), x=0.05 * k * k)
    assert m.bridge and m.det.riding and len(m.kills) == 1 and m.gen == 0
    assert close(dev.shown()[1:3], here[:2], 0.05) and abs(dev.shown()[3] - (dev.off()[2] - 0.2)) < 0.5, dev.shown()
    return here


def test_a_ride_in_a_car_the_lidar_sees_out_of_is_the_accelerometers_from_start_to_stop():
    """A sightseeing lift, recorded: 13 m up at 1.06 m/s. Behind the glass
    the lidar saw the shaft go by, Point-LIO's height went up with the car
    but only 0.57 of the way, the push was "Point-LIO saw the height change",
    and nine seconds on Point-LIO ran away at 11 m/s. The walk ended 7.5 m
    under the floor it began on and 13.5 m to the side. The first version of
    this let the instance started for the ride speak as in any car: it came
    up seeing the shaft go by as well, was 3.5 m out in plan within 5 s (the
    ride "dropped, walked away", the height back where it began) and gone at
    10 m/s a second later."""
    with a_node() as (m, dev):
        rng = np.random.default_rng(9)
        here = up_behind_glass(m, dev, rng)
        lobby = room(np.random.default_rng(9), 60000)
        # A tall building: held for as long as the car goes, and no word of Point-LIO being away.
        behind_glass(dev, BRIDGE_MAX_S, 1.0, 0.5, (dev.at[2], 0.0), x=20.0)
        assert m.bridge and not m.bridge["silent"] and dev.shown()[5] > dev.t - 0.2 and len(m.kills) == 1
        # It slows: a Point-LIO is asked for, to come up where nothing moves. The one there talks on until it goes.
        behind_glass(dev, 1.0, 0.0, 0.5, (dev.at[2], 0.0), x=20.0)
        assert m.det.riding and len(m.kills) == 2 and m.bridge["slowing"], m.kills
        behind_glass(dev, 2.0, 0.0, 0.5, (dev.at[2], 0.0), x=20.0)
        assert not m.det.riding and m.ride_z0 is None and len(m.kills) == 2 and m.bridge, m.kills
        up = dev.off()[2]
        assert up > 30 and abs(dev.shown()[3] - (up - 0.2)) < 0.4, (dev.shown(), up)
        dev.go(1.2, lio=False)
        assert m.bridge and close(dev.shown()[1:3], here[:2], 0.05)
        # That one is gone on from, tied where the pose has been held.
        dev.restart(yaw0=2.0)
        dev.go(3.0)
        assert m.bridge is None and m.leaving and m.leaving["car"] and m.joins == 0 and m.gen == 0 and len(m.kills) == 2
        assert m.leaving["shift"] == JOIN_SHIFT_M   # the wearer may have left the car before it spoke
        assert close(dev.shown()[1:3], here[:2], 0.05) and abs(dev.shown()[3] - (up - 0.2)) < 0.4, dev.shown()
        # Out on the floor up there, and the detector is fed again.
        dev.world = lobby
        dev.go(10.0, v=(-0.3, 0.1))
        assert m.leaving is None and math.dist(dev.shown()[1:3], dev.off()[:2]) < 0.3, (dev.shown(), dev.off())
        assert m.det._poses[-1][0] > dev.t - 0.3 and m.det._scans[-1][0] > dev.t - 0.3
        assert len(m.floors) == 2 and abs(m.floors[1].level - (up - 0.2)) < 0.5, [f.level for f in m.floors]


def test_a_point_lio_up_before_the_car_behind_glass_has_stopped_is_not_the_one_gone_on_from():
    # The car slows for longer than Point-LIO takes to come up (it creeps the last of the way): that
    # instance has seen the shaft go by too. Another is started when the car stands.
    with a_node() as (m, dev):
        here = up_behind_glass(m, dev, np.random.default_rng(9))
        behind_glass(dev, 1.0, 0.3, 0.5, (dev.at[2], 0.0), x=20.0)
        assert m.det.riding and len(m.kills) == 2 and m.bridge["slowing"], m.kills
        dev.go(1.0, rise=0.3, lio=False)
        dev.restart(yaw0=0.7)
        behind_glass(dev, 2.0, 0.3, 0.5, (dev.at[2], 0.0), x=1.0)
        assert m.det.riding and m.bridge and m.bridge["fresh"] and len(m.kills) == 2
        behind_glass(dev, 3.0, 0.0, 0.5, (dev.at[2], 0.0), x=1.0)
        assert not m.det.riding and m.bridge and not m.bridge["fresh"] and len(m.kills) == 3, m.kills
        dev.go(1.0, lio=False)
        dev.restart(yaw0=2.0)
        dev.go(3.0)
        assert m.bridge is None and m.leaving and m.gen == 0 and len(m.kills) == 3
        assert close(dev.shown()[1:3], here[:2], 0.05) and abs(dev.shown()[3] - (dev.off()[2] - 0.2)) < 0.4, dev.shown()


def test_a_point_lio_up_as_the_car_behind_glass_comes_to_rest_is_the_one_gone_on_from():
    # Replayed: the car slowed for 2.0 s and the Point-LIO asked for as it began to was up in 1.9, the car
    # standing and the stop not yet told. Started over for that, the next spoke 2.1 s after the stop, the
    # wearer a metre out of the car by then.
    with a_node() as (m, dev):
        here = up_behind_glass(m, dev, np.random.default_rng(9))
        behind_glass(dev, 1.0, 0.0, 0.5, (dev.at[2], 0.0), x=20.0)
        assert m.det.riding and len(m.kills) == 2 and m.bridge["slowing"] and not m.det.standing, m.kills
        for _ in range(20):
            if not m.det.standing:
                dev.go(0.1, lio=False)
        assert m.det.riding and m.det.standing
        dev.restart(yaw0=0.7)
        dev.go(0.1)
        assert m.det.riding and m.bridge and m.bridge["fresh"] and m.bridge["stood"]   # heard, and not yet believed
        assert close(dev.shown()[1:3], here[:2], 0.05)
        dev.go(3.0)
        assert not m.det.riding and m.bridge is None and m.leaving and m.leaving["car"] and len(m.kills) == 2
        assert m.gen == 0 and m.joins == 0
        assert close(dev.shown()[1:3], here[:2], 0.05) and abs(dev.shown()[3] - (dev.off()[2] - 0.2)) < 0.4, dev.shown()


def test_a_floor_come_back_to_behind_glass_is_looked_for_as_far_as_the_wearer_may_have_walked():
    # Recorded: the pose stood in the glass car until the next Point-LIO spoke, 4 s after the stop, the wearer
    # out of the car by then. Looked for within 1.5 m, the floor's walls were "found" at the edge of that
    # (-1.50, -1.50 m, 75%), and the walk ended 3.6 m off.
    rng = np.random.default_rng(6)
    floor = Floor(0.0)
    floor.add(room(rng).astype(np.float32), 1.2)
    _, off, _, was = seen_again(rng, math.radians(2.0), np.array([1.9, -1.7, 0.0]))
    for shift, right in ((FLOOR_SHIFT_M, False), (JOIN_SHIFT_M, True)):
        m = MapFrame.__new__(MapFrame)
        m.tunnel = map_frame.Tunnel()
        m.T, m.landed, m.q_hist, m.inst, m.steps = IDENTITY, None, collections.deque(), 0, collections.deque()
        m._back_on_floor([floor], off.astype(np.float32), tuple(was), shift)
        out = np.abs(np.array(move_point(m.T, *was)) - (4.0, 3.0, 1.2)).max()
        assert (out < 0.15) == right, (shift, out)


def test_a_landing_walked_before_the_frame_is_level_again_is_no_stairs():
    # Recorded: a frame tied 9° off level out of a lift car, and 6 m of the landing were 1.0 m of height
    # before it was levelled outside the car: "stairs", the floor no longer the one the ride ended on.
    with a_node() as (m, dev):
        dev.world = room(np.random.default_rng(9), 60000)
        dev.at = (1.5, 2.6, 1.2)
        dev.restart()
        dev.first = dev.origin
        dev.go(20.0)
        dev.go(5.0, v=(0.5, 0.0))
        dev.lean, dev.bent_at = quat(0.0, math.radians(9.0), 0.0), dev.at   # Point-LIO tips over in the car
        dev.go(3.0)
        m._ride_started(dev.t)
        dev.go(4.5, lio=False)
        m._ride_ended(12.0)
        landing = m.stop
        dev.lean = dev.bent_at = None
        dev.at = (dev.at[0], dev.at[1], dev.at[2] + 12.0)
        dev.world = room(np.random.default_rng(5), 60000) + (0.0, 0.0, 12.0)
        dev.restart(yaw0=2.0)
        dev.go(7.0, v=(-1.2, 0.0))
        assert m.leaving and m.leaving["car"] and abs(dev.shown()[3] - 12.0) > 1.1, dev.shown()
        assert landing is not None and m.stop is landing
        dev.go(10.0, v=(-0.5, 0.0))
        assert m.leaving is None and m.stop is landing and abs(dev.shown()[3] - 12.0) < 0.3, dev.shown()


def in_a_car_with_walls(m, dev, rng):
    """Out of the lobby into a lift car and standing in it. Returns where, in the map."""
    dev.world = room(rng, 60000)
    dev.at = (1.5, 2.6, 1.2)
    dev.restart()
    dev.first = dev.origin
    dev.go(20.0)
    dev.go(5.0, v=(0.5, 0.0))
    dev.world = a_car(rng, dev.at)
    dev.go(3.0)
    return dev.off()


def test_in_a_car_with_walls_point_lio_is_restarted_once_the_wearer_stands_still():
    """A restart took 4.2–4.9 s while it was asked for by `rosnode kill` and roslaunch waited two seconds, and
    takes 2.1 s since. Asked for as soon as the ride was known, the next Point-LIO came up as the wearer was
    still straightening up (a replay: started on gravity alone, 3.1° off where the others lay 2.0°)."""
    with a_node(ride_wait=2.2) as (m, dev):
        here = in_a_car_with_walls(m, dev, np.random.default_rng(9))
        m._ride_started(dev.t)
        began = map_frame.time.monotonic()
        assert m.bridge and m.bridge["ride"] and not m.kills
        # The one running talks on in the car as it sets off, 0.4 m out by the time it goes: not gone by.
        at = dev.raw([dev.at])[0]
        for k in range(20):
            dev.go(0.1, pose=(at[0] + 0.02 * k, at[1], at[2] + 0.05 * k))
        assert m.bridge and not m.bridge["fresh"] and not m.kills and close(dev.shown()[1:3], here[:2], 0.01)
        dev.go(0.4, pose=(at[0] + 0.4, at[1], at[2] + 1.0))
        assert len(m.kills) == 1 and 2.2 <= m.kills[0] - began < 2.45, (m.kills, began)
        dev.go(1.8, lio=False)
        assert len(m.kills) == 1 and m.bridge and close(dev.shown()[1:3], here[:2], 0.01)
        # The next is up 4.3 s after the ride was known, as it always was, and is gone on from.
        dev.restart(yaw0=1.0)
        dev.go(1.0)
        assert m.bridge is None and m.leaving and m.leaving["car"] and len(m.kills) == 1 and m.gen == 0
        assert close(dev.shown()[1:3], here[:2], 0.05), (dev.shown(), here)


def test_a_restart_asked_for_before_the_one_for_the_ride_is_due_is_the_only_one():
    """The one for the ride is still to come, and Point-LIO is restarted for something else (it fell silent in
    the car): the one that then comes up is not killed when the first was due."""
    with a_node(ride_wait=2.2) as (m, dev):
        in_a_car_with_walls(m, dev, np.random.default_rng(9))
        m._ride_started(dev.t)
        dev.go(1.0)
        assert not m.kills and m.bridge["kill_at"] is not None
        m._restart_for(m.bridge, map_frame.time.monotonic())
        assert len(m.kills) == 1 and m.bridge["kill_at"] is None
        dev.go(2.0, lio=False)
        dev.restart(yaw0=1.0)
        dev.go(1.0)
        assert m.bridge is None and len(m.kills) == 1


def test_behind_glass_point_lio_is_restarted_as_soon_as_the_ride_is_known():
    with a_node(ride_wait=2.2) as (m, dev):
        up_behind_glass(m, dev, np.random.default_rng(9))      # asserts one kill as the ride is known
        assert m.bridge["kill_at"] is None
        behind_glass(dev, 1.0, 0.0, 0.5, (dev.at[2], 0.0), x=20.0)
        assert len(m.kills) == 2 and m.bridge["slowing"]
        behind_glass(dev, 4.0, 0.0, 0.5, (dev.at[2], 0.0), x=20.0)
        assert len(m.kills) == 2, m.kills


def test_the_pose_held_behind_glass_is_set_upright_by_the_accelerometer():
    """The pose held through a ride behind glass is one Point-LIO gave with the
    shaft going by already: 7–8° tipped over where the first push ended, on
    the ride recorded. The next instance was tied to it as it stood, 9.2°,
    9.2° and 10.4° off level on three replays; the last is more than the
    levelling outside the car believes, and 60 m on the walk ended 10.4 m
    under the floor it began on."""
    with a_node() as (m, dev):
        up_behind_glass(m, dev, np.random.default_rng(9), lean=quat(0.0, math.radians(9.0), 0.0))
        assert abs(tilt_of(dev.shown()[4]) - 9.0) < 0.5, tilt_of(dev.shown()[4])
        behind_glass(dev, 3.0, 0.0, 0.5, (dev.at[2], 0.0), x=20.0)
        assert not m.det.riding and m.ride_z0 is None and m.bridge
        dev.go(1.2, lio=False)
        dev.lean = dev.bent_at = None
        dev.restart(yaw0=2.0)
        dev.go(0.5)
        assert m.bridge is None and m.leaving and tilt_of(m.T[0]) < 0.5, tilt_of(m.T[0])
        assert tilt_of(dev.shown()[4]) < 0.5, tilt_of(dev.shown()[4])


def test_what_looked_like_stairs_before_a_ride_was_known_was_none():
    m = bare_node(-12.6)
    m.stop = m._landing(3.0, 4.0, -13.06)
    m.imu_t = 100.0
    walked(m, room(np.random.default_rng(7), 4000).astype(np.float32) - (0, 0, 13.8), -12.6)
    # Point-LIO's height going up with a car behind glass: every quarter metre a step of no length.
    for k in range(1, 13):
        m.imu_t = 100.0 + 0.4 * k
        m._on_one_floor(3.0, 4.0, -12.6 + 0.25 * k)
        walked(m, np.zeros((10, 3), np.float32), -12.6 + 0.25 * k)
    assert m.stop is None and len(m.floors) == 2 and m.floors[1].since > 101.0
    m._no_stairs(100.2)
    assert m.stop == [3.0, 4.0, -13.06] and len(m.floors) == 1 and m.floors[0].since == 100.0
    # Stairs walked before the ride began were stairs.
    m.stop = [3.0, 4.0, -13.06]
    for k in range(1, 13):
        m.imu_t = 110.0 + 0.4 * k
        m._on_one_floor(3.0 + 0.3 * k, 4.0, -12.6 - 0.25 * k)
    assert m.stop is None
    m._no_stairs(130.0)
    assert m.stop is None


def test_a_short_ride_behind_glass_seen_when_over_is_counted_from_where_it_began():
    rng = np.random.default_rng(7)
    m = bare_node(1.1)
    m.imu_t = 50.0
    walked(m, room(rng, 4000).astype(np.float32), 1.1)
    # One storey up, 3.0 m; Point-LIO's height has 2.1 m of it, and a floor begun on the way.
    m.imu_t = 61.0
    walked(m, np.zeros((10, 3), np.float32), 2.6)
    m.last["z"] = 3.2
    m.det.seen, m.det.began = 2.1, 60.0
    m._rode_unseen(3.0)
    assert abs(m.last["z"] - 4.1) < 1e-9 and m.landings == [[3.0, 4.0, 1.1], [3.0, 4.0, 4.1]], (m.last, m.landings)
    assert len(m.floors) == 1 and m.floors[0].lift_z == 1.1 and m.ride_z0 is None


def back_up_the_stairs(rng, scans=WALKED_SEEN + 20):
    """A node that drew room() with its first Point-LIO and the stairs down
    from it, and has ridden twice since: its third is the one running.
    Returns (it, the Floor at the top)."""
    m = bare_node(1.2)
    for _ in range(scans):
        walked(m, room(rng, 6000).astype(np.float32), 1.2)
    top = m.floors[0]
    for z in np.arange(1.2, -6.2, -0.15):
        walked(m, (stairwell(rng) + (0, 0, z - 1.2)).astype(np.float32), z)
    m.inst = 2
    return m, top


def held(m, xyz, at):
    """The scans held back are these, the device now at `at`: fit them."""
    m.refit["clouds"] = [np.asarray(xyz, np.float32)]
    m.last.update(x=float(at[0]), y=float(at[1]), z=float(at[2]))
    return cloud_xyz(m._fit_again(Header(frame_id="map")))


def test_a_floor_drawn_before_is_looked_for_from_the_stairs_up_to_it():
    rng = np.random.default_rng(12)
    m, top = back_up_the_stairs(rng)
    # The landings on the way were drawn before too, in passing: not what is looked for.
    assert len(m.floors) >= 4 and m._drawn_before(-5.0) == [] and m._drawn_before(-1.4) == []
    # The floor is, from most of a storey below it: up 7.8 m of stairs Point-LIO made 6.9.
    assert m._drawn_before(-1.2) == [top] and m._drawn_before(0.3) == [top] and m._drawn_before(3.6) == [top]
    assert m._drawn_before(3.8) == []
    # Not by the Point-LIO that drew it, nor by one that has been laid on it or has drawn on it since.
    m.inst = 0
    assert m._drawn_before(1.2) == []
    m.inst, top.tried = 2, 2
    assert m._drawn_before(1.2) == []
    top.tried = 1
    assert m._drawn_before(1.2) == [top]
    walked(m, room(rng, 6000).astype(np.float32), 1.2)
    assert top.inst == 2 and m._drawn_before(1.2) == []
    # Nor a floor that was only passed through.
    m, top = back_up_the_stairs(rng, scans=WALKED_SEEN - 20)
    assert m._drawn_before(1.2) == []


def test_a_floor_walked_back_to_by_the_stairs_is_laid_on_what_was_drawn_of_it():
    rng = np.random.default_rng(12)
    m, top = back_up_the_stairs(rng)
    m.refit = {"clouds": [], "walked": WALKED_TRIES, "seen": []}
    # Ten seconds on, in the lobby: 2° round and half a metre out, as the rides left the map,
    # and 0.9 m low, as the stairs did.
    _, off, _, was = seen_again(rng, math.radians(2.0), np.array([0.4, -0.3, 0.9]))
    cells = len(top.cells)
    out = held(m, off, was)
    assert m.refit is None and top.tried == 2 and top.inst == 2
    assert abs(math.degrees(turn_of(m.T[0])[2]) - 2.0) < 0.8, math.degrees(turn_of(m.T[0])[2])
    assert np.abs(np.array(move_point(m.T, *was)) - (4.0, 3.0, 1.2)).max() < 0.15, move_point(m.T, *was)
    # What was held back goes out where the walls were drawn, and adds next to nothing to them.
    walls = out[(out[:, 2] > 0.5) & (out[:, 2] < 2.3)]
    near = top.cells | {k + d for k in top.cells for d in (1, -1, 1 << 32, -(1 << 32))}
    assert np.isin(wall_cells(walls, 0.0), np.fromiter(near, np.int64, len(near))).mean() > 0.9
    assert len(top.cells) < 1.25 * cells, (cells, len(top.cells))
    assert m._drawn_before(1.2) == []


def test_a_floor_walked_back_to_is_fitted_once_the_way_leads_to_what_was_drawn():
    rng = np.random.default_rng(13)
    m, top = back_up_the_stairs(rng)
    m.refit = {"clouds": [], "walked": WALKED_TRIES, "seen": []}
    # Out of the stairs by another door, into rooms not walked before: 30 m off, nothing to go by.
    cells = set(top.cells)
    other = stairwell(rng).astype(np.float32) + (30.0, 40.0, 0.0)
    for tried in (1, 2):
        held(m, other, (52.0, 43.0, 1.2))
        assert m.T == IDENTITY and m.refit["walked"] == WALKED_TRIES - tried and len(m.refit["seen"]) == tried
        assert top.cells == cells and top.inst == 0 and top.tried is None   # kept out of the walls, still to be fitted
    # Then the lobby: fitted, and what was seen on the way goes where the rest goes.
    _, off, _, was = seen_again(rng, math.radians(-2.5), np.array([-0.5, 0.4, 0.0]))
    held(m, off, was)
    assert m.refit is None and top.inst == 2 and top.tried == 2
    assert abs(math.degrees(turn_of(m.T[0])[2]) + 2.5) < 0.8, math.degrees(turn_of(m.T[0])[2])
    there = other @ np.asarray(map_frame.q_matrix(m.T[0]), np.float32).T + np.asarray(m.T[1], np.float32)
    near = top.cells | {k + d for k in top.cells for d in (1, -1, 1 << 32, -(1 << 32))}
    assert np.isin(wall_cells(there, 0.0), np.fromiter(near, np.int64, len(near))).mean() > 0.95   # as they now lie
    assert not np.isin(wall_cells(other, 0.0), np.fromiter(top.cells, np.int64, len(top.cells))).all()


def test_a_floor_walked_back_to_that_never_fits_is_left_as_it_is():
    rng = np.random.default_rng(14)
    m, top = back_up_the_stairs(rng)
    m.refit = {"clouds": [], "walked": WALKED_TRIES, "seen": []}
    other = stairwell(rng).astype(np.float32) + (30.0, 40.0, 0.0)
    for tried in range(WALKED_TRIES):
        assert m.refit and m.refit["walked"] == WALKED_TRIES - tried
        held(m, other, (52.0, 43.0, 1.2))
    assert m.refit is None and m.T == IDENTITY and top.tried == 2 and m._drawn_before(1.2) == []
    assert np.isin(wall_cells(other, 0.0), np.fromiter(top.cells, np.int64, len(top.cells))).all()
    # Gone on up the stairs meanwhile, past the floor: nothing fitted, and it is still to be, another time.
    m, top = back_up_the_stairs(rng)
    m.refit = {"clouds": [], "walked": WALKED_TRIES, "seen": []}
    _, off, _, was = seen_again(rng, math.radians(2.0), np.array([0.4, -0.3, 0.0]))
    held(m, off + (0.0, 0.0, 2.8), (was[0], was[1], 4.0))
    assert m.refit is None and m.T == IDENTITY and top.tried is None and top.inst == 0
    assert m._drawn_before(1.5) == [top]
    # On the storey above, built alike, with the height a metre out: its walls are the walls
    # drawn, and the plan is laid on them; its ceiling is not the ceiling drawn, and the height stays.
    m, top = back_up_the_stairs(rng)
    m.refit = {"clouds": [], "walked": WALKED_TRIES, "seen": []}
    held(m, off + (0.0, 0.0, 1.8), (was[0], was[1], 3.0))
    assert abs(math.degrees(turn_of(m.T[0])[2]) - 2.0) < 0.8 and top.tried == 2
    assert abs(move_point(m.T, was[0], was[1], 3.0)[2] - 3.0) < 1e-6 and len(m.floors[-1].cells) and m.floors[-1] is not top


def test_walking_back_to_a_floor_puts_the_map_back_on_it_as_the_scans_come():
    with a_node() as (m, dev):
        rng = np.random.default_rng(15)
        dev.world = room(rng, 60000)
        dev.at = (1.5, 2.6, 1.2)
        dev.restart()
        dev.first = dev.origin
        dev.go(20.0)
        dev.go(10.0, v=(0.3, 0.0))
        top = m.floors[0]
        assert len(m.floors) == 1 and top.seen >= WALKED_SEEN and top.inst == 0 and m.refit is None
        # Two rides and another floor later (not played here), back by the stairs: the Point-LIO
        # that came up in the last car has the map 2° round and half a metre out by now.
        m.inst = 2
        dev.yaw0, dev.origin = math.radians(2.0), (dev.origin[0] + 0.4, dev.origin[1] - 0.3, dev.origin[2])
        sent = len(m.pub_cloud.msgs)
        dev.go(5.0, v=(0.2, 0.1))
        assert m.refit and m.refit["walked"] == WALKED_TRIES and len(m.pub_cloud.msgs) == sent
        assert 0.4 < math.dist(dev.shown()[1:3], dev.off()[:2]) < 0.8
        dev.go(6.0, v=(0.2, 0.1))
        assert m.refit is None and len(m.pub_cloud.msgs) > sent and top.inst == 2 and top.tried == 2
        assert math.dist(dev.shown()[1:4], dev.off()) < 0.15, (dev.off(), dev.shown())
        assert abs(yaw_of(dev.shown()[4]) - dev.heading) < math.radians(0.4)
        assert m.gen == 0 and m.joins == 0 and not m.kills
        # From here on the scans go out as they come.
        sent = len(m.pub_cloud.msgs)
        dev.go(2.0, v=(0.2, 0.1))
        assert len(m.pub_cloud.msgs) >= sent + 19 and m.refit is None


def test_the_map_is_kept_level_while_scans_are_held_back_to_be_fitted():
    """Out of a lift on a floor drawn before, the scans are held for 10 s or
    more and then fitted; a Point-LIO fresh from the car leans fastest just
    then, and with the frame left as it was meanwhile the height sank 0.37 m
    in the 20 m walked from the car."""
    with a_node(keep_level=True) as (m, dev):
        rng = np.random.default_rng(15)
        dev.world = room(rng, 60000)
        dev.at = (1.5, 2.6, 1.2)
        dev.restart()
        dev.first = dev.origin
        dev.go(20.0)
        dev.go(19.0, v=(0.5, 0.0))
        top = m.floors[0]
        assert len(m.floors) == 1 and top.seen >= WALKED_SEEN and m.refit is None and tilt_of(m.T[0]) < 0.05
        # As in test_walking_back_to_a_floor…: another Point-LIO, its map 2° round and half a metre out.
        m.inst = 2
        dev.yaw0, dev.origin = math.radians(2.0), (dev.origin[0] + 0.4, dev.origin[1] - 0.3, dev.origin[2])
        sent = len(m.pub_cloud.msgs)
        # On down the corridor at the same pace, and from here its map leans on by 0.15° every second.
        dev.bent_at = dev.at
        for k in range(18):
            dev.lean = quat(0.0, math.radians(-0.075 * (k + 1)), 0.0)
            dev.go(0.5, v=(0.5, 0.0))
        assert m.refit and len(m.pub_cloud.msgs) == sent
        # Tilted on meanwhile, as far as the reading of 16 s has got: 0.3° of the 1.35°.
        assert 0.2 < tilt_of(m.T[0]) < 0.6, tilt_of(m.T[0])
        dev.go(2.5, v=(0.5, 0.0))
        # And what was held is fitted as it would have been.
        assert m.refit is None and len(m.pub_cloud.msgs) > sent and top.inst == 2 and top.tried == 2
        assert math.dist(dev.shown()[1:4], dev.off()) < 0.2, (dev.off(), dev.shown())
        assert abs(yaw_of(dev.shown()[4]) - dev.heading) < math.radians(0.6)
        assert m.gen == 0 and m.joins == 0 and not m.kills


# ── Which way the walls run ──────────────────────────────────────────


def turned(xyz, deg, about=(4.0, 3.0)):
    """Points xyz (n, 3) turned by deg about the vertical through `about`."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    d = np.asarray(xyz, np.float64) - (about[0], about[1], 0.0)
    return np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1) + (about[0], about[1], 0.0)


def as_sent(rng, world, scans=RUN_CLOUDS // 2):
    """`world` as so many scans of it come from Point-LIO: a point in 0.2 m each, a centimetre out."""
    return np.concatenate([thin(world[rng.random(len(world)) < 0.5] + rng.normal(0.0, 0.01, (1, 3)), 0.2)
                           for _ in range(scans)])


def off_by(got, deg):
    """Degrees between a reading and deg, walls being walls either way round."""
    return (math.degrees(got[0]) - deg + 45.0) % 90.0 - 45.0


def test_which_way_the_walls_run_is_read_off_the_points_at_the_lidars_height():
    rng = np.random.default_rng(21)
    lobby = room(rng, 40000)
    for deg in (0.0, 0.4, 3.0, 27.4, 44.8, 61.0, 89.7):
        got = wall_run(at_lidar_height(as_sent(rng, turned(lobby, deg)), 1.2), (4.0, 3.0))
        assert got is not None and 0.0 <= got[0] < math.pi / 2, (deg, got)
        assert abs(off_by(got, deg)) < 0.15 and got[1] >= RUN_SHARP and got[2] >= RUN_NEXT, (deg, got)
    # Carried on top of a breathing set, the ceiling 0.8 m over the lidar: not among the walls.
    sent = as_sent(rng, turned(lobby, 12.0))
    high = at_lidar_height(sent, 2.0)
    assert len(high) == ((sent[:, 2] > 1.5) & (sent[:, 2] < 2.5)).sum() and (np.abs(sent[:, 2] - 2.8) < 0.05).sum() > 1000
    assert len(wall_cells(sent, 2.0)) > 1.5 * len(wall_cells(sent[sent[:, 2] < 2.7], 2.0))   # as it is among a floor's
    got = wall_run(high, (4.0, 3.0))
    assert abs(off_by(got, 12.0)) < 0.15 and got[1] >= RUN_SHARP and got[2] >= RUN_NEXT, got
    # Too little in view says nothing.
    assert wall_run(at_lidar_height(sent[rng.random(len(sent)) < 0.01], 1.2), (4.0, 3.0)) is None
    assert wall_run(at_lidar_height(sent, 1.2), (60.0, 3.0)) is None                  # none of it within reach
    # Nor is anything made of what has no walls to it: shelves and people all over a hall, a round one,
    r, a = 10.0 * np.sqrt(rng.random(30000)), rng.random(30000) * 2 * math.pi
    for heap in (np.stack([r * np.cos(a), r * np.sin(a)], axis=1), np.stack([10 * np.cos(a), 10 * np.sin(a)], axis=1)):
        got = wall_run(heap + rng.normal(0.0, 0.01, heap.shape), (0.0, 0.0))
        assert got is not None and got[1] < RUN_SHARP, got
    # or of two wings built 30° askew, both in view: which of them is not for this to say.
    got = wall_run(at_lidar_height(np.concatenate([sent, turned(sent, 30.0)]), 1.2), (4.0, 3.0))
    assert got is not None and got[2] < RUN_NEXT, got


def test_the_walls_are_read_as_the_scans_come_and_where_the_wearer_stands_once():
    rng = np.random.default_rng(22)
    lobby = turned(room(rng, 40000), 20.0)
    m = bare_node(1.2)
    m.last.update(x=4.0, y=3.0)
    assert m._walls_run() is None
    for i in range(RUN_CLOUDS // 2):
        assert not m.runs
        m._walls_seen(as_sent(rng, lobby, 1), 1.2)
    assert len(m.runs) == 1 and abs(math.degrees(m.runs[0]) - 20.0) < 0.2 and not m.walls
    # Stood there a minute: no more is made of it than of anywhere walked by.
    for i in range(6 * RUN_CLOUDS):
        m._walls_seen(as_sent(rng, lobby, 1), 1.2)
    assert len(m.runs) == 1
    for step in (1, 2, 3):
        m.last["x"] = 4.0 + step * (RUN_STEP_M + 0.5) * math.cos(math.radians(20.0))
        m.last["y"] = 3.0 + step * (RUN_STEP_M + 0.5) * math.sin(math.radians(20.0))
        for i in range(RUN_CLOUDS // 2):
            m._walls_seen(as_sent(rng, lobby, 1), 1.2)
        assert len(m.runs) == 1 + step
    assert len(m.runs) >= RUN_SEEN and abs(math.degrees(m._walls_run()) - 20.0) < 0.2
    # What is not clear is not kept,
    for i in range(RUN_CLOUDS // 2):
        m._walls_seen(rng.uniform(-8.0, 8.0, (4000, 3)) * (1, 1, 0.05) + (4.0, 3.0, 1.2), 1.2)
    assert len(m.runs) == 4 and not m.walls
    # and one reading out, or a few, is not what the rest are taken for. Walls a degree either
    # side of the frame's own axes are the same walls.
    m.runs = [math.radians(a) for a in (0.2, 89.8, 0.0, 6.0, 0.3, 89.9, 84.0, 0.1)]
    assert abs((math.degrees(m._walls_run()) + 45.0) % 90.0 - 45.0) < 0.2, math.degrees(m._walls_run())
    # The last of them, where the wearer walked up to the lift: what a Point-LIO drew in its
    # first minute has been 3° round from the rest of the floor, and is not what the next is turned to.
    m.runs = [math.radians(a) for a in [70.2] * 9 + [69.0, 68.3] + [67.6, 67.5, 68.2, 67.2, 67.4, 67.5][-RUN_LAST:]]
    assert abs(math.degrees(m._walls_run()) - 67.5) < 0.11, math.degrees(m._walls_run())
    m.last["x"] += 2 * RUN_STEP_M
    for i in range(RUN_CLOUDS // 2):
        m._walls_seen(as_sent(rng, lobby, 1), 1.2)
    assert len(m.runs) == RUN_LAST and abs(math.degrees(m.runs[-1]) - 20.0) < 0.2   # no more are kept than are used


def test_a_floor_out_of_a_lift_is_turned_to_the_walls_drawn_before_about_where_the_heading_was_taken():
    rng = np.random.default_rng(23)
    lobby = room(rng, 40000)
    before = [math.radians(a) for a in (0.2, 89.8, 0.0, 0.3, 89.9)]

    def out_of_a_lift(world, runs=before):
        m = bare_node(-7.8)
        m.runs = list(runs)
        m.refit = {"clouds": [], "along": (4.0, 3.0, -7.8)}
        sent = (as_sent(rng, world, RUN_CLOUDS) - (0.0, 0.0, 9.0)).astype(np.float32)
        return m, sent, held(m, sent, (6.0, 3.5, -7.8))

    for deg in (4.0, -2.5, 9.0):
        m, sent, out = out_of_a_lift(turned(lobby, deg))
        assert m.refit is None and abs(math.degrees(turn_of(m.T[0])[2]) + deg) < 0.3, (deg, m.T)
        assert close(move_point(m.T, 4.0, 3.0, -7.8), (4.0, 3.0, -7.8), 1e-6)
        # What was held goes out as the floor above stands, once, and is this floor's from here on.
        got = wall_run(at_lidar_height(out, -7.8), (6.0, 3.5))
        assert abs(off_by(got, 0.0)) < 0.4 and len(out) == len(thin(out)) < len(sent) / 2, (got, len(out), len(sent))
        assert len(m.floors) == 1 and abs(m.floors[0].level + 7.8) < 1e-6 and len(m.floors[0].cells) > 300
        assert not m.q_hist and not m.walls
    # Nothing clear drawn before to go by, or nothing clear here: left as the ride gave it, and drawn so.
    heap = rng.uniform(-8.0, 8.0, (40000, 3)) * (1, 1, 0.15) + (4.0, 3.0, 1.2)
    for world, runs in ((turned(lobby, 4.0), before[:RUN_SEEN - 1]), (heap, before),
                        (np.concatenate([lobby, turned(lobby, 30.0)]), before), (lobby[:400], before)):
        m, sent, out = out_of_a_lift(world, runs)
        assert m.refit is None and m.T == IDENTITY and len(m.floors) == 1 and m.floors[0].cells
        assert len(out) == len(thin(sent))
    # Further round than a ride leaves the heading: another wing, not this one drawn wrong.
    for deg in (RUN_MAX_DEG + 2.0, -30.0, 44.0):
        m, sent, out = out_of_a_lift(turned(lobby, deg))
        assert m.T == IDENTITY and m.refit is None and len(out) == len(thin(sent))


def test_a_lift_stopping_where_no_floor_drawn_before_fits_still_turns_the_map_to_the_way_their_walls_ran():
    """At the height of a floor drawn before, by another lift of it: its
    walls are looked for twice (_back_on_floor, _fit_again) and not found."""
    rng = np.random.default_rng(24)
    for along in (True, False):
        m = bare_node(1.2)
        for _ in range(60):
            walked(m, room(rng, 6000).astype(np.float32), 1.2)
        top, m.inst = m.floors[0], 1
        m.runs = [math.radians(a) for a in (0.2, 89.8, 0.0, 0.3, 89.9)]
        # The other end of the floor, 40 m off, 3° round as the ride left the heading.
        here = (44.0, 3.0, 1.2)
        wing = (turned(room(rng, 40000)[:, [1, 0, 2]] * (1.3, 0.7, 1.0), 3.0) + (40.0, 0.0, 0.0)).astype(np.float32)
        was, map_frame.ALONG_WALLS = map_frame.ALONG_WALLS, along
        try:
            m._back_on_floor([top], as_sent(rng, wing, 40).astype(np.float32), here)
            assert m.T == IDENTITY and m.refit["floors"] == [top] and close(m.refit["pivot"], here)
            out = held(m, as_sent(rng, wing, 100), (46.0, 3.5, 1.2))
        finally:
            map_frame.ALONG_WALLS = was
        assert m.refit is None and len(out) > 1000
        if along:
            assert abs(math.degrees(turn_of(m.T[0])[2]) + 3.0) < 0.3 and close(move_point(m.T, *here), here, 1e-6)
            assert abs(off_by(wall_run(at_lidar_height(out, 1.2), (46.0, 3.5)), 0.0)) < 0.4
        else:
            assert m.T == IDENTITY


def test_out_of_a_lift_on_a_floor_not_drawn_before_the_node_turns_the_map_to_the_walls_it_drew():
    """As test_the_heading_through_a_ride_is_put_right_by_the_car_walls, the
    car's walls not seen: the gyro has run off 3° by the time the heading is
    taken out of the car, and the floor below, built like the one above, is
    drawn 3° round. With MAP_ALONG_WALLS its first 5 s are held, and say so."""
    for along in (True, False):
        with a_node(along_walls=along) as (m, dev):
            rng = np.random.default_rng(9)
            lobby = dev.world = room(rng, 60000)
            dev.at = (1.5, 2.6, 1.2)
            dev.restart()
            dev.first = dev.origin
            dev.go(20.0)
            dev.go(15.0, v=(0.8, 0.0))                  # through the lobby and down the corridor to the lift
            assert (len(m.runs) >= RUN_SEEN and abs(off_by((m._walls_run(),), 0.0)) < 0.2) if along else not m.runs
            dev.world, dev.gyro_off = a_car(rng, dev.at), math.radians(0.1)
            dev.go(6.0, turn=0.5)
            seen = list(m.runs)
            m._ride_started(dev.t)
            dev.go(4.0, lio=False)
            dev.restart(yaw0=1.0)
            dev.go(18.0)
            m._ride_ended(-9.0)
            dev.go(2.0)
            assert m.runs == seen                       # a car's four walls are not the building's
            dev.world, dev.gyro_off = lobby, 0.0
            sent = len(m.pub_cloud.msgs)
            dev.go(8.5, v=(-0.3, 0.05))
            off = lambda: math.degrees((yaw_of(dev.shown()[4]) - dev.heading + math.pi) % (2 * math.pi) - math.pi)
            assert m.leaving is None and 2.6 < off() < 3.4, off()
            if not along:
                assert m.refit is None and len(m.pub_cloud.msgs) > sent
                continue
            # The heading taken, as the gyro had it: the scans are held, 5 s of them.
            assert m.refit and "along" in m.refit and len(m.pub_cloud.msgs) == sent
            dev.go(3.0, v=(-0.3, 0.05))
            assert m.refit and len(m.pub_cloud.msgs) == sent
            dev.go(2.5, v=(-0.3, 0.05))
            assert m.refit is None and abs(off()) < 0.4, off()
            assert math.dist(dev.shown()[1:3], dev.off()[:2]) < 0.3, (dev.shown(), dev.off())
            assert m.gen == 0 and m.joins == 0 and len(m.kills) == 1
            # They went out as one, the way the floor above was drawn, and the rest as they come.
            first = cloud_xyz(m.pub_cloud.msgs[sent])
            z = dev.shown()[3]
            got = wall_run(at_lidar_height(first, z), dev.shown()[1:3])
            assert abs(z + 9.0) < 0.1 and abs(off_by(got, 0.0)) < 0.4, (z, got)
            assert len(m.floors) == 2 and len(m.floors[1].cells) > 300 and abs(m.floors[1].level - z) < 0.1
            sent = len(m.pub_cloud.msgs)
            dev.go(2.0, v=(-0.3, 0.05))
            assert len(m.pub_cloud.msgs) >= sent + 19 and abs(off()) < 0.4


def test_ride_log_imu_keeps_the_csv_precision_and_shared_clock():
    import io

    log = map_frame.RideLog.__new__(map_frame.RideLog)
    log.f, log.t0 = io.StringIO(), None
    log.row("i", 100.125, -0.0, 1.2345678, 9.81, 1e-8, -2e7, 0.00009999999)
    log.row("e", 100.25, "start", "0.125")
    log.row("i", 100.375, 1, 2, 3, 4, "5.000", 6)
    log.row("i", 100.5, 1, 2, 3, 4, 5, 6)
    assert log.f.getvalue() == (
        "# t0=100.125\n"
        "i,0.0000,-0,1.23457,9.81,1e-08,-2e+07,0.0001\n"
        "e,0.1250,start,0.125\n"
        "i,0.2500,1,2,3,4,5.000,6\n"
        "i,0.3750,1,2,3,4,5,6\n")


def test_ride_log_stops_writing_after_an_imu_write_fails():
    from unittest.mock import Mock

    log = map_frame.RideLog.__new__(map_frame.RideLog)
    stream = Mock()
    stream.write.side_effect = OSError("disk full")
    log.f, log.t0 = stream, 100.0
    log.row("i", 100.5, 1, 2, 3, 4, 5, 6)
    assert log.f is None
    log.row("i", 101.0, 1, 2, 3, 4, 5, 6)
    stream.write.assert_called_once()


def test_the_ride_log_is_kept_while_the_settings_page_says_so():
    """测试数据记录: ticked and unticked while the node runs, nothing restarted."""
    with tempfile.TemporaryDirectory() as d, a_node() as (m, dev):
        was = (map_frame.RECORD_FLAG, map_frame.RECORD_LOG_DIR, map_frame.RECORD_DEFAULT, map_frame.LOG_DIR)
        flag, logs = os.path.join(d, "record-test"), os.path.join(d, "logs")
        map_frame.RECORD_FLAG, map_frame.RECORD_LOG_DIR, map_frame.RECORD_DEFAULT, map_frame.LOG_DIR = flag, logs, False, ""
        try:
            def walk(seconds):
                for _ in range(int(seconds)):
                    dev.go(1.0, v=(0.3, 0.0))
                    m.tick()

            def said(on):
                with open(flag, "w") as f:
                    f.write("1\n" if on else "0\n")

            walk(5)
            assert m.log is None and not os.path.exists(logs)        # the box never touched, RECORD_TEST not set
            said(True)
            walk(5)
            assert m.log is not None
            first = m.log.path
            said(False)
            walk(5)
            assert m.log is None
            rows = open(first).read().splitlines()
            kinds = {r[0] for r in rows}
            assert rows[0].startswith("# t0=") and {"i", "o"} <= kinds, kinds
            assert 400 < sum(r[0] == "i" for r in rows) < 1500, len(rows)   # the seconds it was ticked, and no more
            size = os.path.getsize(first)
            walk(3)
            assert os.path.getsize(first) == size
            said(True)                                               # ticked again: another file
            dev.clock.t += 5.0
            walk(4)
            assert m.log is not None and m.log.path != first and len(os.listdir(logs)) == 2
            os.remove(flag)                                          # no file: as .env says
            walk(4)
            assert m.log is None
            map_frame.RECORD_DEFAULT = True
            dev.clock.t += 5.0
            walk(4)
            assert m.log is not None
            m.log.close()
        finally:
            map_frame.RECORD_FLAG, map_frame.RECORD_LOG_DIR, map_frame.RECORD_DEFAULT, map_frame.LOG_DIR = was


# ── Smoke ────────────────────────────────────────────────────────────


def a_yard(rng, at=(0.0, 0.0)):
    """The walls of a yard and the building in it, floor to 3 m, with the ground: no two corners of it alike."""
    segs = [((0, 0), (30, 0)), ((30, 0), (30, 12)), ((30, 12), (22, 12)), ((22, 12), (22, 20)), ((22, 20), (0, 20)),
            ((0, 20), (0, 0)), ((8, 6), (14, 6)), ((14, 6), (14, 9)), ((-20, -8), (-20, 25)), ((-20, 25), (-5, 30)),
            ((40, -5), (40, 30)), ((-10, -12), (25, -15))]
    pts = []
    for (ax, ay), (bx, by) in segs:
        n = int(50 * math.hypot(bx - ax, by - ay))
        u = rng.random(n)
        pts.append(np.stack([ax + (bx - ax) * u, ay + (by - ay) * u, rng.random(n) * 3.0], axis=1))
    ground = np.stack([rng.uniform(-20, 40, 3000), rng.uniform(-15, 30, 3000), np.zeros(3000)], axis=1)
    return (np.concatenate(pts + [ground]) + (at[0], at[1], 0.0)).astype(np.float32)


def round_the_yard(dev, y0=0.0):
    """Walked about the yard for half a minute, up to the door at (6, 12)."""
    dev.at = (4.0, y0 + 4.0, 1.2)
    dev.go(1.0)
    dev.go(14.0, v=(1.0, 0.0))
    dev.go(8.0, v=(0.0, 1.0))
    dev.go(12.0, v=(-1.0, 0.0))
    dev.go(4.0)                     # and stood there a while


def into_the_yard(m, dev, rng):
    """The device in a yard, the lidar's own scans fed too, walked about it and up to the door."""
    dev.world, dev.scans, dev.at = a_yard(rng), True, (4.0, 4.0, 1.2)
    dev.go(0.5)
    dev.first = (0.0, 0.0, 0.0)
    round_the_yard(dev)
    assert m.smoke is None and not m.sight.blind and dev.worst < 0.05


def into_the_smoke(m, dev):
    """Through the door. Returns where that was, and how many clouds and poses had gone out by then."""
    door = dev.at
    dev.blind = True
    dev.go(0.4)
    assert m.smoke is None                          # four scans of nothing are not yet smoke
    dev.go(0.6, lio=False)
    assert m.smoke and m.smoke["phase"] == "blind" and m.bridge and m.bridge["smoke"]
    return door, len(m.pub_cloud.msgs), len(m.pub_odom.msgs)


@contextlib.contextmanager
def given(module, **values):
    """The module's constants set otherwise, for as long as this lasts."""
    was = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(module, k, v)


def sight_says(m):
    import json
    return json.loads(m.pub_sight.msgs[-1].data)


def test_transient_cells_need_distinct_scans_on_the_same_map():
    h = map_frame.WallHistory()
    for i in range(10):
        # 100 fixed cells plus a moving object covering 10 new cells per scan.
        raw = set(range(100)) | set(range(100+i*10, 110+i*10))
        got = h.stable("a", i/5, raw)
        assert got == (set(range(100)) if i >= 2 else set())
        assert not h.stable("a", i/5, {999})
    assert len(h.scans) == 7
    for owner, stamp in [("b", 2), ("b", 2.2), ("b", 3), ("b", 3.2), ("b", 3.1), ("b", 3.2)]:
        assert not h.stable(owner, stamp, {1})
    assert h.stable("b", 3.5, {1}) == {1}


def test_transient_guard_watch_and_active_on_registered_clouds():
    import io
    from replay_fusion import snapshots

    runs = {}
    for mode in ("false", "watch", "true"):
        with given(map_frame, TRANSIENT_GUARD=mode), a_node() as (m, dev):
            m.log = map_frame.RideLog.__new__(map_frame.RideLog)
            # Use the same log epoch: v1 starts before IMU warm-up ends.
            m.log.f, m.log.t0 = io.StringIO(), dev.t
            m.log.flush = lambda: None
            dev.scans, dev.world = True, room(np.random.default_rng(112), 30000)
            dev.go(4.0)
            assert sight_says(m)["quality"]["level"] == "tracking"
            floor = m._floor_at(1.2, new=False)
            assert floor and len(floor.cells) > 100
            before = set(floor.cells)
            world = dev.world
            # A single observation of an object in the middle of the lobby.
            patch = np.array([[2.52, 2.52, 1.9]], np.float32)
            key, = map_frame.wall_cells(patch, 1.2)
            assert key not in before
            dev.world = np.vstack([world, patch])
            dev.go(0.2)
            assert (key in floor.cells) == (mode != "true")
            # Many points, but a nearby surface replaces the whole view.
            dev.world = np.tile(np.array([1.12, 0.52, 1.9], np.float32), (6000, 1))
            dev.go(0.6)
            assert m.sight.far == 6000 and not m.sight.blind and not m.smoke
            if mode == "true":
                assert sight_says(m)["quality"]["reason"] == "obstructed"
                assert floor.cells == before
            dev.world = world
            dev.go(0.5)
            if mode == "true":
                assert sight_says(m)["quality"]["reason"] == "settling"
            dev.go(3.0)
            assert sight_says(m)["quality"]["level"] == "tracking"
            assert not m.kills
            rows = m.log.f.getvalue().splitlines()
            assert any(r.startswith("v1,") and ",obstructed," in r for r in rows) == (mode != "false")
            assert any(r.startswith("w1,") for r in rows) == (mode != "false")
            assert snapshots(rows)["tracking"]
            runs[mode] = (floor.cells, m.pub_odom.msgs, [r for r in rows if r.startswith("q1,")])
    assert runs["false"] == runs["watch"]


def test_transient_distant_count_follows_guard_and_recording_during_decode():
    from unittest.mock import Mock, patch

    decode = map_frame._livox_scan
    with a_node() as (m, dev), given(m, log=None), given(map_frame, TRANSIENT_GUARD="watch"):
        def scan(t):
            m.on_scan(wire(t, [[1, 0, 0], [0, 0, 2], [0, 0, 0]]))

        with patch.object(m.fusion, "visibility", return_value="clear") as visibility:
            with patch.object(map_frame, "_livox_scan", wraps=decode) as read:
                scan(100)
                assert read.call_args[1]["count_distant"] is False and m.sight.far == 2
                visibility.assert_not_called()
                with given(map_frame, TRANSIENT_GUARD="true"):
                    scan(101)
                    assert read.call_args[1]["count_distant"] is True
                    visibility.assert_called_once_with(101, 2, 1, True)

            def start_recording(buff, *, count_distant):
                assert not count_distant
                result = decode(buff, count_distant=count_distant)
                m.log = Mock()
                return result

            with given(map_frame, _livox_scan=start_recording):
                scan(102)
                visibility.assert_called_with(102, 2, 1, False)
                m.log.row.assert_any_call("v1", 102, 2, 1, "clear", "watch")
            scan(103)
            visibility.assert_called_with(103, 2, 1, False)
            m.log = None
            scan(104)
            assert visibility.call_count == 3


def test_transient_bad_returns_keep_reflectivity_aligned_and_duplicates_are_ignored():
    msg = wire(100, [[1, 0, 0], [0, np.nan, 0], [0, 0, 5]], reflectivity=[2, 4, 6])
    _, xyz, r = map_frame.livox_xyz(msg._buff, True)
    assert xyz.tolist() == [[1, 0, 0], [0, 0, 5]] and r.tolist() == [2, 6]
    with a_node() as (m, dev):
        m.on_scan(msg)
        last = m.scan_mono
        dev.go(0.5)
        for _ in range(10):
            m.on_scan(msg)
        assert m.scan_mono == last and m.scans == 1 and m.sight.n == 1


def imu_sample(t, g=9.81, rate=0.0):
    msg = Imu()
    msg.header.stamp = rospy.Time.from_sec(t)
    msg.linear_acceleration.z, msg.angular_velocity.z = g, rate
    return msg


def test_imu_scales_the_first_accepted_sample_once_in_g_or_si():
    for unit, scale in ((1., map_frame.G), (9.81, 1.)):
        with a_node(tunnel=False) as (m, dev):
            shake, steps = [], []
            m.shake.add = shake.append
            m.paces.add = lambda t, accel: steps.append(accel)
            for i in range(99):
                m.on_imu(imu_sample(dev.t + i / 200, unit))
            assert not shake and not steps and m.imu_scale is None
            msg = imu_sample(dev.t + 99 / 200, .8 * unit)
            a = msg.linear_acceleration
            a.x, a.y = .3 * unit, -.4 * unit
            m.on_imu(msg)
            assert m.imu_scale == scale
            assert shake == steps == [scale * math.sqrt(a.x*a.x + a.y*a.y + a.z*a.z)]
            assert tuple(m.car.up) == (a.x * scale, a.y * scale, a.z * scale)


def test_imu_rejects_nonfinite_values_on_every_axis_before_accepting_the_stamp():
    with a_node(tunnel=False) as (m, dev):
        t = dev.t
        accepted = 0
        for field in ("linear_acceleration", "angular_velocity"):
            for axis in "xyz":
                for bad in (math.nan, math.inf, -math.inf):
                    t += .005
                    msg = imu_sample(t)
                    setattr(getattr(msg, field), axis, bad)
                    m.on_imu(msg)
                    assert len(m._norms) == accepted
                    # An invalid message must not consume the next good sample's stamp.
                    m.on_imu(imu_sample(t))
                    accepted += 1
                    assert len(m._norms) == accepted


def test_imu_rejects_duplicates_and_invalid_values_before_any_learning():
    with a_node() as (m, dev):
        for _ in range(120):
            m.on_imu(imu_sample(100))
        assert len(m._norms) == 1 and m.imu_scale is None
        dev.go(2.0)
        before = (m.imu_t, m.gyro.q, m.shake.now, len(m.gyro.hist), m.pace_due)
        for _ in range(200):
            m.on_imu(imu_sample(m.imu_t, 40, 4))
        m.on_imu(imu_sample(m.imu_t-0.01, 40, 4))
        m.on_imu(imu_sample(m.imu_t+0.005, float("nan")))
        m.on_imu(imu_sample(m.imu_t+0.01, rate=float("inf")))
        assert before == (m.imu_t, m.gyro.q, m.shake.now, len(m.gyro.hist), m.pace_due)
        dev.go(0.5)
        assert math.isfinite(m.shake.now) and all(map(math.isfinite, m.gyro.q))


def test_imu_freeze_stops_restart_extrapolation_and_old_heading_hint():
    with a_node() as (m, dev):
        dev.go(7.0, v=(1.0, 0.0))
        dev.go(1.5, v=(1.0, 0.0), lio=False)
        assert m.bridge and m.bridge.get("going") and m.bridge["v"]
        m.bridge["tunnel"] = True
        for i in range(10):
            dev.clock.t += 0.1
            for j in range(20):
                m.on_imu(imu_sample(m.imu_t, 9.81+3*(-1)**j))
            m.tick()
            if i == 3:
                stopped = dev.shown()[1:4]
        assert dev.shown()[1:4] == stopped
        assert not m.bridge["climb"] and not m.bridge["v"] and not m.bridge.get("going")
        assert sight_says(m)["quality"]["reason"] == "imu"
        # Even when buffered data resumes with no sensor time gap,
        # there must be no catch-up motion or stale tunnel direction.
        dev.go(0.5, v=(1.0, 0.0), lio=False)
        assert dev.shown()[1:4] == stopped
        dev.restart(yaw0=0.2)
        dev.go(0.5)
        assert not m.bridge and m.way_hint is None


def test_imu_short_tunnel_gap_does_not_reuse_cadence_or_clear_obstruction():
    with a_node() as (m, dev):
        dev.go(7.0, v=(1, 0))
        assert m.pace.period(m.imu_t)
        n, stride = m.paces.n, m.stride.m
        m.fusion.visibility(m.imu_t, 0, 0, True)
        m.in_place = m.tunnel_t = m.imu_t
        m.way_hint = (m.imu_t+6, 0.1)
        # rec08 IMU timestamps jump from 7.7864 to 12.4371. Inject
        # this interval mid-walk, with no gap in callback receipt time.
        dev.t += 4.6507 - 0.005
        dev.go(0.1, lio=False)
        assert m.fusion.view_state == "obstructed"
        assert m.imu_clock.age(dev.clock.t) == -1
        assert m.in_place is m.tunnel_t is m.way_hint is None
        assert m.paces.n == n and m.stride.m == stride and m._pace_at(m.imu_t)[0] == -1
        dev.go(0.2, lio=False)
        assert 0 <= m.imu_clock.age(dev.clock.t) < 300
        assert m._pace_at(m.imu_t)[0] == -1


def test_continuous_level_recovers_after_sensor_clock_reset():
    with a_node(keep_level=True) as (m, dev):
        dev.go(18.)
        assert m.level_t > 110.
        # A single old packet must not reset the cooldown.
        last = m.level_t
        m.on_imu(imu_sample(1.))
        assert m.level_t == last
        dev.t = 1.
        dev.go(.5, lio=False)
        assert m.imu_t < 2. and m.level_t == 0. and m.up is None
        dev.restart()
        dev.go(10.)
        assert m.level_t == 0.  # still collecting a new window
        dev.go(12.)
        assert m.up.has_level_window()
        assert 0. <= dev.shown()[-1] - m.level_t < 1.2


def test_imu_clock_reset_recovers_step_count_without_reusing_old_cadence():
    with a_node() as (m, dev):
        dev.go(7.0, v=(1.0, 0.0))
        assert m.pace.period(m.imu_t) and m.paces.n
        n, stride = m.paces.n, m.stride.m
        dev.t = 1.0
        dev.go(0.5, lio=False)
        assert m.imu_t < 2 and m.gyro.hist[0][0] < 2
        assert m.det._t < 2 and not m.pace.period(m.imu_t)
        assert m.paces.n == n and m.stride.m == stride
        dev.go(3.5, v=(1.0, 0.0), lio=False)
        assert m.paces.n > n + 4 and m.pace.period(m.imu_t)
        assert m.bridge and not m.bridge["v"]


def test_imu_freeze_retracts_smoke_trace_before_the_next_heartbeat():
    with given(map_frame, SMOKE_PDR=True), a_node() as (m, dev):
        dev.go(3.0)
        dev.scans = True
        door, _, _ = into_the_smoke(m, dev)
        fit = ((1, 0, 0, 0, 1, 0), 1.0)
        m.smoke["pdr"] = map_frame.SmokePDR(m.imu_t, quat(0, 0, 0), (0, 0, 0), fit, door)
        dev.go(1.5, v=(1, 0), lio=False)
        assert sight_says(m)["pdr"]["status"] == "estimate"
        last = m.sight_said[0]
        for i in range(4):
            dev.clock.t += 0.1
            m.on_imu(imu_sample(m.imu_t))
            m.tick()
        assert 0 < m.sight_said[0]-last < 1.0
        assert sight_says(m)["pdr"] == {"status": "imu"}
        dev.go(1.2, v=(1, 0), lio=False)
        assert sight_says(m)["pdr"] == {"status": "imu"}
        assert close(dev.shown()[1:4], door)


def test_fusion_quality_is_not_the_sight_or_a_held_pose():
    import io
    from replay_fusion import snapshots

    with a_node() as (m, dev):
        # Real CSV serialization, no on-disk log or retention side effects.
        m.log = map_frame.RideLog.__new__(map_frame.RideLog)
        m.log.f, m.log.t0 = io.StringIO(), None
        m.log.flush = lambda: None
        dev.scans, dev.world = True, room(np.random.default_rng(112), 30000)
        dev.go(4.0)
        assert sight_says(m)["quality"]["level"] == "tracking", sight_says(m)
        dev.go(0.8, lio=False)
        assert sight_says(m)["state"] == "clear"
        assert sight_says(m)["quality"]["reason"] == "no_pose"
        dev.go(0.6, lio=False)
        assert m.bridge and sight_says(m)["quality"]["level"] == "recovering"
        dev.go(0.5, lio=False, imu=False)
        assert sight_says(m)["quality"]["reason"] == "imu"
        counts = snapshots(m.log.f.getvalue().splitlines())
        assert {"tracking", "recovering", "lost"} <= counts.keys()
        m._new_map("fusion regression")
        assert m.fusion.geom_t is None and m.fusion.paced_t is None


def test_smoke_pdr_is_a_separate_trace_and_disappears_on_loss_or_exit():
    with given(map_frame, SMOKE_PDR=True), a_node() as (m, dev):
        dev.scans, dev.world = True, a_yard(np.random.default_rng(45))
        dev.at = (2.0, 4.0, 1.2)
        dev.go(1.0)
        dev.go(9.0, v=(1.1, 0))
        door, _, said = into_the_smoke(m, dev)
        dev.go(5.0, v=(1.1, 0), lio=False)
        msg = sight_says(m)
        assert msg["pdr"]["status"] == "estimate", msg
        path = msg["pdr"]["path"]
        assert len(path) >= 6 and 3 < path[-1][0] - door[0] < 7, path
        assert all(math.dist(p[1:4], door) < 0.3 for p in m.pub_odom.msgs[said:])
        dev.go(2.0, imu=False, lio=False)
        assert sight_says(m)["pdr"] == {"status": "imu"}
        dev.go(1.5, lio=False)
        assert sight_says(m)["pdr"] == {"status": "imu"}
        dev.blind = False
        dev.go(1.2, lio=False)
        assert sight_says(m)["state"] == "finding" and "pdr" not in sight_says(m)
        dev.blind = True
        dev.go(1.0, lio=False)
        assert sight_says(m)["pdr"] == {"status": "unanchored"}


def test_smoke_vertical_is_only_a_warning_and_a_log_even_after_90_seconds():
    from test_smoke_stairs import walk
    from unittest.mock import Mock

    fit = ((1, 0, 0, 0, 1, 0), 1.0)
    def trial(enabled):
        with given(map_frame, SMOKE_STAIRS=enabled):
            p = map_frame.SmokePDR(0, quat(0, 0, 0), (0, 0, 0), fit, (1, 2, 3))
        for i in range(1, 9001):
            p.add(i/100, (0, 0, 9.81), (0, 0, 0), 0)
        for t, up, step in walk(1):
            p.add(90+t, (0, 0, up), (0, 0, 0), 0.3 if step else 0)
        return p

    p, original = trial(True), trial(False)
    assert original.vertical is None and original.report(125) == {"status": "drift"}
    assert (p.x, p.y, p.z, p.q, p.distance) == (original.x, original.y, 3, original.q, original.distance)
    assert p.report(125) == {"status": "vertical"}
    event, = p.vertical.events
    assert event["start"] > 90 and abs(event["dz"] - 3) < 0.25
    with a_node() as (m, dev):
        m.imu_t, m.log, sm = 125, Mock(), {}
        m._log_vertical(sm, p)
        m._log_vertical(sm, p)
        m.log.row.assert_called_once_with("pdr_vertical", 125, event["start"], event["end"],
                                          event["dz"], event["low"], event["high"], event["steps"])


def test_smoke_pdr_no_guess_without_calibration_and_optional_switch():
    for enabled in (True, False):
        with given(map_frame, SMOKE_PDR=enabled), a_node() as (m, dev):
            dev.scans, dev.world = True, a_yard(np.random.default_rng(46))
            dev.go(1.5)
            into_the_smoke(m, dev)
            msg = sight_says(m)
            assert msg["state"] == "blind" and msg.get("pdr") == ({"status": "uncalibrated"} if enabled else None)


def test_smoke_pdr_ignores_a_jolt_tracks_a_bend_and_retires_the_trace():
    fit = ((1, 0, 0, 0, 1, 0), 1.0)
    def trial(tilt):
        return map_frame.SmokePDR(0, quat(0, tilt, math.pi/2), (0, 0, 0.02), fit, (1, 2, 3))
    p = trial(math.radians(80))
    for i in range(1, 21):
        p.add(i/10, (0, 0, 0), (0, 0, 0.02), 0.55 if i == 1 else 0)
    assert p.distance == 0
    for i in range(21, 41):
        p.add(i/10, (0, 0, 0), (0, 0, 0.02), 0.55 if i % 5 == 0 else 0)
    assert abs(p.x - 1) < 0.01 and p.y > 3 and p.z == 3 and p.stop is None
    assert p.report(91) == {"status": "drift"}
    p.distance = 36
    assert p.report(45) == {"status": "drift"}
    p.add(5, (0, 0, 0), (0, 0, 0), 0.55)
    assert p.report(46) == {"status": "imu"}
    p = trial(math.pi)
    p.add(0.1, (0, 0, 0), (0, 0, 0.02), 0.55)
    assert p.report(1) == {"status": "tilt"}


def test_in_smoke_the_pose_is_held_where_the_wearer_went_in_and_point_lio_is_left_alone():
    with a_node() as (m, dev):
        into_the_yard(m, dev, np.random.default_rng(31))
        door, drawn, said = into_the_smoke(m, dev)
        # Two minutes in there: Point-LIO silent, then saying what it likes, then gone and back.
        dev.go(40.0, v=(0.3, 0.8), lio=False, turn=0.05)
        dev.go(40.0, v=(-0.5, 0.2), pose=(300.0, -120.0, -8.0))
        dev.restart(yaw0=1.0)
        dev.go(40.0, v=(0.2, -1.0), turn=-0.03)
        assert m.kills == [], m.kills                   # none was asked to go: the next would see no more
        assert len(m.pub_cloud.msgs) == drawn           # and nothing was drawn
        shown = m.pub_odom.msgs[said:]
        assert len(shown) > 1190                        # a pose ten times a second all the while,
        assert all(math.dist(p[1:4], door) < 0.3 for p in shown), max(math.dist(p[1:4], door) for p in shown)
        assert {p[0] for p in shown} == {m.frame}       # in the same map
        stamps = [p[5] for p in shown]
        assert all(0.05 < b - a < 0.2 for a, b in zip(stamps, stamps[1:]))
        # Turned as the gyro turned it: 40 s at 0.05 rad/s, then 40 s at -0.03.
        assert abs((yaw_of(shown[-1][4]) - yaw_of(shown[0][4]) - 0.8 + math.pi) % (2 * math.pi) - math.pi) < 0.05
        said = sight_says(m)
        assert said["state"] == "blind" and 119 < said["seconds"] < 122 and said["steps"] > 150
        assert said["quality"]["level"] == "lost" and said["quality"]["horizontal"] == "unknown"
        assert math.dist(said["at"], door) < 0.3 and said["walked"] > 50 and said["frame"] == m.frame


def test_out_of_smoke_point_lio_starts_afresh_and_its_map_is_found_in_the_one_drawn_before():
    from unittest.mock import Mock
    with given(map_frame, SMOKE_PDR=True, SMOKE_STAIRS=True), a_node() as (m, dev):
        into_the_yard(m, dev, np.random.default_rng(32))
        door, drawn, _ = into_the_smoke(m, dev)
        # The yard circuit has no straight calibration walk. Supply an
        # independent trace here to test what gets logged when it ends.
        m.smoke["pdr"] = map_frame.SmokePDR(m.imu_t, quat(0, 0, 0), (0, 0, 0),
                                            ((1, 0, 0, 0, 1, 0), 1.0), door)
        dev.go(60.0, v=(0.5, 0.3), lio=False)
        rows = []
        m.log = Mock(t0=0, **{"flush.return_value": None})
        m.log.row = lambda *row: rows.append(row) if row[0].startswith("pdr") else None
        # He comes out 12 m from where he went in, facing another way.
        dev.at, dev.heading = (15.0, 4.0, 1.2), 2.0
        dev.blind = False
        dev.go(0.8, lio=False)
        assert m.smoke["phase"] == "blind" and m.kills == []
        dev.go(0.4, lio=False)
        assert m.smoke["phase"] == "back" and len(m.kills) == 1      # a second of seeing, and Point-LIO is asked to go
        assert sight_says(m)["state"] == "finding"
        assert sight_says(m)["quality"]["level"] == "recovering"
        dev.go(3.0, lio=False)
        dev.restart(yaw0=0.7)
        dev.go(0.5, v=(0.5, 0.0))
        assert m.smoke["phase"] == "join"
        said = len(m.pub_odom.msgs)
        dev.go(7.0, v=(0.5, 0.0))
        assert m.smoke is not None and len(m.pub_cloud.msgs) == drawn     # not looked for yet, nothing drawn,
        assert all(math.dist(p[1:4], door) < 0.3 for p in m.pub_odom.msgs[said:])   # and the pose still held
        dev.go(2.0, v=(0.5, 0.0))
        assert m.smoke is None and len(m.kills) == 1
        assert len([r for r in rows if r[0] == "pdr_end"]) == 1, rows
        anchor, = [r for r in rows if r[0] == "pdr_anchor"]
        # First new pose, not the current position, now 4+ m further on.
        assert 2 < anchor[2] < 5 and math.dist(anchor[3:5], (15.0, 4.0)) < 0.6, anchor
        m.log = None
        assert math.dist(dev.shown()[1:3], dev.at[:2]) < 0.3, (dev.shown()[1:4], dev.at)
        assert abs(dev.shown()[3] - 1.2) < 0.1
        assert abs((yaw_of(dev.shown()[4]) - dev.heading + math.pi) % (2 * math.pi) - math.pi) < math.radians(2)
        # What it saw meanwhile is drawn where it belongs, as one cloud.
        assert drawn < len(m.pub_cloud.msgs) <= drawn + 25
        got = cloud_xyz(m.pub_cloud.msgs[drawn])
        truth = dev.world[np.hypot(dev.world[:, 0] - dev.at[0], dev.world[:, 1] - dev.at[1]) < 20]
        far = [np.abs(truth - g).sum(axis=1).min() for g in got[::50]]
        assert np.percentile(far, 95) < 0.4, np.percentile(far, 95)
        said = sight_says(m)
        assert said["state"] == "clear" and said["last"]["found"], said
        assert abs(said["last"]["off"] - math.dist(dev.at[:2], door[:2])) < 1.0, (said, dev.at)   # how far from the door
        assert 59 < said["last"]["seconds"] < 64
        # And on it goes, in the same map.
        dev.worst = 0.0
        dev.go(10.0, v=(0.0, 1.0))
        assert dev.worst < 0.3 and dev.shown()[0] == m.frame and len(m.pub_cloud.msgs) > drawn + 50


def test_back_in_the_smoke_before_the_map_is_found_the_pose_stays_where_he_first_went_in():
    with a_node() as (m, dev):
        into_the_yard(m, dev, np.random.default_rng(33))
        door, _, _ = into_the_smoke(m, dev)
        dev.go(30.0, v=(0.3, 0.3), lio=False)
        dev.at, dev.blind = (15.0, 4.0, 1.2), False        # a look out of another door,
        dev.go(5.0, lio=False)
        dev.restart(yaw0=-0.4)
        dev.go(3.0)
        assert m.smoke["phase"] == "join" and len(m.kills) == 1
        dev.blind = True                                    # and back in
        dev.go(20.0, v=(-0.3, 0.2), lio=False)
        assert m.smoke["phase"] == "blind" and len(m.kills) == 1
        assert math.dist(dev.shown()[1:4], door) < 0.3
        assert 57 < sight_says(m)["seconds"] < 62           # one stay, counted from the first
        dev.at, dev.blind = (24.0, 8.0, 1.2), False
        dev.go(5.0, lio=False)
        dev.restart(yaw0=2.5)
        dev.go(12.0, v=(-0.4, 0.0))
        assert m.smoke is None and len(m.kills) == 2
        assert math.dist(dev.shown()[1:3], dev.at[:2]) < 0.3, (dev.shown()[1:4], dev.at)


def test_a_point_lio_that_goes_again_before_its_map_is_found_is_not_gone_on_from():
    with a_node() as (m, dev):
        into_the_yard(m, dev, np.random.default_rng(34))
        door, _, _ = into_the_smoke(m, dev)
        dev.go(30.0, v=(0.3, 0.3), lio=False)
        dev.at, dev.blind = (15.0, 4.0, 1.2), False
        dev.go(5.0, lio=False)
        dev.restart(yaw0=1.3)
        dev.go(4.0, v=(0.5, 0.0))
        assert m.smoke["phase"] == "join"
        dev.go(3.0, v=(0.5, 0.0), lio=False)                # it crashed: the watchdog, the memory guard
        assert m.smoke["phase"] == "back" and math.dist(dev.shown()[1:4], door) < 0.3
        dev.restart(yaw0=-2.0)
        dev.go(11.0, v=(0.5, 0.0))
        assert m.smoke is None and math.dist(dev.shown()[1:3], dev.at[:2]) < 0.3, (dev.shown()[1:4], dev.at)


def test_out_of_smoke_where_nothing_was_drawn_a_new_map_is_begun_in_the_end(give_up=60.0):
    with a_node() as (m, dev), given(map_frame, SMOKE_GIVE_UP_S=give_up):
        into_the_yard(m, dev, np.random.default_rng(35))
        name = m.frame
        door, drawn, _ = into_the_smoke(m, dev)
        dev.go(40.0, v=(0.5, 0.5), lio=False)
        # Out by another door, into a street that was never seen.
        rng = np.random.default_rng(36)
        street = np.stack([rng.uniform(200, 260, 20000), np.where(rng.random(20000) < 0.5, 96.0, 104.0)
                           + rng.normal(0, 0.02, 20000), rng.random(20000) * 3.0], axis=1)
        street[::7, 1] = rng.uniform(96, 104, len(street[::7]))
        street[::7, 0] = np.round(street[::7, 0] / 7.0) * 7.0      # and walls across it here and there
        dev.world = street.astype(np.float32)
        dev.at, dev.blind = (210.0, 100.0, 1.2), False
        dev.go(5.0, lio=False)
        dev.restart(yaw0=0.3)
        dev.go(40.0, v=(0.4, 0.0))
        assert m.smoke and m.smoke["phase"] == "join" and m.frame == name
        assert math.dist(dev.shown()[1:4], door) < 0.3 and len(m.pub_cloud.msgs) == drawn   # held, nothing drawn
        assert sight_says(m)["state"] == "finding" and 40 < sight_says(m)["out"] < 48
        dev.go(give_up - 30.0, v=(0.1, 0.0))
        assert m.smoke is None and m.frame != name                 # so long of that: a new map
        dev.go(5.0, v=(0.4, 0.0))
        assert dev.shown()[0] == m.frame and len(m.pub_cloud.msgs) > drawn
        assert sight_says(m)["state"] == "clear" and not sight_says(m)["last"]["found"]


def test_a_place_like_another_is_not_taken_for_it():
    # Two yards alike, 60 m apart, both walked about: what is seen in either fits both.
    with a_node() as (m, dev):
        rng = np.random.default_rng(37)
        into_the_yard(m, dev, rng)
        dev.world = np.concatenate([dev.world, a_yard(rng, (0.0, 60.0))])
        dev.go(20.0, v=(0.0, 3.0))                          # from the door of the one over to the other,
        dev.at = (dev.at[0], dev.at[1], 1.2)
        dev.go(8.0, v=(0.0, -1.0))
        dev.go(2.0, v=(-1.0, 0.0))
        round_the_yard_from = dev.at
        assert math.dist(round_the_yard_from[:2], (4.0, 64.0)) < 0.5
        dev.go(14.0, v=(1.0, 0.0))
        dev.go(8.0, v=(0.0, 1.0))
        dev.go(12.0, v=(-1.0, 0.0))
        dev.go(10.0, v=(0.0, -3.0))                         # and back to between the two
        assert m.smoke is None and dev.worst < 0.05 and m.kills == []
        door, drawn, _ = into_the_smoke(m, dev)
        dev.go(60.0, v=(0.5, 0.5), lio=False)               # 60 m of smoke: either is within reach
        dev.at, dev.blind = (15.0, 64.0, 1.2), False        # out in the second, at the place (15, 4) is in the first
        dev.go(5.0, lio=False)
        dev.restart(yaw0=0.9)
        dev.go(30.0, v=(0.0, 0.0))
        assert m.smoke and m.smoke["phase"] == "join"       # 30 s, three looks: not told apart, not laid on either
        assert math.dist(dev.shown()[1:4], door) < 0.3 and len(m.pub_cloud.msgs) == drawn


def test_without_the_smoke_switch_it_is_a_restart_like_any_other():
    with a_node(smoke=False) as (m, dev):
        into_the_yard(m, dev, np.random.default_rng(38))
        dev.blind = True
        dev.go(30.0, v=(0.3, 0.3), lio=False)
        assert m.smoke is None and m.sight.blind and len(m.kills) >= 1
        assert sight_says(m)["state"] == "blind"            # said all the same


def test_blind_with_no_map_yet_holds_nothing():
    with a_node() as (m, dev):
        dev.scans, dev.blind, dev.world = True, True, a_yard(np.random.default_rng(39))
        dev.go(10.0, lio=False)
        assert m.sight.blind and m.smoke is None and m.pub_odom.msgs == []
        assert sight_says(m)["state"] == "blind" and "at" not in sight_says(m)


@contextlib.contextmanager
def a_ros_node(answers=True):
    """A node as the master knows it: an XML-RPC server that is asked to shut down (said: who asked, and why).
    answers=False: one that takes the call and says nothing."""
    import socket
    import threading
    import time
    from xmlrpc.server import SimpleXMLRPCServer
    said = []
    if answers:
        server = SimpleXMLRPCServer(("127.0.0.1", 0), logRequests=False)
        server.register_function(lambda who, why: said.append((who, why)) or (1, "shutdown", 0), "shutdown")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port, stop = server.server_address[1], server.shutdown
    else:
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port, stop = server.getsockname()[1], server.close

    class Master:
        def __init__(self, caller):
            pass

        def lookupNode(self, name):
            if name != "/laserMapping":
                raise node_kill.rosgraph.MasterError("unknown node [%s]" % name)
            return "http://127.0.0.1:%d/" % port

    old = node_kill.rosgraph.Master, node_kill.WAIT_S
    node_kill.rosgraph.Master, node_kill.WAIT_S = Master, 0.3
    try:
        yield said
    finally:
        node_kill.rosgraph.Master, node_kill.WAIT_S = old
        stop()


def test_point_lio_is_asked_to_shut_down_from_this_process():
    with a_ros_node() as said:
        assert map_frame.kill_node("/laserMapping").startswith("http://127.0.0.1:")
        assert len(said) == 1 and said[0][1] == "restart"


def test_a_node_the_master_does_not_know_is_not_running_and_nothing_is_asked():
    with a_ros_node() as said:
        assert map_frame.kill_node("/replay/lio") is None
        assert said == []


def test_a_node_that_does_not_answer_is_not_waited_for_for_ever():
    import time
    with a_ros_node(answers=False):
        began = time.monotonic()
        map_frame.kill_node("/laserMapping")
        assert 0.2 < time.monotonic() - began < 2.0


def test_ride_heading_prefers_last_outside_pose_and_handles_short_histories():
    m = MapFrame.__new__(MapFrame)
    m.leaving, m.out_m = None, CAR_OUT_M
    now = quat(0.0, 0.0, 0.0)
    last = {"off": now, "stamp": rospy.Time.from_sec(45.0)}
    cutoff = 40.0 - map_frame.BEFORE_CAR_S
    inside, outside = m.out_m, m.out_m + 1.0

    def since(*poses):
        m.q_hist = collections.deque((t, now, reach) for t, reach in poses)
        return m._orientation_for_ride(40.0, last)[1]

    assert since() == 45.0
    assert since((cutoff, outside), (40.0, inside), (41.0, outside)) == cutoff
    assert since((cutoff - 1, outside), (40.0, inside), (41.0, outside)) == 40.0
    assert since((39.0, outside), (40.0, outside)) == 40.0
    assert since((41.0, outside), (42.0, inside)) == 41.0
    assert since((41.0, inside), (42.0, inside)) == 42.0
    assert since((39.0, outside), (cutoff - 1, inside), (40.0, inside)) == 39.0


def test_what_point_lio_turned_before_a_ride_is_said_the_short_way_round():
    """The two orientations a fraction of a degree apart, one of them the other sign of the same turn (q and -q):
    the log said "+358.3°"."""
    said = []
    m = MapFrame.__new__(MapFrame)
    m.tunnel = map_frame.Tunnel()
    m.leaving, m.out_m = None, CAR_OUT_M
    now = quat(0.0, 0.0, 1.0)
    before = tuple(-c for c in quat(0.0, 0.0, 1.0 + math.radians(1.7)))
    m.q_hist = [(10.0, before, 9.0)]
    old = rospy.loginfo
    rospy.loginfo = lambda fmt, *a: said.append(fmt % a)
    try:
        q, since = m._orientation_for_ride(12.0, {"off": now, "stamp": rospy.Time.from_sec(12.0)})
    finally:
        rospy.loginfo = old
    assert since == 10.0 and (close(q, before, 1e-6) or close(q, tuple(-c for c in before), 1e-6))
    assert len(said) == 1 and "turned -1.7°" in said[0], said



# ── A tunnel: nothing the lidar sees says how far along it the device is ──────────

def a_tunnel(rng, length=160.0, width=9.0, n=160000, niches=0.0):
    """Points on the walls, floor and roof of a tunnel along x from x = -20, the floor at 0 and the roof at 5 m.
    niches: every so many metres a wall 1.5 m out from either side, as a street has doorways."""
    x = rng.uniform(-20.0, length - 20.0, n)
    side = np.where(rng.random(n // 4) < 0.5, 0.5, -0.5) * width
    parts = [np.column_stack([x[:n // 4], side, rng.uniform(0.0, 5.0, n // 4)]),
             np.column_stack([x[n // 4:n // 2], -side, rng.uniform(0.0, 5.0, n // 4)]),
             np.column_stack([x[n // 2:3 * n // 4], rng.uniform(-0.5, 0.5, n // 4) * width, np.zeros(n // 4)]),
             np.column_stack([x[3 * n // 4:], rng.uniform(-0.5, 0.5, n - 3 * n // 4) * width, np.full(n - 3 * n // 4, 5.0)])]
    if niches:
        for at in np.arange(-20.0 + niches / 2, length - 20.0, niches):
            for sign in (1.0, -1.0):
                k = int(n * niches / length / 6)
                parts.append(np.column_stack([np.full(k, at), sign * (0.5 * width - rng.uniform(0.0, 1.5, k)),
                                              rng.uniform(0.0, 5.0, k)]))
    return np.concatenate(parts)


def paced(m, t, way, laid=2.0, v=(1.3, 0.0, 0.0)):
    """Point-LIO on the scan it has just matched (tunnel_hold.hpp): what it laid, and which way it has the wearer going."""
    said = map_frame.TwistStamped()
    said.header.stamp = rospy.Time.from_sec(t)
    said.twist.linear.x, said.twist.linear.y, said.twist.linear.z = v
    said.twist.angular.x, said.twist.angular.y = laid, way
    m.on_paced(said)


def told(m):
    """What Point-LIO was last told: (in a tunnel, the steps' speed, which way he was going or None)."""
    said = m.pub_pace.msgs[-1].twist
    return said.angular.x > 0.5, said.linear.x, said.angular.y if said.angular.y > -9.0 else None


def test_fusion_pace_watch_and_active_filter_inputs_are_separate():
    from unittest.mock import Mock, patch

    with a_node() as (m, dev):
        dev.world, dev.scans = a_tunnel(np.random.default_rng(37)), True
        dev.go(9.0, v=(1.3, 0.0))
        t = m.imu_t
        base = m._pace_at(t)
        assert base[0] > 1.2 and m._in_tunnel(t)
        for j in range(13):
            stamp = t-6+j/2
            m.fusion.walk.observe(stamp, True, base[0]-0.15)
        m.fusion.surfaces(t, 0.03, 10)
        paced(m, t, 0.0)
        for mode in ("watch", "false", "typo"):
            with given(map_frame, ADAPTIVE_PACE=mode):
                assert m._pace_measurement(t) == base
        walk = m.fusion.walk
        with given(map_frame, ADAPTIVE_PACE="watch"), given(m, log=None), \
                patch.object(walk, "measure", wraps=walk.measure) as measure:
            assert m._pace_measurement(t) == base
            measure.assert_not_called()
            with given(m, log=Mock()):
                assert m._pace_measurement(t) == base
                m.log.row.assert_called_once()
                row = m.log.row.call_args[0]
                assert row[:6] == ("f2", t, "walk", "watch", base[0], base[1])
            assert m._pace_measurement(t) == base
            measure.assert_called_once()
        with given(map_frame, ADAPTIVE_PACE="true"), given(m, log=None):
            speed, sigma, most = m._pace_measurement(t)
            assert base[0]-0.1 <= speed < base[0] and sigma > base[1] and most == base[2]
            assert row[6:8] == (speed, sigma)
            assert m._pace_at(t) == base  # restart extrapolation unchanged
            m.in_place = t
            assert m._pace_measurement(t) == (0., 0.1, 3.)
            m.in_place = None
            dev.go(0.1, v=(1.3, 0.0))
            assert m.pub_pace.msgs[-1].twist.linear.y > base[1]
            m.tunnel.inside = False
            assert m._pace_measurement(m.imu_t) == m._pace_at(m.imu_t)


def test_in_a_tunnel_point_lio_is_told_what_the_steps_say():
    with a_node() as (m, dev):
        rng = np.random.default_rng(3)
        dev.world, dev.scans = a_tunnel(rng), True
        dev.go(1.0)
        assert told(m)[0] is False and told(m)[1] == -1.0    # five scans looked at, two a second: not yet
        dev.go(4.0)
        tunnel, speed, hint = told(m)
        assert tunnel and speed == 0.0 and hint is None and m.tunnel.median < 0.03, (told(m), m.tunnel.median)
        assert sight_says(m)["quality"]["level"] == "limited"  # no filter feedback in this stub
        assert m.pub_pace.msgs[-1].twist.linear.y == map_frame.Pace.STILL_SIGMA[0]
        # Ten times a second, stamped as the IMU is.
        assert 9 <= sum(1 for msg in m.pub_pace.msgs if msg.header.stamp.to_sec() > dev.t - 1.0) <= 11
        # He walks: two steps a second, a stride each.
        dev.go(6.0, v=(1.3, 0.0))
        tunnel, speed, hint = told(m)
        assert tunnel and abs(speed - map_frame.STRIDE_M / 0.5) < 0.05 and hint is None, told(m)
        # Out into a street with doorways either side: the lidar holds the pose, and Point-LIO is left to it.
        dev.world = a_tunnel(rng, niches=6.0)
        dev.go(4.0, v=(1.3, 0.0))
        assert told(m)[0] is False and m.tunnel.median > map_frame.Tunnel.OUT, m.tunnel.median
    # MAP_TUNNEL_HOLD=false: it is told nothing.
    with a_node(tunnel=False) as (m, dev):
        dev.world, dev.scans = a_tunnel(np.random.default_rng(3)), True
        dev.go(6.0)
        assert m.pub_pace is None and not m.tunnel.inside


def test_open_revisit_only_logs_fresh_open_views_without_changing_the_map():
    import io
    from types import SimpleNamespace

    node = MapFrame.__new__(MapFrame)
    node.boot, node.gen, node.inst = 123, 0, 1
    node.log = map_frame.RideLog.__new__(map_frame.RideLog)
    node.log.f, node.log.t0 = io.StringIO(), None
    node.open_height = map_frame.OpenHeight()
    node.open_revisit = None
    node.T = IDENTITY
    node.bridge = node.smoke = node.ride_z0 = node.leaving = node.refit = node.fresh = None
    node.lost = node.late_step = False
    node.sight = SimpleNamespace(blind=False)
    node.fusion = map_frame.Fusion()
    node.tunnel = map_frame.Tunnel()
    node.imu_t = node.tunnel_t = 10.
    node.reach_t, node.reach = 9., 14.
    node.fusion.surfaces(10., .5, 20)
    node._log_open_revisit(10., (0., 0., 0.), 0.)
    assert node.open_revisit is None  # stale reach
    node.reach_t = node.imu_t = 12.
    node._log_open_revisit(12., (0., 0., 0.), 0.)
    assert node.open_revisit is None  # stale geometry
    node.fusion.surfaces(12., .5, 20)
    node.tunnel.inside, node.tunnel_t = True, 12.
    node._log_open_revisit(12., (0., 0., 0.), 0.)
    assert node.open_revisit is None
    node.tunnel.inside = False
    for k in range(201):
        t = k/4
        node.reach_t = node.imu_t = 20.+t
        node.fusion.surfaces(node.imu_t, .5, 20)
        node._log_open_revisit(node.imu_t, (min(t, 50-t), 0., 0.), -.02*t)
    rows = [r.split(",") for r in node.log.f.getvalue().splitlines() if r.startswith("open_z1,")]
    assert rows[-1][2:4] == [node.frame, "1"]
    assert list(map(float, rows[-1][4:])) == [50., 0., 0., -1., 1.]
    assert node.T == IDENTITY and not node.open_height.risk
    node.ride_z0 = 0.
    node._log_open_revisit(70., (0., 0., 0.), -1.)
    assert node.open_revisit is None


def test_tunnel_height_conflict_is_reported_and_replayed_without_steering():
    import io
    from replay_fusion import snapshots

    with given(map_frame, TUNNEL_RETURN=True), a_node(keep_level=True) as (m, dev):
        dev.go(2.0)
        m.log = map_frame.RideLog.__new__(map_frame.RideLog)
        m.log.f, m.log.t0 = io.StringIO(), None
        m.log.flush = lambda: None
        t = m.imu_t
        m.tunnel.inside = True
        for i in range(401):
            m.tunnel_t = t-80+i/10
            m._tunnel_height(m.tunnel_t, (i/10, 0, 0))
        m.T = expected = (IDENTITY[0], (0, 0, 0.9))
        for i in range(201):
            m.tunnel_t = t-20+i/10
            m._tunnel_height(m.tunnel_t, (i/10, 1, 0))
        assert m.T == expected and m.return_height.check.conflict
        m.on_scan(wire(t, np.tile([4., 0., 0.], (5000, 1))))
        m.fusion.surfaces(t, 0.04, 20)
        m.fusion.feedback(t, 2, True)
        control = m._evidence(dev.clock.t, "clear")
        assert control.conflict == 0 and map_frame.decide(control).reason == "axis"
        m.tick()
        q = sight_says(m)["quality"]
        assert q["reason"] == "height_conflict" and q["vertical"] == "unknown"
        assert q["horizontal"] == "steps" and m.T == expected
        rows = m.log.f.getvalue().splitlines()
        assert any(row.startswith("g2,") and row.endswith(",1") for row in rows)
        assert snapshots(rows) == {"limited": 1}
        m.tunnel.inside = False
        m.tick()
        assert sight_says(m)["quality"]["reason"] != "height_conflict"
        m._new_map("new height reference")
        assert not m.return_height.check.conflict


def test_tunnel_height_moves_the_frame_only_on_a_supported_return():
    import io
    from height_graph import segments

    with given(map_frame, TUNNEL_RETURN=True), a_node(keep_level=True) as (m, dev):
        m.log = map_frame.RideLog.__new__(map_frame.RideLog)
        m.log.f, m.log.t0 = io.StringIO(), None
        m.tunnel.inside = True
        for i in range(601):
            m.tunnel_t = i/10
            m._tunnel_height(i/10, (i/10, 0, 0))
        assert m.T == IDENTITY
        m.T = (IDENTITY[0], (8, 7, -0.8))
        for i in range(501):
            m.tunnel_t = 70+i/10
            m._tunnel_height(70+i/10, (60-i/10, 1, 0))
        assert m.T[0] == IDENTITY[0] and m.T[1][:2] == (8, 7) and abs(m.T[1][2]) < 0.15
        previous = m.T
        m.tunnel.inside = False
        m._tunnel_height(120.1, (9.9, 1, 0))
        assert m.T == previous
        m._new_map("new raw coordinate system")
        assert not m.return_height.track and not m.return_height.matches
        m.tunnel.inside, m.tunnel_t = True, 125.
        m._tunnel_height(125., (0, 0, 0))
        (first, keys), (second, restarted) = list(segments(m.log.f.getvalue().splitlines()))
        assert first != second and len(restarted) == 1
        assert len(keys) == 112 and abs(keys[-1].z - previous[1][2]) < 1e-6
        links = [p for p in keys if p.ref != p.t]
        assert links and all(p.ref < p.t-30 and p.dz == 0 for p in links)
    for enabled, level in [(True, False), (False, True)]:
        with given(map_frame, TUNNEL_RETURN=enabled), a_node(keep_level=level) as (m, dev):
            m.tunnel.inside, m.tunnel_t = True, 50
            m._tunnel_height(50, (5, 0, 0))
            assert not m.return_height.track


def test_marching_in_place_in_a_tunnel_does_not_push_the_filter_or_the_restart():
    with a_node() as (m, dev):
        dev.world = a_tunnel(np.random.default_rng(27))
        dev.scans = dev.texture = True
        dev.go(8.0, march=True)
        assert m.paces.n >= 12 and m.pace.say(dev.t, m.shake.now)[0] > 1.2
        assert told(m) == (True, 0.0, None), told(m)
        assert m._by_steps(m.last, (1.4, 0.0)) is None
        assert not m.stride.matches
        dev.go(5.0, v=(1.2, 0.0))
        assert told(m)[1] > 1.0
        m._new_map("change wearer")
        assert not m.motion.scans and m.in_place is None and not m.stride.matches


def test_gait_guard_recognises_relative_direction_only_when_tracking():
    import io

    for mode in ("watch", "true"):
        with given(map_frame, GAIT_GUARD=mode), a_node() as (m, dev):
            m.log = map_frame.RideLog.__new__(map_frame.RideLog)
            m.log.f, m.log.t0 = io.StringIO(), None
            m.log.flush = lambda: None
            dev.scans, dev.world = True, room(np.random.default_rng(137), 18000)
            dev.at = (1., 2., 1.2)
            dev.go(10., v=(1., 0.))
            assert m.gait_profile.state == "walk", sight_says(m)
            dev.go(5., v=(-1., 0.))
            assert m.gait_profile.state == "reverse"
            assert (mode+",reverse,") in m.log.f.getvalue()
            assert (m.stride.w is None) == (mode == "true")
            dev.go(5., march=True)
            assert m.gait_profile.state == "steps_no_travel"
            dev.scans = False
            dev.go(1.0, v=(1., 0.))
            assert m.gait_profile.state == "unknown"
            m._new_map("new wearer")
            assert m.gait_profile.reference is None


def test_the_wearers_stride_is_not_learned_from_a_sliding_tunnel_pose():
    with a_node() as (m, dev):
        rng = np.random.default_rng(4)
        dev.world, dev.scans = a_tunnel(rng, niches=6.0), True
        dev.go(5.0)
        assert m.pace.stride == map_frame.STRIDE_M
        dev.go(45.0, v=(1.0, 0.0))                 # two steps a second: half a metre each
        assert abs(m.pace.stride - 0.5) < 0.03, m.pace.stride
        # In the tunnel Point-LIO goes by the steps itself, and slides besides: nothing is learned of it.
        dev.world = a_tunnel(rng)
        dev.go(5.0, v=(1.0, 0.0))
        assert m.tunnel.inside
        found = len(m.stride.found)
        dev.go(30.0, v=(1.6, 0.0))
        assert len(m.stride.found) == found and abs(m.pace.stride - 0.5) < 0.03
        assert abs(told(m)[1] - m.pace.stride / 0.5) < 0.05, told(m)


def test_in_a_tunnel_a_held_pose_is_walked_on_by_the_steps_the_way_the_wearer_was_going():
    with a_node() as (m, dev):
        dev.world, dev.scans = a_tunnel(np.random.default_rng(5)), True
        dev.go(20.0)
        dev.go(10.0, v=(1.3, 0.0))
        assert m.tunnel.inside and close(dev.shown()[1:3], (13.0, 0.0), 1e-6)
        # Point-LIO's pose slides back under him at 2.5 m/s, as it did on the walk recorded, then leaves.
        # It still has him going the way he went in (tunnel_hold.hpp, Way).
        slid = [13.0, 0.0, 1.2]
        for i in range(30):
            slid[0] -= 0.25
            paced(m, dev.t, 0.0)
            dev.go(0.1, v=(1.3, 0.0), pose=tuple(slid))
        assert m.bridge is None
        for i in range(8):
            slid[0] -= 30.0
            paced(m, dev.t, 0.0)
            dev.go(0.1, v=(1.3, 0.0), pose=tuple(slid))
        b = m.bridge
        assert b and m.kills and b["tunnel"]
        # Carried on forwards at the steps' speed: not backwards at 2.5 m/s, which is what the poses said.
        assert abs(b["v"][0] - map_frame.STRIDE_M / 0.5) < 0.05 and abs(b["v"][1]) < 1e-6, b["v"]
        x0 = dev.shown()[1]
        dev.go(2.5, v=(1.3, 0.0), lio=False)
        assert 2.8 < dev.shown()[1] - x0 < 3.6 and m.tunnel.inside, (x0, dev.shown())   # still a tunnel meanwhile
        # The new Point-LIO has him standing, and nothing it sees says which way he goes: it is told, in its own frame.
        dev.restart(yaw0=2.0)
        dev.go(0.5, v=(1.3, 0.0))
        assert m.bridge is None and m.joins == 1
        tunnel, speed, hint = told(m)
        assert tunnel and speed > 1.2 and hint is not None, told(m)
        assert abs((hint + 2.0 + math.pi) % (2 * math.pi) - math.pi) < 0.02, hint
        dev.go(map_frame.WAY_HINT_S, v=(1.3, 0.0))
        assert told(m)[2] is None and told(m)[0]


def test_one_standing_in_a_tunnel_is_held_where_he_stands():
    with a_node() as (m, dev):
        dev.world, dev.scans = a_tunnel(np.random.default_rng(6)), True
        dev.go(20.0)
        dev.go(10.0, v=(1.3, 0.0))
        dev.go(5.0)                                   # at his work
        assert told(m)[:2] == (True, 0.0)
        # Point-LIO's pose leaves all the same.
        far = [13.0, 0.0, 1.2]
        for i in range(10):
            far[0] += 30.0
            paced(m, dev.t, map_frame.NO_HINT, laid=1.0)
            dev.go(0.1, pose=tuple(far))
        assert m.bridge and m.bridge["v"] is None
        dev.go(3.0, lio=False)
        assert close(dev.shown()[1:3], (13.0, 0.0), 0.3), dev.shown()
        dev.restart(yaw0=1.0)
        dev.go(2.0)
        assert m.bridge is None and told(m)[2] is None   # and the new one is told no way: he may set off either


def test_in_a_tunnel_the_walls_drawn_before_are_not_fitted_to():
    # As test_the_walls_drawn_before_put_right_what_the_walking_on_got_wrong, but the scans are a tunnel's:
    # its walls fit as well anywhere along it, and the frame is left where the steps have it.
    with a_node() as (m, dev):
        in_the_lobby(m, dev, np.random.default_rng(9))
        dev.restart(yaw0=0.4)
        dev.go(0.5, v=(-0.2, 0.1))
        off = math.dist(dev.shown()[1:3], dev.off()[:2])
        assert m.joins == 1 and 1.4 < off < 2.0, off
        m.tunnel.inside = True
        dev.go(9.0, v=(-0.2, 0.1))
        assert m.leaving is None
        assert abs(math.dist(dev.shown()[1:3], dev.off()[:2]) - off) < 0.1, (off, dev.off(), dev.shown())
        dev.go(25.0, v=(0.0, 0.0))
        assert m.refit is None and abs(math.dist(dev.shown()[1:3], dev.off()[:2]) - off) < 0.1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
