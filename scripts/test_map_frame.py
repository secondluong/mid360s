"""Frame arithmetic of map_frame. Needs rospy + numpy, so run it in the container:

    docker exec myview-lidar-bridge-ros bash -c \
      'source /opt/ros/noetic/setup.bash && cd /opt/myview-relay/scripts && python3 test_map_frame.py'
"""

import math

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2, PointField

from map_frame import (FLOOR_WIDE_DEG, IDENTITY, Floor, Gyro, MapFrame, Plumb, find_floor, heading_off, move_cloud,
                       move_point, q_inv, q_mul, q_turn, shift_frame, tie_frames, turn_frame, turn_of, wall_cells)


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
    m.T = IDENTITY
    m._back_on_floor(floor, off.astype(np.float32), tuple(was))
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
    m.T, m.bridge, m.ride_z0, m.arriving, m.floors = IDENTITY, None, None, None, []
    m.z_out, m.late_step = None, 0.0
    m.last = {"x": 3.0, "y": 4.0, "z": z}
    return m


def walked(m, xyz, z):
    """What on_cloud does with a cloud once it is published."""
    m.last["z"] = z
    m._floor_at(z).add(xyz, z)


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
    m.last.update(q=(0.0, 0.0, 0.0, 1.0), stamp=rospy.Time(5.0), child="body")
    m._kill_lio = lambda: None
    m._ride_started(6.0)
    assert m.ride_z0 == m.last["z"] and m.late_step == 0.0


def carried(plumb, slope, seconds, speed_up=0.0, t0=100.0):
    """Feed plumb a walk in a map where a level floor falls by slope (m/m along
    x, y): the device turning and nodding as it goes, stepping at 1.7 Hz, and
    gaining speed_up m/s along x over the walk. Returns where it ends."""
    n = math.sqrt(slope[0] ** 2 + slope[1] ** 2 + 1)
    up = (slope[0] / n, slope[1] / n, 1 / n)             # which way is up, in the map
    w, step = 2 * math.pi * 1.7, 2.0                     # the steps: 2 m/s² back and forth
    push = speed_up / seconds
    at = (0.0, 0.0)
    for i in range(int(seconds * 200) + 1):
        t = i / 200
        q = quat(0.15 * math.sin(3 * t), 0.2 * math.cos(2 * t), 0.5 * t)   # body in the map
        if i % 20 == 0:
            at = (0.3 * t + push * t * t / 2 - step / w / w * math.sin(w * t), -step / w / w * math.cos(1.3 * w * t) / 1.69)
            plumb.add_pose(t0 + t - 0.05, *at)           # stamped a little behind the IMU, as they are
        f = (9.81 * up[0] + push + step * math.sin(w * t), 9.81 * up[1] + step * math.cos(1.3 * w * t), 9.81 * up[2])
        plumb.add(t0 + t, q, *move_point((q_inv(q), (0.0, 0.0, 0.0)), *f))
    return at


def test_the_accelerometer_says_how_the_map_is_tilted():
    for slope in ((0.04, -0.015), (-0.06, 0.07), (0.0, 0.0)):
        plumb = Plumb(100.0)
        carried(plumb, slope, 10.0)
        got = plumb.slope()
        # To 0.35°: the steps do not average out of a window that ends in the middle of one.
        assert got is not None and math.hypot(got[0] - slope[0], got[1] - slope[1]) < 0.006, (slope, got)
    # Walking off from a standstill is not a tilt: 1.5 m/s gained in 8 s would read as 1.1°.
    plumb = Plumb(100.0)
    carried(plumb, (0.0, 0.0), 8.0, speed_up=1.5)
    got = plumb.slope()
    assert math.hypot(*got) < 0.006, got
    raw = [sum(r[k] for r in plumb.rows) / sum(r[5] for r in plumb.rows) for k in (2, 4)]
    assert raw[0] / raw[1] > 0.015, raw
    # Only the last seconds count, and too few say nothing.
    plumb = Plumb(100.0)
    carried(plumb, (0.0, 0.0), 30.0)
    assert len(plumb.rows) == Plumb.MAX_S
    plumb = Plumb(100.0)
    carried(plumb, (0.04, 0.0), Plumb.SKIP_S + Plumb.MIN_S - 1.0)
    assert plumb.slope() is None
    # Nor do samples without a pose near them: a Point-LIO that has stopped talking.
    plumb = Plumb(100.0)
    plumb.add_pose(100.0, 0.0, 0.0)
    plumb.add(103.0, (0.0, 0.0, 0.0, 1.0), 0.0, 0.0, 9.81)
    assert plumb.slope() is None and not plumb.rows


def test_a_frame_tied_tilted_is_levelled_where_the_device_stands():
    # The pose a ride began with was pitched and rolled a few degrees more than
    # the device was; the new instance, level in itself, was tied to it.
    lean = q_turn((math.radians(1.5), math.radians(-4.0), 0.0))
    here = (12.0, -3.0, 9.4)
    T = tie_frames(here, q_mul(lean, quat(0.0, 0.0, 2.1)), (0.5, 0.2, 0.1), quat(0.0, 0.0, 0.3))
    floor = [(0.5 + dx, 0.2 + dy, 0.1) for dx, dy in ((10.0, 0.0), (0.0, 10.0), (-7.0, 4.0))]   # level, in truth
    assert max(abs(move_point(T, *p)[2] - here[2]) for p in floor) > 0.6
    # In that frame up is the lean's z axis, which is what the accelerometer reads there.
    up = move_point((lean, (0.0, 0.0, 0.0)), 0.0, 0.0, 1.0)
    m = bare_node(9.4)
    m.T = T
    plumb = Plumb(100.0)
    carried(plumb, (up[0] / up[2], up[1] / up[2]), 9.0, speed_up=0.8)
    m._level(plumb, (0.5, 0.2, 0.1))
    assert close(move_point(m.T, 0.5, 0.2, 0.1), here)
    assert max(abs(move_point(m.T, *p)[2] - here[2]) for p in floor) < 0.04, [move_point(m.T, *p) for p in floor]
    assert abs(yaw_of(m.T[0]) - yaw_of(T[0])) < math.radians(0.2)
    # A level one stays as it is, and so does any frame the accelerometer has said too little about.
    for slope, seconds in (((0.0, 0.0), 9.0), ((0.07, 0.0), 3.0)):
        m.T = T
        plumb = Plumb(100.0)
        carried(plumb, slope, seconds)
        m._level(plumb, (0.5, 0.2, 0.1))
        assert close(m.T[0], T[0], 2e-3) and close(m.T[1], T[1], 0.03), (slope, m.T, T)
    # Nor is a tilt believed that no pose has ever had.
    plumb = Plumb(100.0)
    carried(plumb, (0.3, 0.0), 9.0)
    m._level(plumb, (0.5, 0.2, 0.1))
    assert m.T == T


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
