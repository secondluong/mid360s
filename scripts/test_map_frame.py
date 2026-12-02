"""Frame arithmetic of map_frame. Needs rospy + numpy, so run it in the container:

    docker exec myview-lidar-bridge-ros bash -c \
      'source /opt/ros/noetic/setup.bash && cd /opt/myview-relay/scripts && python3 test_map_frame.py'
"""

import math

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

from map_frame import (IDENTITY, Floor, Gyro, MapFrame, find_floor, heading_off, move_cloud, move_point, q_inv,
                       q_mul, q_turn, shift_frame, tie_frames, turn_frame, turn_of, wall_cells)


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
    yaw, dx, dy, fit = find_floor(cells, near, np.array([15.0, 0.9]))
    assert abs(dx) <= 0.11 and abs(dy + 0.3) <= 0.11 and abs(math.degrees(yaw)) <= 0.5, (math.degrees(yaw), dx, dy)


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


def test_a_ride_seen_only_when_over_moves_the_height_and_the_floor():
    m = MapFrame.__new__(MapFrame)   # no node: only what a ride touches
    m.T, m.bridge, m.ride_z0, m.arriving, m.level = IDENTITY, None, None, None, 0.0
    m.last = {"x": 3.0, "y": 4.0, "z": 1.1}
    m.floor = top = Floor(0.0)
    top.cells.add(1)
    m.floors = [top]
    m._rode_unseen(-7.4)
    assert abs(m.last["z"] + 6.3) < 1e-9 and close(move_point(m.T, 3.0, 4.0, 1.1), (3.0, 4.0, -6.3))
    assert m.floor is not top and len(m.floors) == 2 and abs(m.level + 7.4) < 1e-9
    # Back up, 0.3 m short by the accelerometer: the floor known from before, at its own level.
    m._rode_unseen(7.1)
    assert m.floor is top and m.level == 0.0 and abs(m.last["z"] - 1.1) < 1e-9
    assert m.arriving is None and m.ride_z0 is None and len(m.floors) == 2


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
