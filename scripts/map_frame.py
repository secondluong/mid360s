#!/usr/bin/env python3
"""Keep one map across lift rides.

Sits between Point-LIO and the viewer / relay:

    LIO_ODOM_OUT, LIO_CLOUD_OUT, /livox/imu  →  /pointlio/odom, /pointlio/cloud_registered

Outside a lift everything passes straight through. When elevator.RideDetector
sees a ride begin, Point-LIO is restarted so the next floor is not matched
against its map of the previous one. Until the new instance is up the last
position is held and the gyro turns the orientation, and for the whole ride the
height comes from the accelerometer. The new instance's frame is then laid on the old one, so
downstream it is still one map, with the floors stacked at their real heights.
The heading across the ride is the gyro's, from the last pose before the car to
a few seconds after it (_orientation_for_ride, _leave_car): inside the car and
in its doorway Point-LIO's own was off by several degrees.
Which way is up comes from the accelerometer, averaged over those same seconds
(Plumb, _level): the new frame is tilted until gravity is straight down in it.
When the lift stops at a floor that was mapped before, the new instance's frame
is then fitted to that map by the walls and the ceiling (Floor, _back_on_floor).

ELEVATOR_GUARD=watch runs the detector and logs what it would do, but changes
nothing. ELEVATOR_LOG_DIR keeps what the detector was fed, for replay_ride.py.

header.frame_id names that map. It changes only when continuity really is lost
(Point-LIO restarted for any other reason); the viewer and relay start a new
map when they see it change.
"""

import collections
import glob
import math
import os
import subprocess
import threading
import time

import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, PointCloud2, PointField

from elevator import G, RideDetector

RAW_ODOM = os.environ.get("LIO_ODOM_OUT", "/pointlio/raw/odom")
RAW_CLOUD = os.environ.get("LIO_CLOUD_OUT", "/pointlio/raw/cloud_registered")
OUT_ODOM = os.environ.get("RELAY_ODOM_TOPIC", "/pointlio/odom")
OUT_CLOUD = os.environ.get("RELAY_CLOUD_TOPIC", "/pointlio/cloud_registered")
IMU_TOPIC = os.environ.get("RELAY_IMU_TOPIC", "/livox/imu")
LIO_NODE = os.environ.get("LIO_NODE", "/laserMapping")
ACT = os.environ.get("ELEVATOR_GUARD", "watch") == "true"
CAR_MAX_M = float(os.environ.get("ELEVATOR_CAR_MAX_M", "2.5"))
LOG_DIR = os.environ.get("ELEVATOR_LOG_DIR", "")

SKIP_FIRST = 3         # odometry messages of a new Point-LIO left to settle
KILL_RETRY_S = 6.0
KILL_GIVE_UP_S = 15.0
BRIDGE_MAX_S = 20.0    # Point-LIO respawns in about 4 s
BEFORE_CAR_S = 30.0    # how far back the heading may be taken from (_orientation_for_ride)
EXIT_POSES = 80        # poses outside the car before the heading is taken again (8 s)
EXIT_MEAN = 20         # of which the last so many are averaged
EXIT_GIVE_UP_S = 40.0  # after the ride: not out of the car that long by then, the heading stays
LEVEL_MAX_DEG = 10.0   # a tilt beyond this is not believed of the accelerometer (_level)
LATE_POSES = 20        # a ride seen only when over: its height is travelled in this many poses (2 s),
LATE_STEP_M = (0.15, 0.4)   # at this much a pose at least and at most

# Coming back to a floor already mapped (Floor, find_floor).
CELL = 0.1             # m, the grid a floor's walls are remembered on
FLOOR_HALF_M = 16.0    # how far around the device the walls are compared
FLOOR_SHIFT_M = 1.5    # the most the map is moved to fit, each way
FLOOR_TURN_DEG = 5.0   # and turned,
FLOOR_WIDE_DEG = 12.0  # or this far when that is not enough (find_floor)
FLOOR_FIT = 0.6        # share of the new wall cells that must land on old ones
FLOOR_SAME_M = 1.2     # the device this close to the height a floor was walked at is on that floor
FLOOR_CLOUDS = 40      # scans the fit is made with: the last ones, once Point-LIO has settled
REFIT_CLOUDS = 100     # scans after that for the second, finer fit (10 s of walking)
REFIT_SHIFT_M = 2.5    # the first fit can leave 4° of turn, and that is 1.5 m after 10 s of walking
REFIT_TURN_DEG = 3.0
REFIT_WIDE_DEG = 6.0
TOP_CELL = 0.2         # m, the grid the ceiling's height is remembered on
TOP_MIN = 200          # ceiling cells seen both times, for the height to be taken from them
TOP_SPREAD_M = 0.15    # and half of them within this of each other
TOP_REACH_M = 2.0      # they must spread this far (std, both ways) for a slope to be taken from them
TOP_SLOPE = 0.18       # the steepest slope believed, m/m (10°); a new instance has come out 5.4° tilted

# Point-LIO frame → map frame: rotation (x, y, z, w), then translation.
IDENTITY = ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0))


def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def q_inv(q):
    return (-q[0], -q[1], -q[2], q[3])


def q_matrix(q):
    x, y, z, w = q
    return ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)))


def q_turn(v):
    """Rotation vector (rad) → quaternion."""
    a = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    k = math.sin(a / 2) / a if a > 1e-9 else 0.5
    return (v[0] * k, v[1] * k, v[2] * k, math.cos(a / 2))


def turn_of(q):
    """Quaternion → rotation vector (rad), the short way round."""
    x, y, z, w = q if q[3] >= 0 else (-q[0], -q[1], -q[2], -q[3])
    n = math.sqrt(x * x + y * y + z * z)
    k = 2 * math.atan2(n, w) / n if n > 1e-9 else 2.0
    return (x * k, y * k, z * k)


class Gyro:
    """How the device has turned, by the gyro alone: the orientation for the
    seconds a lift ride leaves without Point-LIO.

    The Mid-360's gyro read 2 °/s with the device lying still, which is 8° over
    one restart. While Point-LIO runs, whatever the gyro turns beyond it is
    taken to be that bias.
    """

    WINDOW_S = 1.0     # compared with Point-LIO over stretches this long
    LEARN_S = 30.0     # time constant of the bias, once that much has been seen
    MAX_EXTRA = 0.1    # rad in one window: more is Point-LIO jumping, not bias

    def __init__(self):
        self.q = (0.0, 0.0, 0.0, 1.0)   # body now, in the body frame at the start
        self.bias = [0.0, 0.0, 0.0]     # rad/s
        self.t = None
        self.hist = collections.deque()
        self.ref = None                 # (t, gyro, Point-LIO) where a window began
        self.windows = 0

    def add(self, t, wx, wy, wz):
        dt = t - self.t if self.t is not None else 0.0
        self.t = t
        if dt > 0.2:
            self.ref = None             # samples lost: the turn in between is unknown
        elif dt > 0:
            b = self.bias
            x, y, z, w = q_mul(self.q, q_turn(((wx - b[0]) * dt, (wy - b[1]) * dt, (wz - b[2]) * dt)))
            n = math.sqrt(x * x + y * y + z * z + w * w)
            self.q = (x / n, y / n, z / n, w / n)
        self.hist.append((t, self.q))
        while self.hist[0][0] < t - 1.0:
            self.hist.popleft()

    def at(self, t):
        """self.q as it was at t; poses are stamped a little behind the IMU."""
        for ts, q in reversed(self.hist):
            if ts <= t:
                return q
        return self.hist[0][1] if self.hist else self.q

    def learn(self, t, q_lio):
        """Point-LIO's orientation at t, any frame, the same one until forget()."""
        g = self.at(t)
        if self.ref and t - self.ref[0] >= self.WINDOW_S:
            t0, g0, l0 = self.ref
            self.ref = None
            extra = turn_of(q_mul(q_inv(q_mul(q_inv(l0), q_lio)), q_mul(q_inv(g0), g)))
            if t - t0 < 2 * self.WINDOW_S and math.sqrt(sum(e * e for e in extra)) < self.MAX_EXTRA:
                # A plain average at first, so the first minute is not spent converging.
                self.windows += 1
                gain = max(1.0 / self.windows, (t - t0) / self.LEARN_S) / (t - t0)
                for k in range(3):
                    self.bias[k] += extra[k] * gain
        if self.ref is None:
            self.ref = (t, g, q_lio)

    def forget(self):
        """Point-LIO restarted: its next orientation is in another frame."""
        self.ref = None


def move_point(T, x, y, z):
    q, t = T
    return tuple(r[0] * x + r[1] * y + r[2] * z + d for r, d in zip(q_matrix(q), t))


def tie_frames(hold_xyz, hold_q, new_xyz, new_q):
    """The transform that puts a fresh Point-LIO's pose on the held pose.

    All of the rotation, not only the heading: a Point-LIO started in a lift
    car, in the hand, came up 2° off level both times it was measured, and the
    floor it then mapped sloped by as much. The held pose's own tilt comes
    with it; that is measured and taken out afterwards (Plumb).
    """
    q = q_mul(hold_q, q_inv(new_q))
    x, y, z = move_point((q, (0.0, 0.0, 0.0)), *new_xyz)
    return (q, (hold_xyz[0] - x, hold_xyz[1] - y, hold_xyz[2] - z))


def heading_off(T, ref_q, gyro_q, raw_q):
    """How far a pose's heading is from that of ref_q (an orientation with the
    gyro's turn taken off) carried on by the gyro, rad about the vertical."""
    _, _, z, w = q_mul(ref_q, q_inv(q_mul(q_mul(T[0], raw_q), q_inv(gyro_q))))
    return (2 * math.atan2(z, w) + math.pi) % (2 * math.pi) - math.pi


def turn_frame(T, angle, raw_xyz):
    """T turned by angle about the vertical through the pose: the heading
    changes, the tilt and the place do not."""
    q = q_mul((0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)), T[0])
    was = move_point(T, *raw_xyz)
    x, y, z = move_point((q, (0.0, 0.0, 0.0)), *raw_xyz)
    return (q, (was[0] - x, was[1] - y, was[2] - z))


def shift_frame(T, yaw, pivot, d, slope=(0.0, 0.0)):
    """T followed by a turn of yaw (rad) about the vertical through pivot
    (x, y, z), a move by d, and a tilt about where that leaves pivot which
    lifts what lies along x and y by slope (m/m)."""
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, z = T[1][0] - pivot[0], T[1][1] - pivot[1], T[1][2]
    q = q_mul((0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), T[0])
    t = (c * x - s * y + pivot[0] + d[0], s * x + c * y + pivot[1] + d[1], z + d[2])
    if slope[0] or slope[1]:
        tilt = q_turn((slope[1], -slope[0], 0.0))
        about = [p + m for p, m in zip(pivot, d)]
        t = [a + r for a, r in zip(about, move_point((tilt, (0.0, 0.0, 0.0)), *[v - a for v, a in zip(t, about)]))]
        q, t = q_mul(tilt, q), tuple(t)
    return (q, t)


class Plumb:
    """Which way is up in the map frame, by the accelerometer.

    A new instance's frame is tied to the last pose of the old one, and gets
    that pose's tilt with it. After two floors of stairs Point-LIO's map lay
    2.3° off level: the floor there rose 0.66 m in 20 m of walking, and the
    accelerometer, turned into the map by the pose, read that same slope
    whichever way the device faced. Every instance after it had the tilt handed
    on, and back where the walk began the ceiling was 3° out.

    The accelerometer turned into the map frame is gravity plus the wearer's
    own acceleration. Over a window that averages to the change of speed over
    its length, which the poses give, so what is left is gravity. On a map
    known to be level, 6 s of walking read within 0.4° of it mostly and 1.2°
    at worst, 12 s within 0.3° and 0.9°.
    """

    SKIP_S = 2.0       # after the instance is tied: its first poses still swing (5° in one window)
    MIN_S = 5.0        # less than this is not averaged
    MAX_S = 15         # the last so many seconds are: the frame creeps on the way out of a car
    SPEED_S = 0.5      # the speed is taken over this much of the track

    def __init__(self, t0):
        self.t0 = t0
        self.rows = []     # a second each: [first t, last t, sum x, sum y, sum z, samples, speed at first t]
        self.track = collections.deque()   # (t, x, y) of the last poses
        self.v = None      # m/s along x and y, by them

    def add_pose(self, t, x, y):
        track = self.track
        if track and not 0 < t - track[-1][0] < 0.4:
            track.clear()   # poses lost, or another frame: no speed across that
            self.v = None
        track.append((t, x, y))
        while t - track[0][0] > self.SPEED_S + 0.05:
            track.popleft()
        dt = t - track[0][0]
        if dt >= 0.6 * self.SPEED_S:
            self.v = ((x - track[0][1]) / dt, (y - track[0][2]) / dt)

    def add(self, t, q, ax, ay, az):
        """An accelerometer sample (m/s², body frame) and the body's orientation in the map then."""
        if t < self.t0 + self.SKIP_S or self.v is None:
            return
        rows = self.rows
        if not rows or t - rows[-1][0] >= 1.0:
            rows.append([t, t, 0.0, 0.0, 0.0, 0, self.v])
            del rows[:-self.MAX_S]
        x, y, z = move_point((q, (0.0, 0.0, 0.0)), ax, ay, az)
        row = rows[-1]
        row[1] = t
        row[2] += x
        row[3] += y
        row[4] += z
        row[5] += 1

    def slope(self):
        """(along x, along y), m/m: how much the map's points have to rise for
        it to be level. None if too little was seen to say."""
        rows = self.rows
        if not rows or self.v is None:
            return None
        seconds = rows[-1][1] - rows[0][0]
        n = sum(r[5] for r in rows)
        if seconds < self.MIN_S or n < 50 * seconds:
            return None
        v0 = rows[0][6]
        x = sum(r[2] for r in rows) / n - (self.v[0] - v0[0]) / seconds
        y = sum(r[3] for r in rows) / n - (self.v[1] - v0[1]) / seconds
        z = sum(r[4] for r in rows) / n
        return (x / z, y / z) if z > 0.5 * G else None


def cloud_xyz(msg):
    """x, y, z of a PointCloud2 as an (n, 3) float32 array."""
    off = {f.name: f.offset for f in msg.fields}
    f4 = ">f4" if msg.is_bigendian else "<f4"
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": [f4] * 3,
                      "offsets": [off["x"], off["y"], off["z"]], "itemsize": msg.point_step})
    pts = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
    return np.stack([pts["x"], pts["y"], pts["z"]], axis=1).astype(np.float32)


def wall_cells(xyz, z):
    """Grid cells (packed) with a point in the band around a sensor at height z:
    walls and furniture, not the floor or the ceiling."""
    xy = xyz[(xyz[:, 2] > z + 0.2) & (xyz[:, 2] < z + 1.5), :2]
    ij = np.floor(xy / CELL).astype(np.int64) + (1 << 30)
    return np.unique((ij[:, 0] << 32) | ij[:, 1])


def top_cells(xyz, z):
    """The highest point in each TOP_CELL of plan, of those well above a
    sensor at height z: the ceiling. Returns (packed cells, sorted; heights)."""
    up = xyz[xyz[:, 2] > z + 0.8]
    ij = np.floor(up[:, :2] / TOP_CELL).astype(np.int64) + (1 << 30)
    key = (ij[:, 0] << 32) | ij[:, 1]
    order = np.argsort(key)
    key, h = key[order], up[order, 2]
    if not len(key):
        return key, h
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    return key[first], np.maximum.reduceat(h, first)


class Floor:
    """What a floor looked like, so that the map can be laid back on it when a
    lift brings the device there again.

    A floor is a height the device was carried at, whichever way it got
    there. Counted in lift rides alone, a walk down the stairs and back up by
    lift ended two floors above where it began, on a floor never seen.
    """

    def __init__(self, level):
        self.level = level     # the device's height in the map while on it, m (the mean)
        self.lift_z = None     # and when it last stood in a lift car here
        self.seen = 0
        self.cells = set()     # where its walls are
        self.top = {}          # cell → ceiling height

    def add(self, xyz, z):
        self.seen += 1
        self.level += (z - self.level) / self.seen
        self.cells.update(wall_cells(xyz, z).tolist())
        top = self.top
        for k, h in zip(*map(np.ndarray.tolist, top_cells(xyz, z))):
            if h > top.get(k, -1e9):
                top[k] = h

    def height_off(self, xyz, z, slope=False):
        """How new points have to move for their ceiling to be the one
        remembered: (up at (0, 0), slope along x, slope along y), or None if
        too little of it was seen both times to say. Without slope, level."""
        keys, h = top_cells(xyz, z)
        both = [(k, self.top[k] - v) for k, v in zip(keys.tolist(), h.tolist()) if k in self.top]
        if len(both) < TOP_MIN:
            return None
        k = np.array([b[0] for b in both], np.int64)
        d = np.array([b[1] for b in both])
        xy = (np.stack([(k >> 32) - (1 << 30), (k & 0xFFFFFFFF) - (1 << 30)], axis=1) + 0.5) * TOP_CELL
        if slope and min(xy.std(axis=0)) >= TOP_REACH_M:
            # A plane through the differences, without the cells that are something else.
            A = np.column_stack([np.ones(len(d)), xy])
            fit = np.array([np.median(d), 0.0, 0.0])
            for within in (0.4, 0.2, 0.1, 0.1):
                ok = np.abs(d - A @ fit) < within
                if ok.sum() < TOP_MIN:
                    break
                fit = np.linalg.lstsq(A[ok], d[ok], rcond=None)[0]
            else:
                lo, hi = np.percentile(d - A @ fit, [25, 75])
                if hi - lo < TOP_SPREAD_M and max(abs(fit[1]), abs(fit[2])) < TOP_SLOPE:
                    return tuple(map(float, fit))
        lo, mid, hi = np.percentile(d, [25, 50, 75])
        return (float(mid), 0.0, 0.0) if hi - lo < TOP_SPREAD_M else None


def find_floor(cells, xy, pivot, turn_deg=FLOOR_TURN_DEG, shift_m=FLOOR_SHIFT_M, step_deg=0.5, wide_deg=0.0):
    """Where new wall points xy (n, 2) fit remembered wall cells: (yaw rad about
    pivot, dx, dy, share of the new cells that land on or beside old ones).

    Occupancy grids around pivot, correlated for every turn and shift within
    turn_deg and shift_m. A fit that needs less moving is preferred a little,
    so that a plain corridor does not slide the map along itself.

    Turns out to wide_deg are tried only when that found nothing, or its best
    was the last turn it tried: after three rides and two other floors the
    heading came back 7.5° out, and a search to 5° stopped at 5.0°. Each turn
    costs 30 ms on an A55 with every callback waiting, so not always.
    """
    n = int(2 * FLOOR_HALF_M / CELL)
    lo = np.floor((np.asarray(pivot, np.float64) - FLOOR_HALF_M) / CELL) * CELL   # on the cells' own grid

    def grid(ij):
        ok = (ij >= 0).all(axis=1) & (ij < n).all(axis=1)
        g = np.zeros((n, n), np.float32)
        g[ij[ok, 0], ij[ok, 1]] = 1
        return g

    keys = np.fromiter(cells, np.int64, len(cells))
    ref = np.stack([(keys >> 32) - (1 << 30), (keys & 0xFFFFFFFF) - (1 << 30)], axis=1)
    a = grid(ref - np.round(lo / CELL).astype(np.int64))
    # A cell either way still counts, the walls being 5 cm of noise thick, but
    # half: with all three alike a turn of 2° goes unnoticed within 5 m.
    near = np.maximum.reduce([a, np.roll(a, 1, 0), np.roll(a, -1, 0), np.roll(a, 1, 1), np.roll(a, -1, 1)])
    fa = np.fft.rfft2(np.maximum(a, 0.5 * near))
    m = int(round(shift_m / CELL))
    shifts = np.arange(-m, m + 1) * CELL
    cost = 0.02 * np.hypot(shifts[:, None], shifts[None, :])
    idx = np.r_[n - m:n, 0:m + 1]   # shifts of -m … m cells sit at the corners of the correlation

    def look(turns, best):
        for deg in turns:
            th = math.radians(deg)
            rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            b = grid(np.floor(((xy - pivot) @ rot.T + pivot - lo) / CELL).astype(np.int64))
            total = float(b.sum())
            if total < 1:
                continue
            corr = np.fft.irfft2(fa * np.conj(np.fft.rfft2(b)), s=(n, n))
            want = corr[np.ix_(idx, idx)] / total - cost - 0.002 * abs(deg)
            i, j = np.unravel_index(want.argmax(), want.shape)
            if best is None or want[i, j] > best[0]:
                best = (want[i, j], deg, i, j, b)
        return best

    def fit(best):
        _, _, i, j, b = best
        return float((near * np.roll(b, (i - m, j - m), axis=(0, 1))).sum() / b.sum())

    best = look(np.arange(-turn_deg, turn_deg + 0.01, step_deg), None)
    if wide_deg > turn_deg and (best is None or abs(best[1]) > turn_deg - 0.01 or fit(best) < FLOOR_FIT):
        more = np.arange(turn_deg + step_deg, wide_deg + 0.01, step_deg)
        best = look(np.r_[-more[::-1], more], best)
    if best is None:
        return 0.0, 0.0, 0.0, 0.0
    return math.radians(best[1]), shifts[best[2]], shifts[best[3]], fit(best)


def xyz_cloud(header, xyz):
    """A PointCloud2 of x, y, z alone."""
    msg = PointCloud2(header=header, height=1, width=len(xyz), point_step=12, row_step=12 * len(xyz),
                      is_bigendian=False, is_dense=True)
    msg.fields = [PointField(n, 4 * i, PointField.FLOAT32, 1) for i, n in enumerate("xyz")]
    msg.data = np.ascontiguousarray(xyz, "<f4").tobytes()
    return msg


def move_cloud(msg, T):
    """Rewrite x/y/z of a PointCloud2 in place."""
    q, t = T
    off = {f.name: f.offset for f in msg.fields}
    f4 = ">f4" if msg.is_bigendian else "<f4"
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": [f4] * 3,
                      "offsets": [off["x"], off["y"], off["z"]], "itemsize": msg.point_step})
    # A view on a writable copy: the bytes between x/y/z are the other fields.
    data = bytearray(msg.data)
    pts = np.frombuffer(data, dtype=dtype, count=msg.width * msg.height)
    xyz = np.stack([pts["x"], pts["y"], pts["z"]], axis=1) @ np.asarray(q_matrix(q), np.float32).T
    pts["x"], pts["y"], pts["z"] = (xyz + np.asarray(t, np.float32)).T
    msg.data = bytes(data)


def scan_reach(msg, x, y):
    """How far a registered scan reaches sideways from the sensor at (x, y):
    the 80th percentile of the horizontal range, m. None for an empty scan."""
    if not msg.width * msg.height:
        return None
    off = {f.name: f.offset for f in msg.fields}
    f4 = ">f4" if msg.is_bigendian else "<f4"
    dtype = np.dtype({"names": ["x", "y"], "formats": [f4] * 2,
                      "offsets": [off["x"], off["y"]], "itemsize": msg.point_step})
    pts = np.frombuffer(msg.data, dtype=dtype, count=msg.width * msg.height)
    return float(np.percentile(np.hypot(pts["x"] - np.float32(x), pts["y"] - np.float32(y)), 80))


class RideLog:
    """Everything the detector is fed, on disk, so that a walk or a ride can be
    put through it again afterwards. One file per run, oldest deleted first."""

    def __init__(self, folder, keep_bytes=300 << 20):
        os.makedirs(folder, exist_ok=True)
        old = sorted(glob.glob(os.path.join(folder, "ride-*.csv")), key=os.path.getmtime)
        while old and sum(map(os.path.getsize, old)) > keep_bytes * 2 // 3:
            os.remove(old.pop(0))
        self.path = os.path.join(folder, "ride-%d.csv" % time.time())
        self.f = open(self.path, "w")
        self.room = keep_bytes // 3
        self.t0 = None

    def row(self, kind, t, *vals):
        """kind: i = IMU (m/s², rad/s), o = pose fed + height published,
        s = scan reach, e = detector event."""
        if self.f is None:
            return
        try:
            if self.t0 is None:
                self.t0 = t
                self.f.write("# t0=%.3f\n" % t)
            self.f.write("%s,%.4f,%s\n" % (kind, t - self.t0, ",".join(
                v if isinstance(v, str) else "%.6g" % v for v in vals)))
        except OSError:
            self.f = None  # a full disk must not stop the poses

    def flush(self):
        """Returns the file descriptor to fsync: the board is switched off at the plug."""
        if self.f is None:
            return None
        try:
            self.f.flush()
            if self.f.tell() <= self.room:
                return self.f.fileno()
            self.f.close()
        except OSError:
            pass
        self.f = None
        return None


class MapFrame:
    def __init__(self):
        self.lock = threading.Lock()
        self.det = RideDetector(car_max_m=CAR_MAX_M)
        self.log = RideLog(LOG_DIR) if LOG_DIR else None
        self.log_synced = time.monotonic()
        self.watch_z = None    # watch mode: Point-LIO's height when a ride began
        self.raw_xy = None     # Point-LIO's own position, for scan_reach
        self.reach = None      # of the last scan
        self.q_hist = collections.deque()   # (t, orientation with the gyro's turn taken off, outside a car)
        self.boot = int(time.time())
        self.gen = 0
        self.T = IDENTITY
        self.ride_z0 = None    # map height where the current ride began
        self.late_step = 0.0   # m a pose the published height may move, catching up with a ride seen late
        self.bridge = None     # held pose while Point-LIO restarts
        self.leaving = None    # after a ride, until the heading is taken again outside the car
        self.floors = []       # every Floor walked on in this map; a staircase is a few
        self.arriving = None   # a Floor known from before, after a ride that ended at its level
        self.refit = None      # that Floor and the scans since, until it is fitted a second time
        self.clouds = 0
        self.lost = False      # Point-LIO did not come back; next pose starts a new map
        self.raw_seq = None
        self.raw_mono = 0.0
        self.last = None       # last pose from Point-LIO, in the map frame
        self.z_out = None      # last height published
        self.z_hist = collections.deque()
        self.gyro = Gyro()
        self.imu_t = None
        self.imu_scale = None
        self._norms = []
        self.pub_odom = rospy.Publisher(OUT_ODOM, Odometry, queue_size=20, tcp_nodelay=True)
        self.pub_cloud = rospy.Publisher(OUT_CLOUD, PointCloud2, queue_size=4)
        rospy.Subscriber(IMU_TOPIC, Imu, self.on_imu, queue_size=400, tcp_nodelay=True)
        rospy.Subscriber(RAW_ODOM, Odometry, self.on_odom, queue_size=50, tcp_nodelay=True)
        rospy.Subscriber(RAW_CLOUD, PointCloud2, self.on_cloud, queue_size=4, buff_size=1 << 22)

    @property
    def frame(self):
        return "map-%d-%d" % (self.boot, self.gen)

    # ── IMU: ride detection ──────────────────────────────────────────

    def on_imu(self, msg):
        a, w = msg.linear_acceleration, msg.angular_velocity
        t = msg.header.stamp.to_sec()
        with self.lock:
            if self.imu_scale is None:
                # Livox reports g, most other drivers m/s².
                self._norms.append(math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z))
                if len(self._norms) < 100:
                    return
                self.imu_scale = G if sum(self._norms) / len(self._norms) < 3.0 else 1.0
            self.imu_t = t
            self.gyro.add(t, w.x, w.y, w.z)
            k = self.imu_scale
            if self.leaving and self.q_hist and 0.0 <= t - self.q_hist[-1][0] < 0.4:
                # The latest pose, turned on by the gyro to this sample.
                self.leaving["up"].add(t, q_mul(self.q_hist[-1][1], self.gyro.q), a.x * k, a.y * k, a.z * k)
            if self.log:
                self.log.row("i", t, a.x * k, a.y * k, a.z * k, w.x, w.y, w.z)
            for kind, val in self.det.add_imu(t, a.x * k, a.y * k, a.z * k, w.x, w.y, w.z):
                if self.log:
                    shown = val - self.log.t0 if kind == "start" else val  # the log's clock
                    self.log.row("e", t, kind, shown if isinstance(shown, str) else "%.3f" % shown)
                if kind == "reject":
                    rospy.loginfo("[map-frame] a push like a lift starting, but: %s", val)
                elif not ACT:
                    self._watched(kind, val)
                elif kind == "start":
                    self._ride_started(val)
                elif kind == "stop":
                    rospy.logwarn("[map-frame] lift stopped: %+.2f m", val)
                    self._ride_ended(val)
                elif kind == "late":
                    self._rode_unseen(val)
                else:
                    rospy.logwarn("[map-frame] lift ride dropped (%s) — height unchanged", val)
                    self._ride_ended(0.0)

    def _watched(self, kind, val):
        """ELEVATOR_GUARD=watch: say what would have happened."""
        z = self.last["z"] if self.last else float("nan")
        if kind == "start":
            self.watch_z = z
            rospy.logwarn("[map-frame] watch: lift ride began — would restart Point-LIO here")
        elif kind == "stop":
            rospy.logwarn("[map-frame] watch: lift stopped, %+.2f m by the accelerometer; "
                          "Point-LIO moved %+.2f m", val, z - (self.watch_z or z))
        elif kind == "late":
            rospy.logwarn("[map-frame] watch: a lift ride of %+.2f m, seen only now that it is over", val)
        else:
            rospy.logwarn("[map-frame] watch: lift ride dropped (%s)", val)

    def _ride_started(self, t0):
        if self.last is None or self.bridge:
            return
        self.ride_z0 = next((z for t, z in reversed(self.z_hist) if t <= t0), self.last["z"])
        if self.late_step:
            # Still on its way to the floor the last ride ended at: from there.
            self.ride_z0, self.late_step = self.last["z"], 0.0
        self._in_a_car_at(self.ride_z0)
        rospy.logwarn("[map-frame] lift ride — restarting Point-LIO, holding the pose meanwhile")
        last = self.last
        self.bridge = {
            "x": last["x"], "y": last["y"], "z": last["z"],
            # Orientation = this, turned on by what the gyro has turned since.
            "q": self._orientation_for_ride(t0, last),
            "stamp": last["stamp"], "child": last["child"], "mono": time.monotonic(),
            "seq": self.raw_seq, "fresh": False, "old_seen": 0.0, "retried": False,
        }
        self.leaving = None
        self.arriving = None
        self.refit = None
        self._kill_lio()

    def _orientation_for_ride(self, t0, last):
        """The orientation to carry through a ride that began at t0, gyro taken off.

        The tilt is Point-LIO's latest. The heading is not: on the recorded
        rides it had crept up to 6° by the time the car was known to be
        moving, most of it inside the car (steel walls, and a push the lidar
        does not see). The heading of the last pose before the car, carried by
        the gyro for those ten seconds, came within 2°. Failing such a pose,
        the one the ride began with.
        """
        now = q_mul(last["q"], q_inv(self.gyro.at(last["stamp"].to_sec())))
        if self.leaving:
            # Not out of the car since the last ride (it stopped at a floor on
            # the way): still the heading that ride was given.
            t, q = t0, self.leaving["q"]
        else:
            before = [h for h in self.q_hist if h[0] <= t0] or list(self.q_hist)
            outside = [h for h in before if h[2] and h[0] >= t0 - BEFORE_CAR_S]
            if not (outside or before):
                return now
            t, q, _ = (outside or before)[-1]
        # Both have the gyro taken off, so they differ by what Point-LIO turned
        # and the gyro did not. Only its part about the vertical is undone.
        x, y, z, w = q_mul(q, q_inv(now))
        n = math.hypot(z, w)
        rospy.loginfo("[map-frame] heading taken from %.1f s before the ride: Point-LIO has turned "
                      "%+.1f° since that the gyro has not", t0 - t, -math.degrees(2 * math.atan2(z, w)))
        return q_mul((0.0, 0.0, z / n, w / n), now)

    def _ride_ended(self, dh):
        if self.ride_z0 is None:
            return
        z = self.ride_z0 + dh
        self.ride_z0 = None
        near = self._floor_at(z, new=False)
        self.arriving = near if near and near.cells else None
        if self.bridge:
            self.bridge["z"] = z
        else:
            self._pin_height(z)

    def _floor_at(self, z, new=True):
        """The Floor a device at height z is on; one is begun if none is, or None."""
        near = min(self.floors, key=lambda f: abs(f.level - z), default=None)
        if near is None or abs(near.level - z) >= FLOOR_SAME_M:
            if not new:
                return None
            near = Floor(z)
            self.floors.append(near)
        return near

    def _in_a_car_at(self, z):
        floor = self._floor_at(z, new=False)
        if floor:
            floor.lift_z = z

    def _rode_unseen(self, dh):
        """A ride known only now that the car has stopped: its start was
        turned down because the hand was busy.

        Point-LIO is not restarted. The doors are about to open, and the steps
        taken in the four seconds it is away would be lost: 1.7 m on the walk
        this was written for. It saw a standing car and goes on from where it
        is; only the height is put right, so that this floor is not drawn on
        the last one. Until the next ride restarts it, Point-LIO's own map
        does have both floors at one height.

        The frame moves at once. The height published travels there over the
        next two seconds or so (_height), as it would have during the ride:
        moved in one step, the trajectory had no way down from one floor to
        the next, and in the field every ride of a wearer who kept moving was
        one of these.
        """
        if self.last is None or self.bridge or self.ride_z0 is not None:
            return
        rospy.logwarn("[map-frame] a lift ride seen only now that it is over: %+.2f m — "
                      "height moved, Point-LIO left running", dh)
        self.ride_z0 = self.last["z"]
        self._in_a_car_at(self.ride_z0)
        self._ride_ended(dh)
        if self.arriving:
            # A floor from before: the height the device had in a car there, or
            # failing that was walked at, rather than where this ride came out
            # (0.3–0.8 m off when it was caught late).
            known = self.arriving.lift_z
            self._pin_height(self.arriving.level if known is None else known)
        self.arriving = None   # nothing is fitted without a new instance
        if self.z_out is not None:
            lo, hi = LATE_STEP_M
            self.late_step = min(hi, max(lo, abs(self.last["z"] - self.z_out) / LATE_POSES))

    def _pin_height(self, z):
        """Shift the map frame so that Point-LIO's current height reads z."""
        if self.last:
            q, (tx, ty, tz) = self.T
            self.T = (q, (tx, ty, tz + z - self.last["z"]))
            self.last["z"] = z

    def _kill_lio(self):
        def run():
            try:
                subprocess.run(["rosnode", "kill", LIO_NODE], capture_output=True, timeout=15)
            except Exception as e:
                rospy.logwarn("[map-frame] rosnode kill %s failed: %s", LIO_NODE, e)
        threading.Thread(target=run, daemon=True).start()

    def _height(self, z):
        """Height to publish: Point-LIO's, or during a ride the accelerometer's."""
        if self.ride_z0 is not None and self.z_out is not None:
            # A ride is known about a second after it began. Close that gap
            # over a few poses; one big step reads as a jump downstream.
            step = 0.15 + 0.2 * abs(self.det.v)
            z = self.z_out + max(-step, min(step, self.ride_z0 + self.det.h - self.z_out))
        elif self.late_step and self.z_out is not None:
            if abs(z - self.z_out) > self.late_step:
                z = self.z_out + math.copysign(self.late_step, z - self.z_out)
            else:
                self.late_step = 0.0
        self.z_out = z
        return z

    # ── Point-LIO odometry ───────────────────────────────────────────

    def on_odom(self, msg):
        now = time.monotonic()
        seq = int(msg.header.seq)
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        q = (o.x, o.y, o.z, o.w)
        stamp = msg.header.stamp.to_sec()
        with self.lock:
            restarted = self.raw_seq is not None and seq < self.raw_seq
            if restarted:
                self.gyro.forget()
            quiet = now - self.raw_mono
            self.raw_seq, self.raw_mono = seq, now
            self.raw_xy = (p.x, p.y)
            b = self.bridge
            if b:
                if not b["fresh"]:
                    if restarted or (quiet > 1.0 and now - b["mono"] > 1.0):
                        b["fresh"] = True
                    else:
                        b["old_seen"] = now  # the old instance is still talking
                        return
                if seq < SKIP_FIRST:
                    return
                held = (b["x"], b["y"], b["z"])
                self.T = tie_frames(held, q_mul(b["q"], self.gyro.at(stamp)), (p.x, p.y, p.z), q)
                self.bridge = None
                self.leaving = {"q": b["q"], "poses": 0, "mono": None, "off": [], "clouds": [],
                                "up": Plumb(stamp)}
                rospy.loginfo("[map-frame] Point-LIO is back after %.1fs — same map continues",
                              now - b["mono"])
            elif restarted or self.lost:
                self._new_map("Point-LIO restarted")

            outside = (self.reach or 0.0) > CAR_MAX_M
            if outside:
                self.gyro.learn(stamp, q)   # in a lift car Point-LIO's heading is not to be learnt from
            if self.leaving:
                self.leaving["up"].add_pose(stamp, *move_point(self.T, p.x, p.y, p.z)[:2])
                if self.ride_z0 is None:
                    self._leave_car(now, outside, stamp, (p.x, p.y, p.z), q)
            x, y, z = move_point(self.T, p.x, p.y, p.z)
            q = q_mul(self.T[0], q)
            self.q_hist.append((stamp, q_mul(q, q_inv(self.gyro.at(stamp))), outside))
            while self.q_hist[0][0] < stamp - BEFORE_CAR_S - 10.0:
                self.q_hist.popleft()
            self.last = {"x": x, "y": y, "z": z, "q": q,
                         "stamp": msg.header.stamp, "child": msg.child_frame_id}
            if self.imu_t is not None:
                self.det.add_pose(self.imu_t, x, y, z)
            z = self._height(z)
            self._remember_z(z)
            if self.log and self.imu_t is not None:
                self.log.row("o", self.imu_t, x, y, self.last["z"], z)
            msg.header.frame_id = self.frame
        p.x, p.y, p.z = x, y, z
        o.x, o.y, o.z, o.w = q
        self.pub_odom.publish(msg)

    def _leave_car(self, now, outside, stamp, raw_xyz, raw_q):
        """The ride is over: once the device is well out of the car, take the heading again.

        A Point-LIO started in the car is not sure of its heading until it has
        mapped something else: on the recorded rides it turned 3–4° against
        the gyro in the seconds after the door, once as late as 5 s after, and
        the floor it then mapped lay turned by as much. So the heading from
        before the car is carried by the gyro until the device has been
        outside for a while, and the new instance's frame is turned to it
        there, about where the device is. No clouds until then (on_cloud).
        The frame is levelled there as well (_level).
        """
        lv = self.leaving
        if lv["mono"] is None:
            lv["mono"] = now
        if outside:
            lv["poses"] += 1
            if lv["poses"] > EXIT_POSES - EXIT_MEAN:
                lv["off"].append(heading_off(self.T, lv["q"], self.gyro.at(stamp), raw_q))
        if lv["poses"] >= EXIT_POSES:
            angle = sum(lv["off"]) / len(lv["off"])
            self.T = turn_frame(self.T, angle, raw_xyz)
            self.leaving = None
            self.q_hist.clear()   # those were in the frame as it was
            rospy.loginfo("[map-frame] out of the lift car — heading taken again: Point-LIO had turned "
                          "%+.1f° that the gyro had not", -math.degrees(angle))
            self._level(lv["up"], raw_xyz)
            if self.arriving and lv["clouds"]:
                self._back_on_floor(self.arriving, np.concatenate(lv["clouds"][-FLOOR_CLOUDS:]), raw_xyz)
            self.arriving = None
        elif now - lv["mono"] > EXIT_GIVE_UP_S:
            self.leaving = None
            self.arriving = None
            rospy.loginfo("[map-frame] still in a small room %.0f s after the ride — heading left as it is",
                          EXIT_GIVE_UP_S)
            self._level(lv["up"], raw_xyz)

    def _level(self, plumb, raw_xyz):
        """Tilt the frame, about where the device is, until gravity is straight
        down in it. Before any cloud of this instance has gone out: afterwards
        the walls already drawn would not move with it."""
        slope = plumb.slope()
        if slope is None:
            rospy.loginfo("[map-frame] too little from the accelerometer to level the map by — tilt left as it is")
            return
        tilt = math.degrees(math.atan(math.hypot(*slope)))
        if tilt > LEVEL_MAX_DEG:
            rospy.logwarn("[map-frame] the accelerometer has the map %.1f° off level, which is not believed — "
                          "tilt left as it is", tilt)
            return
        move = shift_frame(IDENTITY, 0.0, move_point(self.T, *raw_xyz), (0.0, 0.0, 0.0), slope)
        self.T = (q_mul(move[0], self.T[0]), move_point(move, *self.T[1]))
        rospy.loginfo("[map-frame] levelled by the accelerometer: the map lay %.1f° off (a level floor "
                      "rose %+.3f, %+.3f m/m in it)", tilt, -slope[0], -slope[1])

    def _back_on_floor(self, floor, xyz, raw_xyz):
        """A lift has brought the device to a floor it mapped before: lay the
        new instance's frame on that map.

        Dead reckoning through two rides and another floor came back 0.6 m and
        3° out, which draws every wall twice. xyz are the new instance's
        points of the last few seconds, in its own frame. What is in view
        beside a lift places the map to 0.1 m but turns it only to 2° or so,
        so the scans of the next ten seconds are fitted again (_fit_again).
        """
        q, t = self.T
        xyz = xyz @ np.asarray(q_matrix(q), np.float32).T + np.asarray(t, np.float32)
        here = move_point(self.T, *raw_xyz)
        self.refit = {"floor": floor, "clouds": []}
        self._lay_on(floor, xyz, here, (FLOOR_TURN_DEG, FLOOR_WIDE_DEG, 0.5), FLOOR_SHIFT_M, False)

    def _fit_again(self, header):
        """Returns the scans held back since _back_on_floor as one cloud, in the frame as it now is."""
        rf, self.refit = self.refit, None
        xyz = np.concatenate(rf["clouds"])
        here = (self.last["x"], self.last["y"], self.last["z"])
        T = self._lay_on(rf["floor"], xyz, here, (REFIT_TURN_DEG, REFIT_WIDE_DEG, 0.25), REFIT_SHIFT_M, True)
        if T is not None:
            xyz = xyz @ np.asarray(q_matrix(T[0]), np.float32).T + np.asarray(T[1], np.float32)
        k = np.floor(xyz / CELL).astype(np.int64) + (1 << 20)
        _, first = np.unique((k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], return_index=True)
        return xyz_cloud(header, xyz[first])

    def _lay_on(self, floor, xyz, here, turns, shift_m, slope):
        """Fit map-frame points xyz, seen from here, to floor and move the
        frame by what it takes. Returns that move as a transform, or None.
        turns: (degrees tried first, degrees tried at most, step)."""
        turn_deg, wide_deg, step_deg = turns
        walls = xyz[(xyz[:, 2] > here[2] + 0.2) & (xyz[:, 2] < here[2] + 1.5), :2].astype(np.float64)
        yaw, dx, dy, fit = find_floor(floor.cells, walls, here[:2], turn_deg, shift_m, step_deg, wide_deg)
        if fit < FLOOR_FIT:
            rospy.loginfo("[map-frame] this floor was mapped before, but what is seen now does not fit "
                          "it (%d%%) — left as dead reckoning has it", 100 * fit)
            return None
        fitted = shift_frame(IDENTITY, yaw, here, (dx, dy, 0.0))
        moved = xyz @ np.asarray(q_matrix(fitted[0]), np.float32).T + np.asarray(fitted[1], np.float32)
        up = floor.height_off(moved, here[2], slope)
        by = "the ceiling"
        if up is None or abs(up[0]) > 1.5:
            up, by = (floor.level - here[2], 0.0, 0.0), "the height it was walked at before"
        # The plane is given at (0, 0); the tilt is made about the device.
        px, py = here[0] + dx, here[1] + dy
        move = shift_frame(IDENTITY, yaw, here, (dx, dy, up[0] + up[1] * px + up[2] * py), up[1:])
        self.T = (q_mul(move[0], self.T[0]), move_point(move, *self.T[1]))
        rospy.logwarn("[map-frame] back on a floor mapped before — laid on it: moved %+.2f, %+.2f m, turned "
                      "%+.1f° (%d%% of the walls fit), height %+.2f m by %s, tilt %.1f°", dx, dy,
                      math.degrees(yaw), 100 * fit, up[0] + up[1] * px + up[2] * py, by,
                      math.degrees(math.hypot(up[1], up[2])))
        return move

    def _new_map(self, why):
        self.gen += 1
        self.T = IDENTITY
        self.ride_z0 = None
        self.late_step = 0.0
        self.bridge = None
        self.leaving = None
        self.floors, self.arriving, self.refit = [], None, None
        self.lost = False
        self.det.reset()
        self.q_hist.clear()
        rospy.logwarn("[map-frame] %s — new map %s", why, self.frame)

    def _remember_z(self, z):
        if self.imu_t is None:
            return
        self.z_hist.append((self.imu_t, z))
        while self.z_hist[0][0] < self.imu_t - 30.0:
            self.z_hist.popleft()

    # ── Registered cloud ─────────────────────────────────────────────

    def on_cloud(self, msg):
        at = self.raw_xy
        reach = scan_reach(msg, *at) if at else None
        with self.lock:
            self.reach = reach
            if reach is not None and self.imu_t is not None:
                self.det.add_scan(self.imu_t, reach)
                if self.log:
                    self.log.row("s", self.imu_t, reach)
            # Inside the car there is nothing to map, and its height is not Point-LIO's.
            if self.bridge or self.lost or self.ride_z0 is not None or self.late_step:
                return
            if self.leaving:
                # On the way out the frame is still to be turned (_leave_car). Kept
                # for _back_on_floor if this floor is known, published never.
                if self.arriving:
                    self.leaving["clouds"] = self.leaving["clouds"][1 - FLOOR_CLOUDS:] + [cloud_xyz(msg)]
                return
            T, msg.header.frame_id = self.T, self.frame
            z = self.last["z"] if self.last else None
            self.clouds += 1
            remember = ACT and z is not None and self.clouds % 2 == 0
        if T != IDENTITY:
            move_cloud(msg, T)
        if self.refit:
            # Held back until the frame has been fitted again, then sent as one.
            xyz = cloud_xyz(msg)
            with self.lock:
                if not self.refit:
                    return
                self.refit["clouds"].append(xyz)
                if len(self.refit["clouds"]) < REFIT_CLOUDS:
                    return
                msg = self._fit_again(msg.header)
            self.pub_cloud.publish(msg)
            return
        self.pub_cloud.publish(msg)
        if remember:
            xyz = cloud_xyz(msg)
            with self.lock:
                self._floor_at(z).add(xyz, z)

    # ── Held pose while Point-LIO restarts ───────────────────────────

    def tick(self):
        now = time.monotonic()
        if self.log and now - self.log_synced > 2.0:
            self.log_synced = now
            with self.lock:
                fd = self.log.flush()
            if fd is not None:
                os.fsync(fd)
        with self.lock:
            b = self.bridge
            if not b:
                return
            age = now - b["mono"]
            old_alive = not b["fresh"] and now - b["old_seen"] < 1.0
            if old_alive and age > KILL_GIVE_UP_S:
                # Could not restart it. Carry on with the instance we have.
                rospy.logwarn("[map-frame] Point-LIO would not restart — keeping the old instance")
                self.bridge = None
                if self.ride_z0 is None:
                    self._pin_height(b["z"])
                return
            if old_alive and age > KILL_RETRY_S and not b["retried"]:
                b["retried"] = True
                self._kill_lio()
            if not old_alive and age > BRIDGE_MAX_S:
                rospy.logwarn("[map-frame] Point-LIO did not come back in %.0fs", age)
                self.bridge = None
                self.ride_z0 = None
                self.lost = True
                self.det.reset()
                return
            msg = Odometry()
            msg.header.stamp = b["stamp"] + rospy.Duration.from_sec(age)
            msg.header.frame_id = self.frame
            msg.child_frame_id = b["child"]
            p, o = msg.pose.pose.position, msg.pose.pose.orientation
            p.x, p.y, p.z = b["x"], b["y"], self._height(b["z"])
            o.x, o.y, o.z, o.w = q_mul(b["q"], self.gyro.q)
            self._remember_z(p.z)
        self.pub_odom.publish(msg)


def main():
    rospy.init_node("map_frame")
    node = MapFrame()
    rospy.loginfo("[map-frame] %s → %s, lift rides from %s (%s)%s", RAW_ODOM, OUT_ODOM, IMU_TOPIC,
                  "acting on them" if ACT else "watching only",
                  ", logging to " + node.log.path if node.log else "")
    while not rospy.is_shutdown():
        time.sleep(0.1)
        node.tick()


if __name__ == "__main__":
    main()
