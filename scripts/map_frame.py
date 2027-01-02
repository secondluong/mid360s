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
in its doorway Point-LIO's own was off by several degrees. What the gyro itself
runs off meanwhile is seen by the car's walls in the lidar's own scans, and
taken out (CarWalls).
With MAP_ALONG_WALLS=true the heading out of a lift is put right by the walls
as well: a floor not drawn before is turned until its walls run the way those
last drawn before the ride do (_along_walls), the floors of a
building standing the same way round. Off unless asked for, and
config/common.env asks for it: through a car that shows the lidar no walls
(polished steel) the gyro alone left every floor 2–3° round from the last.
Which way is up comes from the accelerometer (Plumb): the new frame is tilted,
about where it was tied, until gravity is straight down in it (_level). A held
pose that the accelerometer has more than LEVEL_MAX_DEG off the vertical is set
upright before the new instance is tied to it (_held_up). With
MAP_KEEP_LEVEL=true the frame is also tilted on as Point-LIO's own map leans
(_keep_level): off unless asked for, and config/common.env asks for it, since
along the corridors of a building that lean cost 1.5 m of height on one floor
(out of doors, where Point-LIO's map closed by itself, it has cost 0.45 m in
200 m). With MAP_LEVEL_NEW=true a map begun on a wearer walking is levelled
once as well (_begun); on the one such walk recorded that put the height no
nearer, so it too is off unless asked for.
When the lift stops at a floor that was mapped before, the new instance's frame
is then fitted to that map by the walls and the ceiling (Floor, _back_on_floor).
So it is when such a floor is walked back to, by the stairs, with a Point-LIO
that has not drawn on it yet (_drawn_before).
Which floor that is goes by the height, and between two rides the height is
Point-LIO's, which drifts: a ride that begins where an earlier one ended is
counted from the height that one ended at (_landing).

Point-LIO restarting for any other reason is carried over the same way
(MAP_KEEP_ON_RESTART, on unless set to false): the watchdog killing it because
its pose ran away or its memory grew, a crash, the lidar's cable. The last
pose is carried on until the new instance is up and its frame laid on the old
one (_hold, _joined). The wearer does not stand still for that, so the held
pose walks on as the wearer was walking, turned by the gyro (_walk_on), and the
new frame is tied to where that has got to: a metre or two from the truth. It
is put right against the walls already drawn, where there are any within
JOIN_SHIFT_M that fit. A pose that runs away is not passed on (_ran_away), and
MyView is not told to start again, so what it has drawn it keeps.
An instance started in mid-walk is not as good as one started lying still: see
README, "Point-LIO 中途重启".

In smoke the lidar sees nothing at all, Point-LIO with it, and there is no
instance to restart that would: the pose is held where the device was last
seen from, Point-LIO is left alone, and /pointlio/sight says so. Once the
lidar sees again Point-LIO is started afresh and its map looked for in the
one drawn before, all the way round and as far as the wearer may have walked
(_into_smoke, _out_of_smoke, _find_the_map; sight.py for what was measured).
MAP_SMOKE=false leaves it as any other restart.

ELEVATOR_GUARD=watch runs the detector and logs what it would do, but changes
nothing. ELEVATOR_LOG_DIR keeps what the detector was fed, for replay_ride.py.

header.frame_id names that map. It changes only when continuity really is lost
(nothing to carry over yet, or /myview_relay/recalibrate asking for a new
start); the viewer and relay start a new map when they see it change, and
MyView clears what it had drawn.
"""

import bisect
import collections
import glob
import json
import math
import os
import struct
import subprocess
import threading
import time

import numpy as np

# The read-only levelling replay uses the same sensor math without a ROS node.
try:
    import rospy
except ModuleNotFoundError as exc:
    if __name__ == "__main__" or exc.name != "rospy":
        raise
    rospy = None
else:
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from std_msgs.msg import Bool, Header, String
    from node_kill import kill_node

from cloud_fields import cloud_array as cloud_xyz, columns, records
from elevator import G, RideDetector
from fusion import HEIGHT_CONFLICT, HEIGHT_DRIFT, Fusion, ImuClock, OpenHeight, age_ms, decide
from pace import STRIDE_M, GaitProfile, Pace, Shake, Stride
from revisit import History, Loop, Transition
from sight import BLIND_M, Paces, Sight, find_wide, range_counts
from smoke_stairs import StairEvidence
from tunnel import Motion, OpenRevisit, ReturnHeight, Tunnel, held, scan_faces

RAW_ODOM = os.environ.get("LIO_ODOM_OUT", "/pointlio/raw/odom")
RAW_CLOUD = os.environ.get("LIO_CLOUD_OUT", "/pointlio/raw/cloud_registered")
OUT_ODOM = os.environ.get("RELAY_ODOM_TOPIC", "/pointlio/odom")
OUT_CLOUD = os.environ.get("RELAY_CLOUD_TOPIC", "/pointlio/cloud_registered")
IMU_TOPIC = os.environ.get("RELAY_IMU_TOPIC", "/livox/imu")
SCAN_TOPIC = os.environ.get("DRIVER_CLOUD_TOPIC", "/livox/lidar")   # the lidar's own scans (CarWalls)
SIGHT_TOPIC = os.environ.get("SIGHT_TOPIC", "/pointlio/sight")   # whether the lidar sees, as JSON (_sight_said)
LIO_NODE = os.environ.get("LIO_NODE", "/laserMapping")
# In a tunnel Point-LIO is told what the wearer's steps say of his speed (on_scan, on_imu; tunnel.py, pace.py).
PACE_TOPIC = os.environ.get("LIO_PACE_TOPIC", "/pointlio/pace")
PACED_TOPIC = os.environ.get("LIO_PACED_TOPIC", "/pointlio/paced")   # what Point-LIO did with it, for the log
STRIDE_FIRST_M = float(os.environ.get("MAP_STRIDE_M", "%g" % STRIDE_M))   # a step, until this walk's own is known
STRIDE_HELD = 0.15     # tunnel.held's ratio over which a pose is held well enough to learn a stride from
STRIDE_SAID_M = 0.03   # the stride is logged again when it has changed by this
TUNNEL_EVERY = 5       # scans between two looked at for a tunnel: two a second, 18 ms each
PACE_EVERY = 20        # IMU samples between two words to Point-LIO: ten a second
WAY_HINT_S = 6.0       # a Point-LIO started in a tunnel is told for this long which way the wearer was going
NO_HINT = -10.0        # as tunnel_hold.hpp
ACT = os.environ.get("ELEVATOR_GUARD", "watch") == "true"
TUNNEL_HOLD = ACT and os.environ.get("MAP_TUNNEL_HOLD", "true") != "false"   # false: Point-LIO is told nothing
TUNNEL_RETURN = os.environ.get("MAP_TUNNEL_RETURN", "true") != "false"
ADAPTIVE_PACE = os.environ.get("MAP_ADAPTIVE_PACE", "watch").lower()
GAIT_GUARD = os.environ.get("MAP_GAIT_GUARD", "watch").lower()
LOOP_GUARD = os.environ.get("MAP_LOOP_GUARD", "watch").lower()
SHAFT_RETURN = os.environ.get("MAP_SHAFT_RETURN", "true").lower() == "true"
TRANSIENT_GUARD = os.environ.get("MAP_TRANSIENT_GUARD", "watch").lower()
KEEP_LEVEL = ACT and os.environ.get("MAP_KEEP_LEVEL", "false") == "true"   # off: see _keep_level
REVISIT = os.environ.get("MAP_REVISIT", "false").lower() if KEEP_LEVEL else "false"
LEVEL_TURN_BIAS = KEEP_LEVEL and os.environ.get("MAP_LEVEL_TURN_BIAS", "true").lower() == "true"
ALONG_WALLS = ACT and os.environ.get("MAP_ALONG_WALLS", "false") == "true"   # off: see _along_walls
LEVEL_NEW = ACT and os.environ.get("MAP_LEVEL_NEW", "false") == "true"     # off: see _begun
KEEP_MAP = ACT and os.environ.get("MAP_KEEP_ON_RESTART", "true") != "false"   # see _hold
SMOKE = KEEP_MAP and os.environ.get("MAP_SMOKE", "true") != "false"          # see _into_smoke
SMOKE_PDR = os.environ.get("MAP_SMOKE_PDR", "true") != "false"  # training overlay only, never a pose
SMOKE_STAIRS = os.environ.get("MAP_SMOKE_STAIRS", "true") != "false"
SMOKE_GIVE_UP_S = float(os.environ.get("MAP_SMOKE_GIVE_UP_S", "180"))   # out of the smoke this long and the map drawn
                       # before not found again: a new one is begun (_find_the_map). 0: never, the pose stays held
SMOKE_DUMP = os.environ.get("MAP_SMOKE_DUMP", "")   # a folder: what each search for the map was given, to look at after
MAX_SPEED = float(os.environ.get("LIO_MAX_SPEED_MPS", "10"))   # as lio_watchdog.py: faster is Point-LIO lost
MAX_RANGE = float(os.environ.get("LIO_MAX_RANGE_M", "5000"))   # as lio_watchdog.py: further from where its map began
CAR_MAX_M = float(os.environ.get("ELEVATOR_CAR_MAX_M", "3.5"))   # the most a lift car may reach: RideDetector.__init__
CAR_OUT_M = 2.5        # where the lidar reaches further than this the device is out of the car (cars reach 1.1 to
                       # 1.7 m, the lobbies before them 2.5 m and more) — unless it rode in a car that itself reached
CAR_OVER = 1.15        # more, behind a wall that mirrors: then this many times what that car reached (MapFrame.out_m)
LOG_DIR = os.environ.get("ELEVATOR_LOG_DIR", "")
# MyView's "测试数据记录" (entrypoint.sh): the file holds 1 while the
# test data are to be recorded, and what the detector is fed is then kept in
# RECORD_TEST_LOG_DIR. Looked at every few seconds; no file: RECORD_TEST.
RECORD_FLAG = os.environ.get("RECORD_TEST_FLAG", "")
RECORD_LOG_DIR = os.environ.get("RECORD_TEST_LOG_DIR", "")
RECORD_DEFAULT = os.environ.get("RECORD_TEST", "false") == "true"


def record_wanted(flag=None, default=None):
    """Whether test recording is enabled."""
    try:
        with open(RECORD_FLAG if flag is None else flag) as f:
            v = f.read().strip()
    except OSError:
        v = ""
    if v in ("0", "1"):
        return v == "1"
    return RECORD_DEFAULT if default is None else default

SKIP_FIRST = 3         # odometry messages of a new Point-LIO left to settle
RIDE_RESTART_WAIT_S = 2.2   # a lift ride is known: Point-LIO is restarted this long after. A restart took 4.2–4.9 s
                            # while `rosnode kill` took 0.7 s to ask and roslaunch waited 2 s (node_kill.py), and
                            # 2.1 s since. In a car with walls nobody walks off meanwhile, and by then the wearer
                            # stood still: every Point-LIO started in one was started "on the IMU as it reads"
                            # (lio_imu.py). Restarted at once, on one replay the wearer was still straightening
                            # up: it was started on gravity alone and lay 3.1° off where the others lay 2.0°
KILL_RETRY_S = 6.0
KILL_GIVE_UP_S = 15.0
BRIDGE_MAX_S = 20.0    # Point-LIO respawns in about 2 s (4 s until 2026-12-20: node_kill.py)
RUN_WINDOW_S = 0.5     # that speed is taken over this long: Point-LIO putting itself right is a step of a
                       # metre between two poses, and is not it
SLOW_RUN = 0.5         # of MAX_SPEED, kept up for SLOW_RUN_S: lost as well. A Point-LIO restarted in mid-walk
SLOW_RUN_S = 2.0       # left twice at 5 m/s gaining 0.75 m/s², and was 60 m off by the time it passed 10 m/s
CALM = 0.3             # of MAX_SPEED: it is held where it was when last no faster than this,
GAINING = 0.15         # or, leaving slowly, before it began to gain this much speed (m/s) every half second
GAINING_S = 3.0        # (looked for that far back)
TRAIL_S = 20.0         # how far back that is looked for
HOLD_AFTER_S = 1.0     # Point-LIO silent this long: its last pose is held (tick)
STALL_MAX_S = 3.0      # a pose stamped this long after the one before: it is restarted, where it has got to
                       # meanwhile it does not know (the relay used to start a new map after as long)
STUCK_S = 10.0         # silent this long it is restarted unasked: twice what a respawn takes
STAMP_BACK_S = 1.0     # a pose stamped this long before the one before it is none (_no_pose)
JOIN_SHIFT_M = 2.5     # a restart not for a lift: how far off the walls are looked for (as REFIT_SHIFT_M).
                       # Further, what fits best is too often somewhere else: looked for 7 m off, twice out of
                       # four the frame was put 4 m the wrong way, at 67% and 70%
JOIN_CLOUDS = 100      # scans kept until the new frame has been turned and fitted, then sent as one
WALK_ON_S = 8.0        # while Point-LIO is away the held pose walks on as the wearer did, for this long at most
WALK_ON_MPS = (0.2, 3.0)   # if that was at a speed between these
REACH_MAX_M = 150.0    # a scan reaching further is of a pose that ran away (the Mid-360 sees 70 m)
BEFORE_CAR_S = 30.0    # how far back the heading may be taken from (_orientation_for_ride)
EXIT_POSES = 80        # poses outside the car before the heading is taken again (8 s)
EXIT_MEAN = 20         # of which the last so many are averaged
EXIT_GIVE_UP_S = 40.0  # after the ride: not out of the car that long by then, the heading stays
LEVEL_MAX_DEG = 10.0   # a tilt beyond this is not believed of the accelerometer (_level)
HELD_UP_S = 3.0        # held this long, a pose's own tilt is read off the accelerometer, and one beyond LEVEL_MAX_DEG taken out (_held_up)
NEW_LEVEL_S = 10.0     # so long after a map is begun its frame is levelled by the accelerometer, once (_begun),
NEW_LEVEL_DEG = 1.0    # if it lies this far off level: less is what the accelerometer reads wrong on a walker
LEVEL_EVERY_S = 0.25   # sensor-time cadence for continuous levelling
LEVEL_WINDOW_S = 16    # by what the accelerometer read over the last so many seconds,
LEVEL_MIN_S = 0.8 * LEVEL_WINDOW_S  # minimum covered interval after a restart or gap
LEVEL_STEP_DEG = 0.2   # first valid reading after collecting a window
LEVEL_RATE_DEG_S = 0.2  # Point-LIO leaned 0.03 °/s outdoors, 0.1 °/s fresh from a car
LATE_POSES = 20        # a ride seen only when over: its height is travelled in this many poses (2 s),
LATE_STEP_M = (0.15, 0.4)   # at this much a pose at least and at most
LANDING_SETTLE_S = 0.5  # at most half a second to show a stop correction while still in the car

# Out of smoke (MapFrame._into_smoke, _find_the_map).
SMOKE_BACK_S = 3.0     # the pose held is the last one from a scan that saw, if that is no longer ago than this
SMOKE_REACH_M = (5.0, 50.0)   # the map drawn before is looked for as far as was walked in the smoke: at least, at most
SMOKE_CLOUDS = 200     # scans it is looked for with: the last so many (20 s)
SMOKE_EVERY = 100      # poses between one look and the next (10 s)
SMOKE_FIT = 0.75       # share of the walls seen that must land on walls drawn before,
SMOKE_CLEAR = 0.12     # and this much more than anywhere else they might
SMOKE_WALLS = 300      # wall cells seen, at least, for a place to be told by them

# Coming back to a floor already mapped (Floor, find_floor).
CELL = 0.1             # m, the grid a floor's walls are remembered on
FLOOR_HALF_M = 16.0    # how far around the device the walls are compared
FLOOR_SHIFT_M = 1.5    # the most the map is moved to fit, each way
FLOOR_TURN_DEG = 5.0   # and turned,
FLOOR_WIDE_DEG = 16.0  # or this far when that is not enough (find_floor): 12° out after stairs and three rides
FLOOR_FIT = 0.6        # share of the new wall cells that must land on old ones
FLOOR_SAME_M = 1.2     # the device this close to the height a floor was walked at is on that floor
STOOD_M = 0.25         # a scan taken less far than this from the last one counted says nothing more of that
                       # height: the device stood, or lay (Floor.add)
ARRIVE_M = 2.5         # a lift's stop this close to it may be at that floor too, if its walls say so (_which_floor):
                       # less than a storey, and the height walked out of doors has come back 1.8 m out
LANDING_NEAR_M = 5.0   # a ride beginning or ending this near, in plan, where one did before,
LANDING_SAME_M = 1.5   # and this near in height, is at that landing again (_landing)
BANK_M = 10.0          # a ride beginning this near, in plan, where the last one ended, with no stairs walked since
STOREY_M = 2.8         # and less than a storey from it in height, begins on the floor that one ended on
STAIRS_M = 1.0         # the height changing by this much
STAIRS_RUN_M = 8.0     # within this much of path is the stairs, or a ramp, and no level floor (_on_one_floor)
WALKED_SEEN = 100      # a floor walked back to is fitted to if it was drawn in this many scans (20 s): not a
                       # landing of the stairs
WALKED_TRIES = 8       # times over, REFIT_CLOUDS scans each: the way back to what was drawn may be through
                       # what was not
WALKED_FIT = 0.8       # and by this share of the walls, not FLOOR_FIT: nothing says the device is there, as a
                       # lift's stop does, and on the last stairs up to a floor its walls fitted 2.5 m and
                       # 3.5 m off, at 63–78%; where they were, 86–100%
FLOOR_CLOUDS = 40      # scans the fit is made with: the last ones, once Point-LIO has settled
REFIT_CLOUDS = 100     # scans after that for the second, finer fit (10 s of walking)
REFIT_SHIFT_M = 2.5    # the first fit can leave 4° of turn, and that is 1.5 m after 10 s of walking
REFIT_TURN_DEG = 3.0
REFIT_WIDE_DEG = 6.0
LIFT_FIT_MAX_S = 5.0   # do not apply a late solution to a wearer already well past the lobby
TOP_CELL = 0.2         # m, the grid the ceiling's height is remembered on
TOP_MIN = 200          # ceiling cells seen both times, for the height to be taken from them
TOP_SPREAD_M = 0.15    # and half of them within this of each other
TOP_REACH_M = 2.0      # they must spread this far (std, both ways) for a slope to be taken from them
TOP_SLOPE = 0.18       # the steepest slope believed, m/m (10°); a new instance has come out 5.4° tilted

# Which way the walls run (wall_run, MapFrame._along_walls).
RUN_BAND_M = 0.5       # points this far above and below the lidar: walls, however low the ceiling is over it
RUN_FAR_M = 15.0       # and no further from it in plan
RUN_BIN = 0.05         # m, the cells they are counted in
RUN_LEAST = 600        # cells with a point in them, for anything to be said: Point-LIO sends on one point in 0.2 m
RUN_CLOUDS = 50        # scans' worth one reading is made of (5 s): all of them out of a lift, every other one elsewhere
RUN_SHARP = 2.5        # the walls bunch this many times better along their own axes than 45° from them,
RUN_NEXT = 1.8         # and than along any others 10° or more from those, for a reading to be gone by
RUN_STEP_M = 3.0       # readings are kept this far apart: where the wearer stands has no more say than where he walked
RUN_LAST = 6           # the last so many such readings say how the walls drawn before run (_walls_run),
RUN_SEEN = 3           # and there must be this many, for a floor to be turned to them
RUN_MAX_DEG = 12.0     # further round than this is not the heading a ride was given having run off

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


def q_rotate(q, ax, ay, az):
    """Rotate one vector without allocating the matrix used for point clouds."""
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    xw, yw, zw = x * w, y * w, z * w
    return ((1.0 - 2.0 * (yy + zz)) * ax + 2.0 * (xy - zw) * ay + 2.0 * (xz + yw) * az,
            2.0 * (xy + zw) * ax + (1.0 - 2.0 * (xx + zz)) * ay + 2.0 * (yz - xw) * az,
            2.0 * (xz - yw) * ax + 2.0 * (yz + xw) * ay + (1.0 - 2.0 * (xx + yy)) * az)


def q_vertical(q, ax, ay, az):
    """Third row of q_matrix applied to a body-frame acceleration."""
    x, y, z, w = q
    return 2.0 * (x * z - y * w) * ax + 2.0 * (y * z + x * w) * ay + (1.0 - 2.0 * (x * x + y * y)) * az


def q_turn(v):
    """Rotation vector (rad) → quaternion."""
    return _q_turn_xyz(v[0], v[1], v[2])


def _q_turn_xyz(x, y, z):
    """Scalar form for gyro integration, without a temporary rotation vector."""
    a = math.sqrt(x * x + y * y + z * z)
    half = a * 0.5
    k = math.sin(half) / a if a > 1e-9 else 0.5
    return (x * k, y * k, z * k, math.cos(half))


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
        self.lost_t = None              # when samples were last lost

    def add(self, t, wx, wy, wz):
        dt = t - self.t if self.t is not None else 0.0
        self.t = t
        if dt > 0.2:
            self.ref = None             # samples lost: the turn in between is unknown
            self.lost_t = t
        elif dt > 0:
            b = self.bias
            turn = _q_turn_xyz((wx - b[0]) * dt, (wy - b[1]) * dt, (wz - b[2]) * dt)
            x, y, z, w = q_mul(self.q, turn)
            n = math.sqrt(x * x + y * y + z * z + w * w)
            self.q = (x / n, y / n, z / n, w / n)
        self.hist.append((t, self.q))
        cutoff = t - 1.0
        while self.hist[0][0] < cutoff:
            self.hist.popleft()

    def at(self, t):
        """self.q as it was at t; poses are stamped a little behind the IMU."""
        hist = self.hist
        # Recent scans need only a few steps. For delayed poses, search the
        # ordered IMU epoch; _imu_break clears it when the clock resets.
        if len(hist) > 8 and t < hist[-8][0]:
            i = bisect.bisect_left(hist, (t,))
            while hist[i][0] == t:  # a later sample exists at least at hist[-8]
                i += 1
            return hist[i - 1 if i else 0][1]
        for ts, q in reversed(hist):
            if ts <= t:
                return q
        return hist[0][1] if hist else self.q

    def scan_orientation(self, stamp, pose, target):
        """Rotate the last LIO pose to mid-scan, or keep it if IMU coverage is incomplete."""
        if (not 0 < target-stamp < .4 or not self.hist
                or stamp < self.hist[0][0] or target > self.hist[-1][0]
                or (self.lost_t is not None and stamp < self.lost_t)):
            return pose

        # Adjacent integrated quaternions are on the same continuous arc.
        # Interpolate at both endpoints instead of rounding down twice.
        def between(t, before, after):
            ts, q = before
            if ts == t:
                return q
            u = (t-ts)/(after[0]-ts)
            v = tuple((1-u)*a + u*b for a, b in zip(q, after[1]))
            norm = math.hypot(*v)
            return tuple(a/norm for a in v) if norm > 0 else None

        later = end = None
        for sample in reversed(self.hist):
            ts = sample[0]
            # Even a short hole inside the interval invalidates the turn.
            if later is not None and ts < target and not 0 < later[0]-ts <= .02:
                return pose
            if ts <= target and end is None:
                end = between(target, sample, later)
            if ts <= stamp:
                start = between(stamp, sample, later)
                if start is None or end is None or not all(map(math.isfinite, (*start, *end))):
                    return pose
                return q_mul(q_mul(pose, q_inv(start)), end)
            later = sample
        return pose

    def learn(self, t, q_lio):
        """Learn in one LIO frame until forget(); return the gyro sample used at t."""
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
        return g

    def forget(self):
        """Point-LIO restarted: its next orientation is in another frame."""
        self.ref = None


class WalkingAxis:
    """How this device is worn. Learn from straight walks in sight, not from
    which way a firefighter happens to face when the smoke closes in."""

    def __init__(self):
        self.start = None
        self.samples = collections.deque(maxlen=15)

    def see(self, t, x, y, z, q, paces, good):
        if not good:
            self.start = None
            return
        here = (t, x, y, z, q, paces.n, paces.m)
        prev = self.start
        if prev is None or t < prev[0]:
            self.start = here
            return
        if t - prev[0] < 2.0:
            return
        self.start = here
        t0, x0, y0, z0, q0, n0, m0 = prev
        dx, dy = x - x0, y - y0
        d = math.hypot(dx, dy)
        if not (t - t0 < 2.3 and 1.5 <= d <= 3.6 and abs(z - z0) < 0.4
                and 3 <= paces.n - n0 <= 5 and paces.m > m0
                and abs(sum(a*b for a, b in zip(q, q0))) > math.cos(math.radians(12))):
            return
        # Map travel direction expressed in the sensor's axes, averaged over the endpoints.
        r, s = q_matrix(q0), q_matrix(q)
        axis = tuple(((r[0][i] + s[0][i])*x + (r[1][i] + s[1][i])*y) / (2*d)
                     for x, y in ((dx, dy), (-dy, dx)) for i in range(3))
        self.samples.append((t, axis, d / (paces.m - m0)))

    def fit(self, t):
        recent = [(v, k) for ts, v, k in self.samples if 0 <= t - ts < 180]
        if len(recent) < 2:
            return None
        mean = tuple(sum(a) / len(recent) for a in zip(*(v for v, k in recent)))
        norm = math.sqrt(sum(a*a for a in mean) / 2)
        if norm < 0.9 or sum(a*b for a, b in zip(mean, recent[-1][0])) < 1.5:
            return None
        return tuple(a / norm for a in mean), min(1.25, max(0.75, float(np.median([k for v, k in recent]))))


class SmokePDR:
    """An independent, horizontal training trace. Never used by Point-LIO,
    the map search, lift detector, or /odom. No assumed mounting direction."""

    def __init__(self, t, q, bias, fit, origin):
        self.t, self.q, self.bias = t, q, tuple(bias)
        self.start = t
        self.axis, self.scale = fit
        self.x, self.y, self.z = origin
        self.path = [list(origin)]
        self.distance = 0.0
        self.previous = None
        self.intervals = collections.deque(maxlen=4)
        self.stop = None
        self.vertical = StairEvidence(t) if SMOKE_STAIRS else None

    def add(self, t, a, w, length):
        """One IMU sample (m/s², rad/s); length is zero except at a step."""
        if self.stop:
            return
        dt, self.t = t - self.t, t
        if not 0 <= dt <= 0.2 or not all(map(math.isfinite, (*a, *w, length, *self.q, *self.bias))):
            self.stop = "imu"
            return
        # Carry the last lidar attitude, bias frozen at entry. Gravity corrects
        # roll and pitch slowly; it cannot correct heading.
        q = q_mul(self.q, q_turn(tuple((v - b)*dt for v, b in zip(w, self.bias))))
        g = math.sqrt(sum(v*v for v in a))
        x, y, up = move_point((q, (0, 0, 0)), *a)
        if self.vertical is not None:
            self.vertical.add(t, up, length > 0)
        if 0.8*G < g < 1.2*G:
            q = q_mul(q_turn((y*dt/(5*g), -x*dt/(5*g), 0)), q)
        self.q = q
        if not length:
            return
        # Best planar rotation of both forward and left: forward alone
        # points almost straight down when bending over in the fire drill.
        fx, fy, _ = move_point((q, (0, 0, 0)), *self.axis[:3])
        lx, ly, _ = move_point((q, (0, 0, 0)), *self.axis[3:])
        x, y = fx + ly, fy - lx
        alignment = math.hypot(x, y)  # 1 + cos(tilt from the learned walking frame)
        if alignment < 0.5:
            self.stop = "tilt"
            return
        h = math.atan2(y, x)
        prev, self.previous = self.previous, (t, h, length, alignment)
        if not prev or t - prev[0] > 1.2:
            self.intervals.clear()
            return   # an isolated jolt is not evidence of travel
        self.intervals.append(t - prev[0])
        turn = abs(math.atan2(math.sin(h - prev[1]), math.cos(h - prev[1])))
        # A regular upright walk resembles the calibration. In a crouch,
        # shuffling or handling equipment, a swing is much less informative.
        steady = (min(alignment, prev[3]) > 1.85 and 0.4 <= self.intervals[-1] <= 0.8
                  and (len(self.intervals) >= 3 or min(length, prev[2]) >= 0.45)
                  and max(self.intervals) - min(self.intervals) <= 0.25)
        if steady:
            # A second regular step confirms the first. Don't lose a full
            # stride at every start; don't restore an isolated turn.
            if len(self.intervals) == 1 and turn < math.radians(15):
                self.advance(prev[1], min(0.85, prev[2] * self.scale))
            d = min(0.85, length * self.scale) * min(1.0, max(0.0, (math.radians(60) - turn) / math.radians(40)))
        else:
            d = min(0.8, 1.1 * (length / 0.97)**(1/0.6) * self.scale)
            d *= max(0.0, 1.0 - turn / math.radians(35))
        self.advance(h, d)

    def advance(self, h, d):
        self.x += d * math.cos(h)
        self.y += d * math.sin(h)
        self.distance += d
        if not self.drifted() and d > 0:
            self.path.append([round(self.x, 2), round(self.y, 2), self.z])

    def drifted(self):
        return self.t - self.start > 90 or self.distance > 35

    def report(self, seconds):
        # Operational display limits, not a statistical accuracy guarantee.
        if self.stop:
            return {"status": self.stop}
        if self.vertical and self.vertical.events:
            # A horizontal trace on the entry floor would now be misleading.
            return {"status": "vertical"}
        if seconds > 90 or self.drifted():
            return {"status": "drift"}
        return {"status": "estimate", "path": self.path}


LIVOX_POINT = np.dtype([("dt", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                        ("r", "u1"), ("tag", "u1"), ("line", "u1")])
# Read the three adjacent floats together, keeping the full wire stride.
_LIVOX_SCAN_POINT = np.dtype({
    "names": ["xyz", "r"],
    "formats": [("<f4", 3), "u1"],
    "offsets": [LIVOX_POINT.fields[key][1] for key in ("x", "r")],
    "itemsize": LIVOX_POINT.itemsize,
})


def _livox_arrays(buff, reflectivity):
    """Decode a CustomMsg without per-point ROS objects or validity checks."""
    sec, nsec, name = struct.unpack_from("<III", buff, 4)
    at = 16 + name + 16   # header; then timebase, point_num, lidar_id, rsvd[3]
    (count,) = struct.unpack_from("<I", buff, at)
    pts = np.frombuffer(buff, dtype=_LIVOX_SCAN_POINT, count=count, offset=at + 4)
    # Keep each axis contiguous for the per-scan range tests.
    xyz = pts["xyz"].copy(order="F")
    intensity = pts["r"] if reflectivity else None
    return sec + nsec * 1e-9, xyz, intensity


def _finite_returns(xyz, intensity):
    finite = np.isfinite(xyz)
    if not finite.all():
        valid = finite.all(axis=1)
        xyz = xyz[valid]
        if intensity is not None:
            intensity = intensity[valid]
    return xyz, intensity


def livox_xyz(buff, reflectivity=False):
    """Return stamp and finite (n, 3) float32 lidar coordinates, optionally with reflectivity."""
    stamp, xyz, intensity = _livox_arrays(buff, reflectivity)
    xyz, intensity = _finite_returns(xyz, intensity)
    return (stamp, xyz, intensity) if reflectivity else (stamp, xyz)


def _livox_scan(buff, *, count_distant=True):
    """Decode and count ranges in the live scan path."""
    stamp, xyz, intensity = _livox_arrays(buff, True)
    # Keep the range array local to counting: carrying it into the
    # occasional tunnel fit raises peak memory by one float per point.
    counts = range_counts(xyz, require_finite=True, count_distant=count_distant)
    if counts is None:
        # A finite squared range implies finite coordinates, but overflow
        # alone must not remove a finite point from the geometry.
        xyz, intensity = _finite_returns(xyz, intensity)
        counts = range_counts(xyz, count_distant=count_distant)
    return stamp, xyz, intensity, counts


def bunched(xy, angles, cell, far, *, batch_points=24576, per_direction=False):
    """How well the points xy (n, 2), none further than `far` from (0, 0),
    bunch along axes turned by each of angles (rad): walls that run along
    the axes fall into few cells of `cell` m, each way."""
    if not len(xy) or not len(angles):
        return np.zeros(len(angles))
    # Pack both perpendicular directions into one stream. Keep the same
    # projection order and floor before the integer offset (negative bins).
    points = np.ascontiguousarray(xy.T)
    c, s = np.cos(angles), np.sin(angles)
    k = len(angles)
    axes = np.empty((2*k, 2), dtype=c.dtype)
    axes[:k, 0] = c
    axes[:k, 1] = s
    np.negative(s, out=axes[k:, 0])
    axes[k:, 1] = c
    span = int(2 * far / cell) + 4
    dtype = np.result_type(points, axes)
    reuse = dtype == np.float64 and np.dtype(np.intp).itemsize == dtype.itemsize
    limit = batch_points if reuse else 16384
    batch = min(len(axes), max(1, limit // len(xy)))
    if not per_direction:
        offsets = (np.arange(batch, dtype=np.intp) * span + span // 2)[:, None]
    # Reuse bounded scan-local buffers; do not share scratch space with
    # the concurrent floor search, or form two full projection products.
    projected = np.empty((batch, len(xy)), dtype=dtype)
    indices = projected.view(np.intp) if reuse else np.empty(projected.shape, dtype=np.intp)
    scores = np.empty(len(axes))
    for start in range(0, len(axes), batch):
        directions = axes[start:start + batch]
        n = len(directions)
        w, idx = projected[:n], indices[:n]
        np.einsum("ij,jk->ik", directions, points, out=w)
        w /= cell
        np.floor(w, out=w)
        # The view shares storage, not values. Convert the floored numbers
        # before adding offsets; flat contiguous views avoid a 2-D overlap copy.
        idx.ravel()[:] = w.ravel()
        if per_direction:
            # Separate histograms need only a scalar shift to centre each row.
            idx += span // 2
            h = np.empty((n, span), dtype=np.intp)
            for row in range(n):
                h[row] = np.bincount(idx[row], minlength=span)
        else:
            idx += offsets[:n]
            h = np.bincount(idx.ravel(), minlength=n * span).reshape(n, span)
        h = h[:, 1:] + h[:, :-1]   # include both cells at a wall edge
        scores[start:start + n] = np.einsum("ij,ij->i", h, h)
    return scores[:k] + scores[k:]


def _car_basis(e1, up):
    """Rows of the level frame: e1, up × e1, up."""
    # One pair of 3-vectors per scan: avoid the general batched cross
    # product and stacking its result into a second array.
    e2 = (up[1]*e1[2] - up[2]*e1[1],
          up[2]*e1[0] - up[0]*e1[2],
          up[0]*e1[1] - up[1]*e1[0])
    return np.array([e1, e2, up])


def _car_projection(xyz, rotation):
    """Level the scan in the gyro frame, keeping double precision."""
    n = len(xyz)
    if not (8192 < n <= 24576 and xyz.dtype == np.float32 and xyz.flags.f_contiguous):
        return xyz.astype(np.float64) @ rotation.T
    # Typical Livox scans have ~20k points, stored one axis at a time.
    # Cast half at a time to bound scratch space. Balanced halves avoid a
    # single-row tail, which can round differently in matrix-vector kernels.
    mid = n // 2
    # Range, height filtering and wall sampling read one axis at a time.
    p = np.empty(xyz.shape, dtype=np.float64, order="F")
    np.matmul(xyz[:mid].astype(np.float64), rotation.T, out=p[:mid])
    np.matmul(xyz[mid:].astype(np.float64), rotation.T, out=p[mid:])
    return p


class CarWalls:
    """How fast the heading carried by the gyro runs off, by the walls of a
    lift car.

    Through a ride the heading is the gyro's (_orientation_for_ride,
    _leave_car), less the bias learnt against Point-LIO before the car. That
    bias is good to 0.1 °/s: learnt while walking it swings by as much, and
    the gyro's own wanders (at rest 2.65 °/s about one axis, 1.99 six minutes
    later). A ride is 40–50 s from the last pose outside the car to the
    eighth second out of it: on a recorded walk the three rides turned the
    map -1.0°, +1.8° and +1.8°, and the floor walked back to by the stairs
    was drawn a second time 2° round.

    A lift car does not turn, and it is a box. So in a frame that the gyro
    alone turns, its walls stay where they are, and as much as they are seen
    to turn there the gyro has run off. Which way they run is where the
    points, laid flat, bunch most along two axes at right angles (bunched),
    so it is known to a quarter turn, which is enough: it is followed from
    one scan to the next. Only in a small place (CAR_OUT_M, as everywhere),
    and only by what is within that of the lidar and near its own height.

    On that walk the walls turned -1.3° in the gyro's frame through the first
    ride and +4.2° through the other two (one stay in the car, the wearer
    out of it for 4 s at the stop between), which is what the map was then
    found turned by. Not at one rate: 1° of the first while the wearer
    walked in and turned round, nothing for 20 s standing, and in the second
    stay nothing for 20 s and then 0.15 °/s, held another way. A bias learnt
    at a walk is not the bias of the gyro held still at another tilt, so no
    better bias is made of it for the seconds either side; what the walls
    say is taken as it is, for as long as they are seen (turned).
    """

    BIN = 0.03         # m, the histograms' cells
    BAND_M = 0.8       # points this far above and below the lidar
    NEAR_M = 0.3       # and further than this from it: nearer is the wearer
    MOST = 4000        # points looked at, of a scan
    LEAST = 800        # fewer in the band: nothing said
    SHARP = 2.0        # the walls bunch this many times better along their own axes than 45° from them
    KEEP_S = 300.0
    GAP_S = 4.0        # after this long unseen they are looked for all round again
    MIN_S = 5.0        # they must have been watched this long,
    MIN_N = 30         # in this many scans, for what they say to be gone by,
    END_S = 2.0        # and the first and the last so long of it are what is compared
    MAX_RATE = math.radians(0.3)  # the gyro running off faster than this (per second),
    MAX_STEP = math.radians(1.0)  # and this much more, is not believed of it

    def __init__(self, far=CAR_OUT_M):
        self.far = far
        self.up = None       # the accelerometer over the last second or so: which way is up in the lidar
        self.ref = None      # the gyro's own axis the walls' direction is counted from
        self.rows = collections.deque()   # (t, which way the walls run, rad)
        self.misses = 0
        self.searched = None

    def add_imu(self, ax, ay, az):
        if self.up is None:
            self.up = [ax, ay, az]
        else:
            u = self.up
            u[0] += 0.005 * (ax - u[0])
            u[1] += 0.005 * (ay - u[1])
            u[2] += 0.005 * (az - u[2])

    def bunched(self, xy, angles):
        """How well the points xy (n, 2) bunch along axes turned by each of angles."""
        # The full scan buffers are gone by now. A larger batch saves
        # passes here without growing the concurrent floor search.
        # On short rows the extra bincount calls cost more than the shifts.
        return bunched(xy, angles, self.BIN, self.far, batch_points=49152,
                       per_direction=len(xy) >= 3000)

    def _fine_scores(self, xy, fine, coarse_angle, coarse_score):
        """Reuse the coarse winner only if the fine grid hits it exactly."""
        mid = len(fine) // 2
        if fine[mid] != coarse_angle:
            return self.bunched(xy, fine)
        other = self.bunched(xy, np.concatenate((fine[:mid], fine[mid + 1:])))
        # Restore angle order so argmax still takes the first of tied walls.
        scores = np.empty(len(fine))
        scores[:mid] = other[:mid]
        scores[mid] = coarse_score
        scores[mid + 1:] = other[mid:]
        return scores

    # Older NumPy releases can round linear interpolation differently.
    _LINEAR_REACH = np.lib.NumpyVersion(np.__version__) >= "1.22.0"

    def _reach(self, r, seen):
        """80th percentile of the visible horizontal ranges, or None."""
        if np.count_nonzero(seen) < self.LEAST:
            return None
        values = r[seen]  # partition a copy: r must still line up with the scan
        if not self._LINEAR_REACH or len(values) < 2:
            return float(np.percentile(values, 80, overwrite_input=True))
        pos = (len(values) - 1) * 0.8
        i = int(pos)
        frac = pos - i
        values.partition((i, i + 1))
        lo, hi = float(values[i]), float(values[i + 1])
        if not math.isfinite(hi):
            return float(np.percentile(values, 80, overwrite_input=True))
        # Match NumPy's linear interpolation from the nearer end: even a
        # one-ulp difference can change whether the car is searched.
        return lo + (hi - lo) * frac if frac < 0.5 else hi - (hi - lo) * (1 - frac)

    def add_scan(self, t, xyz, gyro_q, gravity=None, idle=False):
        """A scan of the lidar (n, 3), its own frame, and the gyro's
        orientation at its time. Returns how far it reaches sideways (as
        scan_reach), or None."""
        if gravity is None:
            gravity = self.up
        if gravity is None or not len(xyz):
            return None
        near = self.rows and 0 <= t-self.rows[-1][0] < self.GAP_S
        # In a stationary, non-box-shaped space the full angular search
        # can fail ten times a second indefinitely. Probe every ~0.3 s
        # only after repeated misses. Never thin a tracked wall or ride.
        if (idle and not near and self.misses >= 10 and self.searched is not None
                and 0 <= t-self.searched < 0.25):
            return None
        self.searched = t
        u = np.asarray(gravity)
        norm = np.linalg.norm(u)
        if not norm > 1e-6:
            return None
        R = np.asarray(q_matrix(gyro_q))
        up = R @ (u / norm)      # in the gyro's frame
        if self.ref is None or abs(self.ref @ up) > 0.8:
            self.ref = np.eye(3)[int(np.argmin(np.abs(up)))]
            self.rows.clear()
        e1 = self.ref - (self.ref @ up) * up
        e1 /= np.linalg.norm(e1)
        p = _car_projection(xyz, _car_basis(e1, up) @ R)
        r = np.hypot(p[:, 0], p[:, 1])
        seen = r > self.NEAR_M
        reach = self._reach(r, seen)
        if reach is None:
            return None
        while self.rows and self.rows[0][0] < t - self.KEEP_S:
            self.rows.popleft()
        if reach > self.far:
            return reach
        # Reuse the scan-local mask. Subsample the indices in scan order
        # before copying coordinates so the search holds only selected points.
        seen &= r < self.far
        del r
        seen &= p[:, 2] > -self.BAND_M
        seen &= p[:, 2] < self.BAND_M
        ids = np.flatnonzero(seen)
        del seen
        ids = ids[::max(1, len(ids) // self.MOST)]
        if len(ids) < self.LEAST:
            return reach
        # Gather each axis directly in the layout used by all three searches.
        xy = np.empty((len(ids), 2), dtype=p.dtype, order="F")
        xy[:, 0] = p[:, 0][ids]
        xy[:, 1] = p[:, 1][ids]
        del p, ids
        last = self.rows[-1] if self.rows else None
        near = last is not None and 0 <= t - last[0] < self.GAP_S
        self.misses += 1
        if near:
            cand = last[1] + np.radians(np.arange(-2.0, 2.01, 0.25))
        else:
            cand = np.radians(np.arange(0.0, 90.0, 1.0))
        s = self.bunched(xy, cand)
        i = int(s.argmax())
        if near and i in (0, len(cand) - 1):
            return reach      # not where they were: left for now, looked for all round after GAP_S
        fine = cand[i] + np.radians(np.arange(-0.5 if not near else -0.2, 0.51 if not near else 0.21, 0.05))
        f = self._fine_scores(xy, fine, cand[i], s[i])
        th = float(fine[int(f.argmax())])
        if f.max() < self.SHARP * self.bunched(xy, np.array([th + math.pi / 4]))[0]:
            return reach      # no box
        if last is not None:
            th += round((last[1] - th) / (math.pi / 2)) * (math.pi / 2)   # the quarter turn nearest where they were
        self.rows.append((t, th))
        self.misses = 0
        return reach

    def turned(self, t0, t1):
        """How far the walls turned in the gyro's frame between t0 and t1,
        rad: by that much the heading the gyro carried over that time has run
        ahead. None if they were not watched long enough to say.

        From the first two seconds they were seen to the last two (the
        median of each: one scan is good to 0.5°, and the Mid-360's pattern
        makes every other one read alike). Not a rate fitted through all of
        it: it is not one rate. See the class."""
        # The scan callback is the only writer. Take a snapshot before
        # iterating: IMU/odometry no longer wait for the wall search.
        rows = [r for r in self.rows.copy() if t0 <= r[0] <= t1]
        if len(rows) < self.MIN_N or rows[-1][0] - rows[0][0] < self.MIN_S:
            return None
        first = float(np.median([th for t, th in rows if t <= rows[0][0] + self.END_S]))
        last = float(np.median([th for t, th in rows if t >= rows[-1][0] - self.END_S]))
        if abs(last - first) > self.MAX_RATE * (rows[-1][0] - rows[0][0]) + self.MAX_STEP:
            return None
        return last - first


def move_point(T, x, y, z):
    q, (dx, dy, dz) = T
    a, b, c = q_rotate(q, x, y, z)
    return a + dx, b + dy, c + dz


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


def tie_heading(hold_xyz, hold_q, new_xyz, new_q):
    """As tie_frames, but only the heading is the held pose's; which way is
    up stays the new instance's own. For when the IMU was away as well (the
    lidar's cable): how the device was tipped meanwhile nobody knows, and a
    fresh Point-LIO starts out level to a few degrees."""
    _, _, z, w = q_mul(hold_q, q_inv(new_q))
    n = math.hypot(z, w) or 1.0
    q = (0.0, 0.0, z / n, w / n)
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


def _tilt_rotation(slope):
    """Rotate the normal (sx, sy, 1) onto vertical, or return None if level."""
    grade = math.hypot(*slope)
    if not grade:
        return None
    # Both the ceiling plane and gravity ratios give rise/run, not radians.
    scale = math.atan(grade) / grade
    return _q_turn_xyz(slope[1] * scale, -slope[0] * scale, 0.0)


def shift_frame(T, yaw, pivot, d, slope=(0.0, 0.0)):
    """T followed by a turn of yaw (rad) about the vertical through pivot
    (x, y, z), a move by d, and a tilt about where that leaves pivot which
    lifts what lies along x and y by slope (m/m)."""
    c, s = math.cos(yaw), math.sin(yaw)
    x, y, z = T[1][0] - pivot[0], T[1][1] - pivot[1], T[1][2]
    q = q_mul((0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), T[0])
    t = (c * x - s * y + pivot[0] + d[0], s * x + c * y + pivot[1] + d[1], z + d[2])
    tilt = _tilt_rotation(slope)
    if tilt is not None:
        about = [p + m for p, m in zip(pivot, d)]
        t = [a + r for a, r in zip(about, move_point((tilt, (0.0, 0.0, 0.0)), *[v - a for v, a in zip(t, about)]))]
        q, t = q_mul(tilt, q), tuple(t)
    return (q, t)


class TurnBias:
    """Estimate a body-fixed accelerometer offset, not a grade of the path.

    Across a short turn gravity in the raw LIO frame is nearly constant.
    After subtracting the wearer's acceleration, the change in horizontal
    readings should be (mean R_after - mean R_before) @ bias. No absolute
    height, floor, heading or return to a known position is required.
    """

    def __init__(self):
        self.turns = collections.deque(maxlen=16)
        self.bias = None

    def observe(self, rows, plumb, vertical):
        # Ten complete one-second rows, disjoint from the last accepted
        # turn. A pose gap discards Plumb's rows, not a sensor calibration.
        expired = False
        while self.turns and rows[-1][1] - self.turns[0][0] > 600.:
            self.turns.popleft()
            expired = True
        if expired:
            self.bias = self._fit()
        if len(rows) < 10 or (self.turns and rows[-10][0] <= self.turns[-1][0]):
            return
        rows = rows[-10:]
        if any(not .9 <= r[1]-r[0] <= 1.1 or r[5] < 175 for r in rows):
            return
        # Stair landings combine a sharp turn with changing vertical speed.
        # Veto training there; never use a small rise as a zero-height target.
        heights = [sum(p*u for p, u in zip(plumb.where(t)[1:], vertical))
                   for t in [rows[0][0]] + [r[1] for r in rows]]
        if max(heights) - min(heights) > math.hypot(*vertical):  # over one metre
            return

        # Average three staggered four-second measurements on each side
        # so one footfall at the middle velocity cannot dominate a turn.
        speed = plumb._centered_speed
        rotation = np.zeros((2, 3))
        change = np.zeros(2)
        for start in (0, 1, 2, 4, 5, 6):
            part = rows[start:start+4]
            a, b = part[0][0], part[-1][1]
            n = sum(r[5] for r in part)
            weight = (-1. if start < 4 else 1.) / 3.
            rotation += weight * sum(r[7][:2] for r in part) / n
            acceleration = np.sum([r[2:4] for r in part], axis=0) / n
            change += weight * (acceleration - np.subtract(speed(b), speed(a)) / (b-a))
        if not (np.linalg.norm(rotation) >= 1.2 and np.linalg.norm(change) <= .32):
            return
        self.turns.append((rows[-1][1], rotation, change))
        self.bias = self._fit()

    def _fit(self):
        if len(self.turns) < 6:
            return None
        # Yaw alone cannot identify the vertical component. Regularize
        # toward zero and require prediction of *other* turns to improve.
        a = np.vstack([r[1] for r in self.turns])
        y = np.concatenate([r[2] for r in self.turns])
        normal = a.T @ a + .5 * np.eye(3)
        rhs = a.T @ y
        error = 0.
        for _, block, observed in self.turns:
            other = np.linalg.solve(normal - block.T @ block, rhs - block.T @ observed)
            residual = observed - block @ other
            error += residual @ residual
        if error >= .6 * (y @ y) or error > len(self.turns) * .07**2:
            return None
        bias = np.linalg.solve(normal, rhs)
        return bias if np.linalg.norm(bias) <= .15 else None


class Plumb:
    """Which way is up in Point-LIO's own frame, by the accelerometer.

    Point-LIO's map does not stay level. After two floors of stairs it lay
    2.3° off: the floor there rose 0.66 m in 20 m of walking. Round the
    outside of a building, with no ceiling and the ground seen only far off,
    it leaned another 1–2° in a minute, and back in the lobby the walk had
    come out 0.95 m above where it left. Both times the accelerometer, turned
    into the frame by the pose, read that same lean whichever way the device
    faced, and the height taken along what it read as up closed to 0.03 m.

    The accelerometer turned into the frame is gravity plus the wearer's own
    acceleration. Over a window that averages to the change of speed over its
    length, which the poses give, so what is left is gravity. On a map known
    to be level, 6 s of walking read within 0.4° of it mostly and 1.2° at
    worst, 12 s within 0.3° and 0.9°.
    """

    SKIP_S = 2.0       # after the instance starts: its first poses still swing (5° in one window)
    MIN_S = 5.0        # less than this is not averaged
    MAX_S = 20         # the last so many seconds are kept
    ONCE_S = 15        # and so many are read for levelling a new instance in one go
    SPEED_S = 0.5      # the speed is taken over this much of the track
    HALF_SPEED_S = 0.15  # continuous levelling: either side of each IMU window endpoint
    POSE_AGE_S = 0.4
    PENDING_S = 0.25   # wait for a newer pose, never extend POSE_AGE_S

    def __init__(self, t0, *, turn_bias=LEVEL_TURN_BIAS):
        self.t0 = t0
        self.turn_bias = TurnBias() if turn_bias else None
        self.rows = []     # per second: [first t, last t, sum xyz, samples, initial speed, sum rotation]
        self.track = collections.deque()   # (t, x, y, z) of the poses of the last MAX_S seconds
        self.v = None      # m/s along x and y, by them
        self.pending = collections.deque(maxlen=64)  # about 50 samples at 200 Hz
        self.level_due = None
        self.first_level = True
        self._centered_cache = None

    def add_pose(self, t, x, y, z=0.0):
        track = self.track
        if track and not 0 < t - track[-1][0] < self.POSE_AGE_S:
            if self.turn_bias and t <= track[-1][0]:
                self.turn_bias = TurnBias()
            track.clear()   # poses lost: no speed across that, and nothing averaged across it
            self.rows.clear()
            self.pending.clear()
            self.v = None
            self.level_due = None
            self.first_level = True
            self._centered_cache = None
        track.append((t, x, y, z))
        while t - track[0][0] > self.MAX_S + 1.0:
            track.popleft()
        target = t - self.SPEED_S
        # At 10 Hz the last pose at or before the half-second mark is
        # usually five or six samples back. Check the timestamps before
        # taking that shortcut; gaps and other rates still use where().
        if len(track) >= 7 and track[-7][0] <= target < track[-5][0]:
            was = track[-6] if track[-6][0] <= target else track[-7]
        else:
            was = self.where(target)
        dt = t - was[0]
        if 0.6 * self.SPEED_S <= dt <= 1.5 * self.SPEED_S:
            self.v = ((x - was[1]) / dt, (y - was[2]) / dt)

    def defer(self, t, gyro_q, ax, ay, az):
        """Keep the gyro orientation at sample time, not at eventual delivery."""
        while self.pending and t - self.pending[0][0] > self.PENDING_S:
            self.pending.popleft()
        self.pending.append((t, gyro_q, ax, ay, az))

    def catch_up(self, anchor, imu_t):
        """Use a late pose only for samples it precedes and still covers."""
        stamp, offset = anchor
        while self.pending:
            t, gyro_q, ax, ay, az = self.pending[0]
            if t - stamp >= self.POSE_AGE_S:
                break  # a newer pose may cover this and the rest
            self.pending.popleft()
            if (t >= stamp and 0 <= imu_t - t <= self.PENDING_S
                    and (not self.rows or t > self.rows[-1][1])):
                self.add(t, q_mul(offset, gyro_q), ax, ay, az)

    def where(self, t):
        """(t, x, y, z) of the last pose at or before t, or of the oldest kept."""
        track = self.track
        # Speed samples are usually only five poses back. For the much older
        # tilt pivot, bisect rather than walking half the window.
        if len(track) > 8 and t < track[-8][0]:
            i = bisect.bisect_left(track, (t,))
            if i and track[i][0] != t:
                i -= 1
            return track[i]
        for row in reversed(track):
            if row[0] <= t:
                return row
        return track[0]

    def add(self, t, q, ax, ay, az):
        """An accelerometer sample (m/s², body frame) and the body's orientation in the frame then."""
        if t < self.t0 + self.SKIP_S or self.v is None:
            return
        rows = self.rows
        if not rows or t - rows[-1][0] >= 1.0:
            rows.append([t, t, 0.0, 0.0, 0.0, 0, self.v, np.zeros((3, 3)) if self.turn_bias else None])
            del rows[:-self.MAX_S]
        x, y, z = q_rotate(q, ax, ay, az)
        row = rows[-1]
        row[1] = t
        row[2] += x
        row[3] += y
        row[4] += z
        row[5] += 1
        if self.turn_bias:
            row[7] += q_matrix(q)

    def _xy_at(self, t):
        """Interpolate within the continuous pose history; the caller checks coverage."""
        i = bisect.bisect_left(self.track, (t,))
        b = self.track[i]
        if b[0] == t:
            return b[1:3]
        a = self.track[i-1]
        u = (t - a[0]) / (b[0] - a[0])
        return a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2])

    def _centered_speed(self, t):
        half = self.HALF_SPEED_S
        x0, y0 = self._xy_at(t - half)
        x1, y1 = self._xy_at(t + half)
        return (x1 - x0) / (2 * half), (y1 - y0) / (2 * half)

    def _centered_end(self):
        # A trailing speed belongs to an earlier time. In a turn the
        # mismatch looks like tilt. Use the newest IMU row with poses
        # on both sides of its endpoint.
        end = len(self.rows)
        while end and self.rows[end-1][1] + self.HALF_SPEED_S > self.track[-1][0]:
            end -= 1
        return end

    def has_level_window(self):
        """Check time coverage only; slope still checks sample density and gravity."""
        end = self._centered_end()
        return end > 0 and self.rows[end-1][1] - self.rows[0][0] >= LEVEL_MIN_S

    def slope(self, last=ONCE_S, least=MIN_S, *, centered=False):
        """Which way is up, over the last so many seconds: (along x, along y,
        when), the first two m/m, how much the frame's points have to rise
        for it to be level, the third the middle of the time that was read
        over. None if less than `least` seconds were seen."""
        if not self.rows or self.v is None:
            return None
        end = self._centered_end() if centered else len(self.rows)
        if not end:
            return None
        start = max(0, end - last - 1)
        first, final = self.rows[start], self.rows[end-1]
        seconds = final[1] - first[0]
        if seconds < least:
            return None
        if centered:
            if first[0] - self.HALF_SPEED_S < self.track[0][0]:
                return None
            # Appending poses cannot change bracketed speeds. IMU rows only
            # grow at the tail; include its count for late additions. Cache
            # the raw slope, never its projection through the changing map.
            key = (first[0], final[1], final[5])
            if self._centered_cache is not None and self._centered_cache[0] == key:
                return self._centered_cache[1]
        rows = self.rows[start:end]
        n = sum(r[5] for r in rows)
        if n < 50 * seconds:
            return None
        if centered:
            v0 = self._centered_speed(rows[0][0])
            v1 = self._centered_speed(rows[-1][1])
        else:
            v0, v1 = rows[0][6], self.v
        x = sum(r[2] for r in rows) / n - (v1[0] - v0[0]) / seconds
        y = sum(r[3] for r in rows) / n - (v1[1] - v0[1]) / seconds
        z = sum(r[4] for r in rows) / n
        if centered and self.turn_bias and seconds >= LEVEL_MIN_S and z > .5 * G:
            self.turn_bias.observe(rows, self, (x, y, z))
            if self.turn_bias.bias is not None:
                dx, dy, dz = sum(r[7] for r in rows) @ self.turn_bias.bias / n
                x, y, z = x - float(dx), y - float(dy), z - float(dz)
        result = (x / z, y / z, (first[0] + final[1]) / 2) if z > 0.5 * G else None
        if centered:
            self._centered_cache = key, result
        return result


class Climb:
    """How far up or down the device has gone since Point-LIO's last pose, by
    the accelerometer: for the stairs, while Point-LIO is away (_hold).

    The held pose kept its height, and a restart on a flight of stairs came
    back 0.6–0.7 m above the wearer (replayed twice), for good. The speed
    there was does not say: flights and landings take turns every few
    seconds, and of the two replays one was killed stepping onto a flight
    from a landing and the other the other way round.

    So the accelerometer along the vertical (the pose's, carried by the gyro)
    is summed twice from the last pose on. Its start is a filter fed every
    pose while there are poses: height, vertical speed and what the
    accelerometer reads at rest, following the poses at RATE.

    On two recorded walks, Point-LIO taken away for 3.5 s from every half
    second of them: on the stairs the height was 0.58 m out at the median
    left as it was (0.71 m one time in ten, 0.77 at worst) and 0.07 m carried
    (0.18, and 0.86 once, stepping off the last stair). On level floors it
    is the other way: 0.02–0.06 m left as it was, up to 0.43 m carried.
    Hence LEAST_M: less than that is a level floor and the height stays, and
    over 542 gaps on level floors nothing was changed; on the stairs 0.07 m
    at the median, 0.22 one time in ten, 0.55 at worst. Replayed, killed
    half way down a flight: 0.18 m below the same walk not killed when it
    was tied on, where it had been 0.60 m above. And TRUST_M: after a
    lift ride, or the frame being moved, the filter is some seconds behind
    (the 0.43 m), which shows in the poses not being where it has them.
    RATE 0.4–2.5 rad/s and a fit over the last 3–8 s were tried on the same
    gaps: all worse on one count or the other. One staircase, one wearer.
    """

    RATE = 1.0       # rad/s
    TRUST_M = 0.05   # a pose further than this from where the filter had it: not to be gone by
    TRUST_S = 5.0    # for this long after
    LEAST_M = 0.3

    def __init__(self):
        self.z = None        # m, map frame, at the last sample
        self.v = 0.0         # m/s
        self.rest = None     # m/s²: the accelerometer along the vertical with the device at rest
        self.t = None        # of the last sample
        self.was = collections.deque(maxlen=100)   # (t, z) of the last half second: poses are stamped behind
        self.pose_t = None
        self.pose_z = None
        self.off_t = None    # the last pose that was not where the filter had it

    def add(self, t, up):
        """An accelerometer sample: m/s² along the vertical."""
        if self.rest is None:
            self.rest = up
        dt = t - self.t if self.t is not None else 0.0
        self.t = t
        if not 0.0 <= dt < 0.1:
            self.z = None    # samples lost: from the next pose again
        elif self.z is not None:
            self.v += (up - self.rest) * dt
            self.z += self.v * dt
            self.was.append((t, self.z))

    def forget(self):
        """The poses are not to be followed for now (a lift ride)."""
        self.z = None

    def pose(self, t, z):
        """Point-LIO's height at t, map frame."""
        dt = t - self.pose_t if self.pose_t is not None else -1.0
        self.pose_t, self.pose_z = t, z
        had = None
        if self.z is not None and 0.0 < dt < 0.5:
            # add() stops tracking on time reversal. Include the last sample
            # at exactly t, even if several samples share that timestamp.
            i = bisect.bisect_right(self.was, (t, math.inf))
            if i:
                had = self.was[i - 1][1]
        if had is None or abs(z - had) > 0.5:
            self.z, self.v, self.off_t = z, 0.0, t
            self.was.clear()
            return
        e = z - had
        k = self.RATE * dt
        self.z += 3 * k * e
        self.v += 3 * k * self.RATE * e
        self.rest -= k * self.RATE * self.RATE * e
        if abs(e) > self.TRUST_M:
            self.off_t = t

    def sure(self):
        """As of the last pose: the poses have been where the filter had them for long enough."""
        return self.z is not None and self.off_t is not None and self.pose_t - self.off_t > self.TRUST_S

    def since_pose(self):
        """m gone up since the last pose."""
        return self.z - self.pose_z if self.z is not None and self.pose_z is not None else 0.0


def wall_cells(xyz, z, upper=1.5):
    """Grid cells (packed) with a point in the band around a sensor at height z:
    walls and furniture, not the floor or the ceiling."""
    xy = xyz[(xyz[:, 2] > z + 0.2) & (xyz[:, 2] < z + upper), :2]
    ij = np.floor(xy / CELL).astype(np.int64) + (1 << 30)
    return np.unique((ij[:, 0] << 32) | ij[:, 1])


def top_cells(xyz, z):
    """The highest point in each TOP_CELL of plan, of those well above a
    sensor at height z: the ceiling. Returns (packed cells, sorted; heights)."""
    up = xyz[xyz[:, 2] > z + 0.8]
    ij = np.floor(up[:, :2] / TOP_CELL).astype(np.int64) + (1 << 30)
    # A refit can contain 100 scans of the same ceiling. Reduce directly
    # into local cells, in packed-key order. Never allocate a full outdoor
    # extent for sparse returns or a single distant point.
    if len(up) >= 4096 and up.dtype.kind == "f":
        i, j = ij.T
        x0, y0 = int(i.min()), int(j.min())
        stride = int(j.max()) - y0 + 1
        size = (int(i.max()) - x0 + 1) * stride
        if size <= min(262144, 4 * len(up)):
            heights = np.full(size, -np.inf, dtype=up.dtype)
            np.maximum.at(heights, (i - x0) * stride + (j - y0), up[:, 2])
            used = np.flatnonzero(heights > -np.inf)
            row, col = np.divmod(used, stride)
            return ((row + x0) << 32) | (col + y0), heights[used]
    key = (ij[:, 0] << 32) | ij[:, 1]
    order = np.argsort(key)
    key, h = key[order], up[order, 2]
    if not len(key):
        return key, h
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    return key[first], np.maximum.reduceat(h, first)


class WallHistory:
    """Separate repeated map-frame wall observations from transient cells.

    Keep only a short history of ordinary individual scans. A dense scan
    gets one vote per cell, not one per point. No interpolation across
    floors, LIO instances, frame adjustments or missing scans.
    """

    def __init__(self):
        self.owner = None
        self.scans = collections.deque(maxlen=7)

    def stable(self, owner, stamp, cells):
        if self.scans and owner == self.owner and self.scans[-1][0] == stamp:
            return set()
        if owner != self.owner or (self.scans and not 0 < stamp-self.scans[-1][0] < 0.6):
            self.scans.clear()
        self.owner = owner
        twice, stable = set(), set()
        for t, old in reversed(self.scans):
            if stamp-t > 1.5:
                break
            same = cells.intersection(old)
            if stamp-t >= 0.35:
                # Current plus a more recent match plus this older one.
                stable.update(twice.intersection(same))
            twice.update(same)
        self.scans.append((stamp, cells))
        return stable


def _ceiling_support(xy):
    """Inlier mask supporting a tilt, or None for an effectively narrow ceiling."""
    centered = xy - xy.mean(axis=0)
    variance, axes = np.linalg.eigh(centered.T @ centered / len(xy))
    if variance[0] < TOP_REACH_M**2:
        return None
    # A few distant returns can give a thin corridor a very large apparent
    # width. Measure distance in units of each principal axis's own spread
    # so a long corridor does not mask outliers across it.
    short, long = (centered @ axes).T
    core = short**2 / variance[0] + long**2 / variance[1] <= 3.0**2
    if not core.all():
        points = xy[core]
        if len(points) < TOP_MIN:
            return None
        points -= points.mean(axis=0)
        if np.linalg.eigvalsh(points.T @ points / len(points))[0] < TOP_REACH_M**2:
            return None
    return core


class Floor:
    """What a floor looked like, so that the map can be laid back on it when a
    lift brings the device there again.

    A floor is a height the device was carried at, whichever way it got
    there. Counted in lift rides alone, a walk down the stairs and back up by
    lift ended two floors above where it began, on a floor never seen.
    """

    def __init__(self, level):
        self.level = level     # the device's height in the map while it was walked on, m (the mean; add)
        self.paces = 0         # over this many scans, each taken a step on from the last,
        self.at = None         # the last of them here: (x, y)
        self.lift_z = None     # and its height when it last stood in a lift car here
        self.seen = 0
        self.since = None      # when it was begun, on the IMU's clock (MapFrame._no_stairs)
        self.inst = None       # the Point-LIO instance that last drew on it (MapFrame.inst),
        self.tried = None      # and the one whose frame was last laid on it, or was to be and would not fit
        self.cells = set()     # where its walls are
        self.top = {}          # cell → ceiling height
        self.band = set()      # narrow walls for independent lift checks

    def add(self, xyz, z, inst=None, at=None, cells=None):
        """A scan (map frame) taken on this floor with the device at height z,
        at (x, y) where that is known.

        The level is the height the device was walked at, so a scan taken
        where the last one counted was is not counted again. Counted scan by
        scan, it was the height the device lay at: switched on an hour before
        the walk on the floor of a room, then carried 100 m about that storey
        0.9 m higher, the storey's level was 0.1 m. A lift ride back to it,
        seen only when over, put the trajectory there (_rode_unseen), 0.77 m
        under the wearer's back for the next 12 m.
        """
        self.seen += 1
        self.inst = inst
        if at is None or self.at is None or math.hypot(at[0] - self.at[0], at[1] - self.at[1]) >= STOOD_M:
            self.paces += 1
            self.level += (z - self.level) / self.paces
            if at is not None:
                self.at = (at[0], at[1])
        self.cells.update(wall_cells(xyz, z).tolist() if cells is None else cells)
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
        if slope:
            # A plane through the differences, without the cells that are something else.
            center = xy.mean(axis=0)
            A = np.column_stack([np.ones(len(d)), xy - center])
            fit = np.array([np.median(d), 0.0, 0.0])
            for within in (0.4, 0.2, 0.1, 0.1):
                ok = np.abs(d - A @ fit) < within
                if ok.sum() < TOP_MIN:
                    break
                fit = np.linalg.lstsq(A[ok], d[ok], rcond=None)[0]
            else:
                support = _ceiling_support(xy[ok])
                if support is not None:
                    if not support.all():
                        core = np.flatnonzero(ok)[support]
                        fit = np.linalg.lstsq(A[core], d[core], rcond=None)[0]
                    lo, hi = np.percentile(d - A @ fit, [25, 75])
                    if hi - lo < TOP_SPREAD_M and math.hypot(fit[1], fit[2]) < TOP_SLOPE:
                        fit[0] -= center @ fit[1:]  # return the plane at the map origin
                        return tuple(map(float, fit))
        lo, mid, hi = np.percentile(d, [25, 50, 75])
        return (float(mid), 0.0, 0.0) if hi - lo < TOP_SPREAD_M else None


class LoopCheck:
    """Check whether another part of the SAME floor fits just as well.

    Use the existing FFTs. Look farther for rivals than the distance the
    map is allowed to move; a rival can veto a fit, never become the fit.
    The preference for smaller motion is a prior, not identifying evidence.
    """
    REACH = 5.0
    SEPARATION = 0.8
    TURN = 6.0
    MARGIN = 0.05
    MIN_CELLS = 80

    def __init__(self):
        m = int(round(self.REACH/CELL))
        self.shifts = np.arange(-m, m+1)*CELL
        # Negative FFT indices are the negative displacements.
        self.idx = np.ix_(np.arange(-m, m+1), np.arange(-m, m+1))
        self.peaks = np.zeros((2*m+1, 2*m+1))
        self.turns = []
        self.status = "no_fit"
        self.score = self.rival = 0.
        self.cells = 0

    def observe(self, corr, deg, count):
        support = corr[self.idx] / count
        np.maximum(self.peaks, support, out=self.peaks)
        self.turns.append((deg, float(support.max())))

    def finish(self, best, m, limit):
        _, deg, i, j, grid, self.score, _ = best
        dx, dy = (i-m)*CELL, (j-m)*CELL
        self.cells = int(grid.sum())
        far = (self.shifts[:, None]-dx)**2 + (self.shifts[None, :]-dy)**2
        other = self.peaks[far >= self.SEPARATION**2 - 1e-9].max()
        self.rival = max(float(other), max((v for d, v in self.turns if abs(d-deg) >= self.TURN), default=0.))
        if self.cells < self.MIN_CELLS:
            self.status = "sparse"
        elif max(abs(i-m), abs(j-m)) == m or abs(deg) >= limit-0.01:
            self.status = "boundary"
        elif self.score-self.rival < self.MARGIN:
            self.status = "ambiguous"
        else:
            self.status = "unique"


def _floor_window(x, y, pivot, degrees, reach):
    """Bound every rotated wall point, including an off-centre view.

    The original 32 m window still decides which observations count.
    Each point sweeps at most |x|(1-cos a) + |y|sin a along x (and vice
    versa), so entire unused strips can be skipped for all trial angles.
    """
    n = int(2 * FLOOR_HALF_M / CELL)
    origin = np.floor(np.asarray(pivot) / CELL).astype(np.int64) - n//2
    a = math.radians(min(180., degrees))
    c, s = 1 - math.cos(a), math.sin(min(a, math.pi/2))
    pad = reach + 1  # include the half-weight neighbour of an exact match
    sizes = (64, 80, 96, 120, 128, 144, 160, 192, 216, 240, 256, 288, 300, 320, 336, 360, 384)

    def axis(u, v, at, start):
        delta = c * np.abs(u) + s * np.abs(v)
        # Round outward at cell boundaries, even after subtracting the pivot.
        low = max(start, math.floor((at + np.min(u - delta)) / CELL - 1e-7))
        high = min(start + n - 1, math.floor((at + np.max(u + delta)) / CELL + 1e-7))
        if high < low:
            return None
        # Either pad the full map once, or leave a margin on both sides
        # of the observations. Neither allows a cyclic FFT match.
        need = min(n + pad, high - low + 1 + 2*pad)
        size = next((k for k in sizes if k >= need), need)
        left = max(start, low - pad)
        return left, min(start + n, high + pad + 1) - left, size

    rows = axis(x, y, pivot[0], origin[0])
    cols = axis(y, x, pivot[1], origin[1])
    if rows is not None and cols is not None:
        return rows, cols


def find_floor(cells, xy, pivot, turn_deg=FLOOR_TURN_DEG, shift_m=FLOOR_SHIFT_M, step_deg=0.5, wide_deg=0.0,
               check=None, min_fit=FLOOR_FIT):
    """Where new wall points xy (n, 2) fit remembered wall cells: (yaw rad about
    pivot, dx, dy, share of the new cells that land on or beside old ones).

    Occupancy grids around pivot, correlated for every turn and shift within
    turn_deg and shift_m. A fit that needs less moving is preferred a little,
    so that a plain corridor does not slide the map along itself.

    Turns out to wide_deg are tried only when the first pass falls short
    of min_fit or hits the turn limit: after three rides and two other floors the
    heading came back 7.5° out, and a search to 5° stopped at 5.0°. Each turn
    costs about 30 ms on an A55, so not always.
    """
    m = int(round(shift_m / CELL))
    # An FFT correlates on a torus. Without a guard strip, walls 31.5 m
    # apart can look like a perfect 0.5 m shift across the 32 m window.
    # Protect the rival search too. For local views crop the old map to
    # the furthest possible rotated observation plus the entire search.
    reach = max(m, int(round(check.REACH / CELL)) if check is not None else 0)
    xy = np.asarray(xy, np.float64)
    relative = xy - pivot
    if not len(relative) or not len(cells):
        return 0.0, 0.0, 0.0, 0.0
    x, y = np.ascontiguousarray(relative.T)
    window = _floor_window(x, y, pivot, max(turn_deg, wide_deg), reach)
    if window is None:
        return 0.0, 0.0, 0.0, 0.0
    (x0, width, nx), (y0, height, ny) = window
    shape = (nx, ny)

    # Rotation must not improve the score simply by hiding unmatched
    # walls beyond the 32 m window. Only points originally in the window
    # can be lost; distant returns outside it throughout never count.
    n = int(2 * FLOOR_HALF_M / CELL)
    origin = np.floor(np.asarray(pivot) / CELL).astype(np.int64) - n//2
    original = np.floor(xy / CELL).astype(np.int64) - origin
    inside = ((original >= 0) & (original < n)).all(axis=1)

    def grid(i, j, observed=False):
        ok = (i >= 0) & (i < width) & (j >= 0) & (j < height)
        g = np.zeros(shape, np.float32)
        g[i[ok], j[ok]] = 1
        lost = 0
        if observed and not ok.all():
            clipped = inside & ~ok
            if clipped.any():
                # Quantise and deduplicate at this turn, just like g.
                lost = np.unique((i[clipped] << 32) | (j[clipped] & 0xFFFFFFFF)).size
        return g, lost

    keys = np.fromiter(cells, np.int64, len(cells))
    ref = np.stack([(keys >> 32) - (1 << 30), (keys & 0xFFFFFFFF) - (1 << 30)], axis=1)
    a, _ = grid(ref[:, 0] - x0, ref[:, 1] - y0)
    # A cell either way still counts, the walls being 5 cm of noise thick, but
    # half: with all three alike a turn of 2° goes unnoticed within 5 m.
    near = np.maximum.reduce([a, np.roll(a, 1, 0), np.roll(a, -1, 0), np.roll(a, 1, 1), np.roll(a, -1, 1)])
    fa = np.fft.rfft2(a + near)  # integer weights 2 and 1
    shifts = np.arange(-m, m + 1) * CELL
    cost = 0.02 * np.hypot(shifts[:, None], shifts[None, :])
    idx = np.ix_(np.arange(-m, m+1), np.arange(-m, m+1))
    # Only these displacements need the second half of the inverse FFT.
    # Keep zero first and negative shifts at the end, as in LoopCheck.
    rows = np.r_[0:reach+1, -reach:0]

    def look(turns, best):
        for deg in turns:
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            # Quantise on the map grid before changing to local indices.
            # Otherwise a grid resize can put a wall in a different cell.
            b, lost = grid(np.floor((c*x - s*y + pivot[0]) / CELL).astype(np.int64) - x0,
                           np.floor((s*x + c*y + pivot[1]) / CELL).astype(np.int64) - y0,
                           observed=True)
            total = float(b.sum())
            if total < 1:
                continue
            total += lost
            partial = np.fft.ifft(fa * np.conj(np.fft.rfft2(b)), axis=0)
            corr = np.fft.irfft(partial[rows], n=ny)
            # Recover exact half-cell votes. A different FFT size must
            # not break a tie between repeated bays or change a veto.
            np.rint(corr, out=corr)
            corr *= 0.5
            if check is not None:
                check.observe(corr, deg, total)
            want = corr[idx] / total - cost - 0.002 * abs(deg)
            i, j = np.unravel_index(want.argmax(), want.shape)
            if best is None or want[i, j] > best[0]:
                best = (want[i, j], deg, i, j, b, float(corr[i-m, j-m] / total), total)
        return best

    def fit(best):
        _, _, i, j, b, _, total = best
        return float((near * np.roll(b, (i - m, j - m), axis=(0, 1))).sum() / total)

    best = look(np.arange(-turn_deg, turn_deg + 0.01, step_deg), None)
    if wide_deg > turn_deg and (best is None or abs(best[1]) > turn_deg - 0.01 or fit(best) < min_fit):
        more = np.arange(turn_deg + step_deg, wide_deg + 0.01, step_deg)
        best = look(np.r_[-more[::-1], more], best)
    if best is None:
        return 0.0, 0.0, 0.0, 0.0
    if check is not None:
        check.finish(best, m, max(turn_deg, wide_deg))
    return math.radians(best[1]), shifts[best[2]], shifts[best[3]], fit(best)


class WallWindow:
    """One observation, compared to several possible floors before FFT fitting."""
    N = int(2 * FLOOR_HALF_M / CELL)

    def __init__(self, xy, pivot, turn_deg=0.0):
        pivot = np.asarray(pivot, np.float64)
        self.lo = np.floor(pivot / CELL).astype(np.int64) - self.N // 2
        # Mark each cell once, regardless of how many scans saw the wall.
        i, j = np.floor(np.asarray(xy, np.float64) / CELL).astype(np.int64).T
        i -= self.lo[0]
        j -= self.lo[1]
        ok = (i >= 0) & (i < self.N) & (j >= 0) & (j < self.N)
        occupied = np.zeros((self.N, self.N), bool)
        occupied[i[ok], j[ok]] = True
        self.rows, self.cols = occupied.nonzero()
        self.rx = self.ry = self.pad = 0
        if turn_deg and len(self.rows):
            # Far walls sweep farther than the former 8 m estimate. Bound
            # both axes of each occupied cell, including its outer edge
            # and the neighbour counted by find_floor. Keep the old
            # allowance near the device, and reuse the bounds across floors.
            a = math.radians(turn_deg)
            c, s = 1 - math.cos(a), math.sin(a)
            x = np.abs(self.rows + self.lo[0] + 0.5 - pivot[0] / CELL) + 0.5
            y = np.abs(self.cols + self.lo[1] + 0.5 - pivot[1] / CELL) + 0.5
            base = round(a * FLOOR_HALF_M / (2 * CELL))
            self.rx = np.maximum(base, np.ceil(c*x + s*y).astype(np.intp) + 1)
            self.ry = np.maximum(base, np.ceil(s*x + c*y).astype(np.intp) + 1)
            self.pad = int(max(self.rx.max(), self.ry.max()))

    def coverage(self, cells, reach_m):
        """Share with an old wall within the allowed translation and turn."""
        if not len(self.rows) or not len(cells):
            return 0.0
        shift = int(round(reach_m / CELL))
        r = shift + self.pad
        side = self.N + 2 * r
        keys = np.fromiter(cells, np.int64, len(cells))
        i = (keys >> 32) - (1 << 30) - self.lo[0] + r
        j = (keys & 0xFFFFFFFF) - (1 << 30) - self.lo[1] + r
        ok = (i >= 0) & (i < side) & (j >= 0) & (j < side)
        if not ok.any():
            return 0.0
        # Summed area table with a zero border. Query only observed cells.
        c = np.zeros((side + 1, side + 1), np.int32)
        c[i[ok] + 1, j[ok] + 1] = 1
        c.cumsum(axis=1, dtype=np.int32, out=c)
        c.cumsum(axis=0, dtype=np.int32, out=c)
        x, y = self.rows + r, self.cols + r
        rx, ry = shift + self.rx, shift + self.ry
        x0, x1 = x - rx, x + rx + 1
        y0, y1 = y - ry, y + ry + 1
        count = c[x1, y1] - c[x0, y1] - c[x1, y0] + c[x0, y0]
        return float((count > 0).mean())


def may_fit(cells, xy, pivot, reach_m):
    """Single-floor precheck. Reuse WallWindow when comparing several floors."""
    return WallWindow(xy, pivot).coverage(cells, reach_m)


def ambiguous_floor(floors, chosen, walls, here, found):
    """Veto a loop between near-identical storeys when height cannot choose.

    Try the *same* horizontal transform on neighbouring floors. No second
    FFT search while the sensor callbacks are waiting. This can reject a
    match, never select a different level or move the pose by itself.
    """
    rivals = [f for f in floors if abs(f.level-chosen.level) >= 2.0 and
              abs(abs(f.level-here[2])-abs(chosen.level-here[2])) <= 0.5]
    if not rivals:
        return False
    yaw, dx, dy, fit = found
    c, s = math.cos(yaw), math.sin(yaw)
    pivot = np.asarray(here[:2])
    moved = (walls-pivot) @ np.array([[c, s], [-s, c]]) + pivot + (dx, dy)
    window = WallWindow(moved, pivot)
    return any(window.coverage(f.cells, CELL) >= max(FLOOR_FIT, fit-0.06) for f in rivals)


def returning_shaft(landings, boarding, z, floors):
    """Potential return to a previously ridden floor, not proof of car
    identity. Use the unpinned height and the position before the ride."""
    if boarding is None or len(floors) != 1:
        return None
    floor = floors[0]
    if floor.seen < WALKED_SEEN or abs(floor.level-z) > .7 or not floor.band:
        return None
    nearby = [p for p in landings if abs(p[2]-z) < LANDING_SAME_M and
              math.dist(p[:2], boarding[:2]) < BANK_M]
    if len(nearby) != 1 or abs(nearby[0][2]-z) > .7:
        return None
    old = nearby[0]
    if REFIT_SHIFT_M < math.dist(old[:2], boarding[:2]) < LANDING_NEAR_M:
        return tuple(boarding[:2]), tuple(old[:2])


def shaft_fit(band, xyz, here, shaft, previous=None):
    """Only walls propose a rigid motion. The shaft may veto it, never
    supply it. No snapping to a shaft, no floor change, no Z or tilt."""
    current, old = shaft
    mask = (xyz[:, 2] > here[2]+.2) & (xyz[:, 2] < here[2]+.85)
    walls = thin(xyz[mask])[:, :2]
    check = LoopCheck()
    fit = find_floor(band, walls, here[:2], 14., LoopCheck.REACH, 1., check=check)
    yaw, dx, dy, overlap = fit
    move = shift_frame(IDENTITY, yaw, here, (dx, dy, 0.))
    car = move_point(move, *current, 0.)[:2]
    gap = math.dist(old, car)
    status = check.status
    if status == "unique":
        if check.cells < 300 or overlap < WALKED_FIT or check.score < .70:
            status = "weak"
        elif gap > 1.0 or math.hypot(dx, dy) > LANDING_NEAR_M:
            status = "shaft_mismatch"
        elif previous is None:
            status = "pending"
        else:
            pivot, first = previous
            prior = shift_frame(IDENTITY, first[0], pivot, (first[1], first[2], 0.))
            if (math.dist(pivot[:2], here[:2]) < .45 or abs(pivot[2]-here[2]) > .35
                    or abs(first[0]-yaw) > math.radians(2.)
                    or math.dist(move_point(prior, *here), move_point(move, *here)) > .35
                    or math.dist(move_point(prior, *current, 0.)[:2], car) > .35):
                status = "disagree"
            else:
                status = "confirmed"
    return status, fit, (check.cells, check.score, check.rival, gap)


def distant_floor(floors, z):
    """Diagnostic only. No tie-breaking between well observed storeys."""
    known = [f for f in floors if f.seen >= WALKED_SEEN and abs(f.level-z) < 4.5]
    if len(known) == 1 and abs(known[0].level-z) >= ARRIVE_M and known[0].band:
        return known[0]


def distant_fit(floor, windows):
    """A hypothesis, never a map transform. Require two disjoint views and
    independent ceiling evidence. Even exact matches may be on other floors."""
    estimates = []
    for here, xyz in windows:
        walls = xyz[(xyz[:, 2] > here[2]+.2) & (xyz[:, 2] < here[2]+.85), :2]
        check = LoopCheck()
        yaw, dx, dy, fit = find_floor(floor.band, walls, here[:2], 8., LoopCheck.REACH, 1., check=check)
        if check.status != "unique":
            return (check.status,)
        if fit < WALKED_FIT or check.cells < 300:
            return ("weak",)
        move = shift_frame(IDENTITY, yaw, here, (dx, dy, 0.))
        xyz = xyz @ np.asarray(q_matrix(move[0]), np.float32).T + np.asarray(move[1], np.float32)
        keys, top = top_cells(xyz, here[2])
        gaps = [floor.top[k]-v for k, v in zip(keys.tolist(), top.tolist()) if k in floor.top]
        if len(gaps) < TOP_MIN:
            return ("no_ceiling",)
        lo, dz, hi = np.percentile(gaps, [25, 50, 75])
        # A looser spread than for committing a single fit; require agreement
        # between views instead. Never substitute the wearer's former height.
        if hi-lo > .25 or abs(dz-(floor.level-here[2])) > .35:
            return ("ceiling",)
        estimates.append((move, yaw, dz, fit))
    (first, a, u, p), (second, b, v, q) = estimates
    start, end = windows[0][0], windows[1][0]
    if math.hypot(end[0]-start[0], end[1]-start[1]) < 2.:
        return ("stationary",)
    # Compare at a common pivot, not the two local translations.
    x, y, _ = move_point(first, *end)
    xx, yy, _ = move_point(second, *end)
    if math.hypot(x-xx, y-yy) > .3 or abs(a-b) > math.radians(2.) or abs(u-v) > .15:
        return ("disagree",)
    return ("candidate", math.degrees(b), xx-end[0], yy-end[1], (u+v)/2, min(p, q))


def match_revisit(reference, first, second):
    """Fit two independent narrow wall bands and cross-check on the other.

    A return in the same raw instance can have drifted beyond FLOOR_SAME_M.
    Neither the observed walking height nor XY proximity can authorize a
    placement: require actual overlapping ceiling measurements as well.
    """
    def keys(xy):
        return wall_cells(np.column_stack((xy, np.ones(len(xy)))), 0.)

    known = keys(np.concatenate([f.walls for f in reference]))
    if len(known) < 300:
        return "sparse", None
    near = np.unique(np.concatenate([known+d for d in (0, 1, -1, 1 << 32, -(1 << 32))]))
    end = second[-1]
    estimates = []
    for part in (first, second):
        here = part[len(part)//2].pos
        xy = np.concatenate([f.walls for f in part]).astype(np.float64)
        check = LoopCheck()
        yaw, dx, dy, overlap = find_floor(known, xy, here[:2], 3., 2.5, .25, 6.,
                                         check=check, min_fit=.8)
        if check.status != "unique":
            return check.status, None
        if check.cells < 300 or overlap < .8 or math.hypot(dx, dy) > 2.5 or abs(yaw) > math.radians(4.):
            return "weak", None
        move = Loop(reference[-1].t, end.t, here, yaw, (dx, dy, 0.), 0., 0.)
        estimates.append((move, xy, part))

    a, b = (r[0] for r in estimates)
    if (math.dist(a.pivot[:2], b.pivot[:2]) < 2. or abs(a.yaw-b.yaw) > math.radians(1.)
            or math.dist(a.apply(end.pos), b.apply(end.pos)) > .3):
        return "disagree", None
    before, after = [], []
    for move, (_, xy, _) in zip((b, a), estimates):
        # The transform being scored was fitted only on the opposite half.
        moved = move.apply(np.column_stack((xy, np.zeros(len(xy)))))[:, :2]
        for points, scores in ((xy, before), (moved, after)):
            scores.append(float(np.isin(keys(points), near).mean()))
        if after[-1] < .8 or after[-1] < before[-1]-.02:
            return "validation", None
    delta = (a.apply(end.pos)+b.apply(end.pos))*.5 - end.pos
    yaw = (a.yaw+b.yaw)*.5
    if math.hypot(*delta[:2]) > 2.5:
        return "limit", None
    height_only = min(v-u for u, v in zip(before, after)) < .05
    if height_only:
        if min(before) < .85 or math.hypot(*delta[:2]) > .2 or abs(yaw) > math.radians(.75):
            return "no_gain", None
        delta[:2], yaw, after = 0., 0., before

    # Check the ceiling under the actual proposed XY transform. In
    # particular, a height-only correction must work without sliding it.
    move = Loop(reference[-1].t, end.t, end.pos, yaw, tuple(delta), min(before), min(after))
    top, heights = top_cells(np.concatenate([f.top for f in reference]), -math.inf)
    level = float(np.median([f.pos[2] for f in reference]))
    rises = []
    for _, xy, part in estimates:
        if not height_only:
            moved = move.apply(np.column_stack((xy, np.zeros(len(xy)))))[:, :2]
            if np.isin(keys(moved), near).mean() < max(.8, before[len(rises)]+.05):
                return "validation", None
        cells, h = top_cells(move.apply(np.concatenate([f.top for f in part])), -math.inf)
        _, i, j = np.intersect1d(top, cells, assume_unique=True, return_indices=True)
        if len(i) < TOP_MIN:
            return "no_ceiling", None
        lo, dz, hi = np.percentile(heights[i]-h[j], (25, 50, 75))
        if hi-lo > TOP_SPREAD_M or abs(dz) >= 2.5 or abs(dz+part[2].pos[2]-level) > .5:
            return "ceiling", None
        # A whole storey in a short walk is more likely real than drift.
        # Large corrections also need relief: two matching flat slabs in
        # identically laid-out rooms do not identify a floor.
        if abs(dz) >= FLOOR_SAME_M:
            inliers = np.abs(heights[i]-h[j]-dz) < .12
            relief = heights[i][inliers]
            if (abs(dz) > .008*(part[0].t-reference[-1].t) or len(relief) < TOP_MIN
                    or np.count_nonzero(np.abs(relief-np.median(relief)) > .2) < 60):
                return "storey", None
        rises.append(float(dz))
    if abs(rises[0]-rises[1]) > .15:
        return "height_disagree", None
    delta[2] = sum(rises)*.5
    if height_only and not .2 < abs(delta[2]) < FLOOR_SAME_M:
        return "no_gain", None
    if math.hypot(*delta) < .15 and abs(yaw) < math.radians(.75):
        return "small", None
    return "candidate", move._replace(delta=tuple(delta))


def at_lidar_height(xyz, z):
    """x, y of the points xyz (n, 3) within RUN_BAND_M of height z, the
    lidar's own: walls. Not wall_cells' band: carried on top of a breathing
    set the lidar is 0.7–0.95 m under a corridor's ceiling, and that is in
    it."""
    return xyz[np.abs(xyz[:, 2] - z) < RUN_BAND_M, :2].astype(np.float64)


def wall_run(xy, at):
    """Which way the walls run in points xy (n, 2) about a device at (x, y):
    (rad in [0, π/2); how many times better they bunch along axes turned so
    than along axes 45° from those; and than along the best of the axes 10°
    or more from them), or None with too little about to say.

    Walls are straight and at right angles to one another, mostly, so along
    their own two axes the points fall into few cells (bunched, as CarWalls
    has it for a lift car) and along no others. Which of the two axes is
    which is not said, nor wanted: a heading that has run off by a few
    degrees is told by either.

    Of the clouds Point-LIO sends on, a point in 0.2 m, 5 s walked along a
    corridor fill 900–2000 cells within RUN_BAND_M of the lidar's height
    and a hall 2000–4000, and the walls in them bunch 3–15 times better
    along their own axes than 45° off; standing in a room, in a lift car
    or on the stairs it is 1.4–2.1 times, which is not gone by (RUN_SHARP).
    Along 60 m of one corridor and 100 m of another the readings kept
    within 0.3° of one another, one in ten of them 0.7° out, and where
    Point-LIO's map bent they went with it. A reading takes 10–45 ms on an
    RK3588.
    """
    xy = np.asarray(xy, np.float64) - np.asarray(at, np.float64)[:2]
    xy = xy[np.hypot(xy[:, 0], xy[:, 1]) < RUN_FAR_M]
    k = np.floor(xy / RUN_BIN).astype(np.int64) + (1 << 20)
    _, first = np.unique((k[:, 0] << 21) | k[:, 1], return_index=True)   # a wall counts by its length, not by how near it is
    xy = xy[first]
    if len(xy) < RUN_LEAST:
        return None
    coarse = np.radians(np.arange(0.0, 90.0, 1.0))
    s = bunched(xy, coarse, RUN_BIN, RUN_FAR_M)
    fine = coarse[int(s.argmax())] + np.radians(np.arange(-1.0, 1.01, 0.1))
    f = bunched(xy, fine, RUN_BIN, RUN_FAR_M)
    th = float(fine[int(f.argmax())])
    others = np.abs((np.degrees(coarse - th) + 45.0) % 90.0 - 45.0) >= 10.0
    return (th % (math.pi / 2), float(f.max() / bunched(xy, np.array([th + math.pi / 4]), RUN_BIN, RUN_FAR_M)[0]),
            float(f.max() / s[others].max()))


def thin(xyz, cell=CELL):
    """One point of xyz (n, 3) in each cell."""
    k = np.floor(xyz / cell).astype(np.int64) + (1 << 20)
    _, first = np.unique((k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], return_index=True)
    return xyz[first]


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
    # A view on a writable copy: the bytes between x/y/z are the other fields.
    data = bytearray(msg.data)
    pts = records(msg, "xyz", data)
    xyz = columns(pts) @ np.asarray(q_matrix(q), np.float32).T
    xyz += np.asarray(t, np.float32)
    for i, name in enumerate("xyz"):
        pts[name] = xyz[:, i].reshape(pts.shape)
    msg.data = bytes(data)


def scan_reach(msg, x, y):
    """How far a registered scan reaches sideways from the sensor at (x, y):
    the 80th percentile of the horizontal range, m. None for an empty scan."""
    if not msg.width * msg.height:
        return None
    pts = records(msg, "xy")
    distance = np.hypot(pts["x"] - np.float32(x), pts["y"] - np.float32(y))
    finite = np.isfinite(distance)
    if not finite.all():
        distance = distance[finite]
    return float(np.percentile(distance, 80, overwrite_input=True)) if distance.size else None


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
            # At 200 Hz, format the six numeric IMU fields in one pass.
            if kind == "i" and len(vals) == 6:
                try:
                    line = "i,%.4f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n" % ((t - self.t0,) + vals)
                except TypeError:
                    pass  # Preserve preformatted strings in the generic writer below.
                else:
                    self.f.write(line)
                    return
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

    def close(self):
        f, self.f = self.f, None
        try:
            if f is not None:
                f.close()
        except OSError:
            pass


class MapFrame:
    out_m = CAR_OUT_M   # the lidar reaching further than this, the device is not in a lift car (_car_seen)
    in_thread = False   # offline geometry fixtures have neither a ROS lock nor callback threads
    revisit = revisit_job = revisit_shift = revisit_worker = None

    def __init__(self):
        self.in_thread = True
        self.lock = threading.Lock()
        self.det = RideDetector(car_max_m=CAR_MAX_M)
        self.log = RideLog(LOG_DIR) if LOG_DIR else None
        self.log_synced = time.monotonic()
        self.log_asked = 0.0   # when the settings page's box was last looked at
        self.watch_z = None    # watch mode: Point-LIO's height when a ride began
        self.raw_xy = None     # Point-LIO's own position, for scan_reach
        self.reach = None      # of the last scan
        self.reach_t = None
        self.open_revisit = None  # allocated only while recording an open walk
        self.q_hist = collections.deque()   # (t, orientation with the gyro's turn taken off, how far the lidar reached)
        self.boot = int(time.time())
        self.gen = 0
        self.T = IDENTITY
        self.ride_z0 = None    # map height where the current ride began
        self.late_step = 0.0   # m a pose the published height may move, catching up with a ride seen late
        self.bridge = None     # held pose while Point-LIO restarts
        self.sight = Sight()   # whether the lidar sees anything (on_scan)
        self.fusion = Fusion()
        self.wall_history = WallHistory()
        self.open_height = OpenHeight()
        self.distant = None
        self.band_budget = 80000
        self.scan_mono = None
        self.imu_clock = ImuClock()
        self.paces = Paces()   # the wearer's steps (on_imu)
        self.walk_axis = WalkingAxis()
        self.gait_profile = GaitProfile()
        self.pace = Pace(STRIDE_FIRST_M)   # and what they say of his speed, for Point-LIO in a tunnel
        self.stride = Stride()   # how long they are, learned where the lidar holds the pose
        self.stride.m = STRIDE_FIRST_M
        self.stride_said = STRIDE_FIRST_M   # as last logged
        self.pace_due = 0      # IMU samples until Point-LIO is told again
        self.tunnel = Tunnel()   # whether the scans are a tunnel's (on_scan)
        self.return_height = ReturnHeight()
        self.tunnel_t = None   # the stamp of the last scan looked at for it
        self.motion = Motion()
        self.in_place = None   # last scan confirming no longitudinal travel
        self.scans = 0         # counted, for looking at every TUNNEL_EVERY-th
        self.raw_q = None      # Point-LIO's last orientation, its own frame: levels a scan
        self.way = None        # which way Point-LIO has the wearer going in a tunnel: (stamp, rad in its frame)
        self.way_hint = None   # and which way a Point-LIO started in one is told he goes: (until, rad in its frame)
        self.smoke = None      # from the lidar going blind until the map is found again: the pose held, … (_into_smoke)
        self.smoke_run = 0     # counted up whenever a search for the map then under way is no longer wanted
        self.smoke_was = None  # how the last such stay ended, for /pointlio/sight
        self.sight_said = (0.0, None)   # when that was last said, and what state
        self.leaving = None    # after a ride, until the heading is taken again outside the car
        self.floors = []       # every Floor walked on in this map; a staircase is a few
        self.landings = []     # [x, y, z] of the device wherever a lift ride began or ended (_landing)
        self.landed = None     # the one the last ride ended at, if it was not known before
        self.stop = None       # the one the last ride ended at, until stairs are walked (_on_one_floor)
        self.boarding = self.shaft = None
        self.stairs = None     # when they last were, and what self.stop was until then (_no_stairs)
        self.fresh = None      # a map just begun, until it has been levelled (_begun): when, where, scans kept
        self.fresh_due = LEVEL_NEW   # the next pose begins one
        self.steps = collections.deque()   # (path m, x, y, z) of the last STAIRS_RUN_M walked
        self.arriving = None   # a Floor known from before, after a ride that ended at its level
        self.beside = []       # and those a ride ended within ARRIVE_M of, nearest first (_which_floor)
        self.refit = None      # that Floor and the scans since, until it is fitted a second time
        self.walls = []        # the walls in the last scans sent on, x and y, until a reading is made of them
        self.runs = []         # which way the walls ran in the map at each reading so far, rad (_walls_seen)
        self.run_at = None     # where the last of them was made (x, y, z)
        self.clouds = 0
        self.lost = False      # Point-LIO did not come back; next pose starts a new map
        self.raw_seq = None
        self.raw_mono = 0.0
        self.raw_speed = 0.0   # m/s, Point-LIO's own pose over the last RUN_WINDOW_S
        self.raw_trail = collections.deque()   # (stamp, x, y, z) of Point-LIO's last poses, its own frame (_ran_away)
        self.refused_said = 0.0   # when a pose refused with nothing to go on from was last logged
        self.trail = collections.deque(maxlen=int(TRAIL_S * 10))   # and what was made of them (self.last)
        self.fast_t = None     # stamp since which Point-LIO's pose has been faster than SLOW_RUN (_ran_away)
        self.shake = Shake()
        self.joins = 0         # restarts carried over that were not for a lift
        self.last = None       # last pose from Point-LIO, in the map frame
        self.z_out = None      # height before the short, output-only landing correction
        self.z_hist = collections.deque()
        self.gyro = Gyro()
        self.car = CarWalls()
        self.scan_type = None  # what comes on SCAN_TOPIC, once seen
        self.inst = 0          # which Point-LIO instance of this map is running: counted as their frames are tied
        self.up = None         # Plumb of the Point-LIO instance now running
        self._up_projection = None
        self.climb = Climb()
        self.raw_off = None    # (t, its last orientation with the gyro's turn taken off)
        self.level_t = 0.0     # sensor time of the last continuous levelling attempt
        self.leaned = [0.0, 0.0, 0.0, 0.0]   # by how much since the start: x, y; and as last logged
        self.imu_t = None
        self.imu_scale = None
        self._norms = []
        self.pub_odom = rospy.Publisher(OUT_ODOM, Odometry, queue_size=20, tcp_nodelay=True)
        self.pub_cloud = rospy.Publisher(OUT_CLOUD, PointCloud2, queue_size=4)
        self.pub_sight = rospy.Publisher(SIGHT_TOPIC, String, queue_size=2, latch=True)
        self.pub_pace = rospy.Publisher(PACE_TOPIC, TwistStamped, queue_size=5, tcp_nodelay=True) if TUNNEL_HOLD else None
        rospy.Subscriber(PACED_TOPIC, TwistStamped, self.on_paced, queue_size=20, tcp_nodelay=True)
        rospy.Subscriber(IMU_TOPIC, Imu, self.on_imu, queue_size=400, tcp_nodelay=True)
        rospy.Subscriber(RAW_ODOM, Odometry, self.on_odom, queue_size=50, tcp_nodelay=True)
        rospy.Subscriber(RAW_CLOUD, PointCloud2, self.on_cloud, queue_size=4, buff_size=1 << 22)
        if ACT:
            rospy.Subscriber(SCAN_TOPIC, rospy.AnyMsg, self.on_scan, queue_size=1, buff_size=1 << 22)
        rospy.Subscriber("/myview_relay/recalibrate", Bool, self.on_recalibrate, queue_size=1)

    @property
    def frame(self):
        return "map-%d-%d" % (self.boot, self.gen)

    # ── IMU: ride detection ──────────────────────────────────────────

    def _imu_break(self, t, event):
        """Keep the map and learned stride, not motion across missing samples."""
        self._forget_revisit()
        previous = self.fusion
        self.fusion = Fusion()
        self.open_height.break_walk()
        self.open_revisit = self.reach_t = None
        if self.leaving:
            self.leaving.pop("settle", None)
        self.boarding = self.shaft = None
        self.distant = None
        if event == "gap":
            # An IMU stall says nothing about whether the view cleared.
            self.fusion.view, self.fusion.view_state = previous.view, previous.view_state
        self.gait_profile = GaitProfile()
        self.stride.w = None
        self.stride.matches.clear()
        self.pace, self.shake = Pace(self.stride.m), Shake()
        self.paces.fast = None
        self.motion, self.in_place = Motion(), None
        self.way = self.way_hint = self.tunnel_t = None
        self.walk_axis = WalkingAxis()
        self.climb.forget()
        self.car = CarWalls()
        self.up, self.raw_off = None, None
        self.gyro.forget()
        self.gyro.lost_t = t
        if self.smoke and self.smoke.get("pdr") and not self.smoke["pdr"].stop:
            self.smoke["pdr"].stop = "imu"
        if event == "reset":
            # A new sensor epoch. Absolute times in the old epoch must
            # not block levelling, inhibit new steps or keep a lift in progress.
            self.level_t = 0.0
            self.paces.last = -1e9
            self.gyro.hist.clear()
            self.return_height = ReturnHeight()
            self.det.reset()
            if self.ride_z0 is not None:
                self._ride_ended(0.0)
        if self.log:
            self.log.row("imu_break", t, event)

    def on_imu(self, msg):
        a, w = msg.linear_acceleration, msg.angular_velocity
        t = msg.header.stamp.to_sec()
        ax, ay, az = a.x, a.y, a.z
        wx, wy, wz = w.x, w.y, w.z
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)
                and math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
            return
        with self.lock:
            event = self.imu_clock.accept(t, time.monotonic())
            if not event:
                return
            magnitude = math.sqrt(ax * ax + ay * ay + az * az)
            if self.imu_scale is None:
                # Livox reports g, most other drivers m/s².
                if event != "ok":
                    self._norms.clear()
                self._norms.append(magnitude)
                if len(self._norms) < 100:
                    return
                self.imu_scale = G if sum(self._norms) / len(self._norms) < 3.0 else 1.0
            if event != "ok":
                self._imu_break(t, event)
            self.imu_t = t
            self.gyro.add(t, wx, wy, wz)
            k = self.imu_scale
            accel = k * magnitude
            ax, ay, az = ax * k, ay * k, az * k
            self.shake.add(accel)
            steps, walked = self.paces.n, self.paces.m
            self.paces.add(t, accel)
            if self.smoke and self.smoke["phase"] == "blind" and self.smoke.get("pdr"):
                pdr = self.smoke["pdr"]
                pdr.add(t, (ax, ay, az), (wx, wy, wz), self.paces.m - walked)
            if self.paces.n != steps:
                self.pace.step(t, self.shake.now)
            self.pace_due -= 1
            if self.pace_due <= 0 and self.pub_pace:
                # Ten times a second, in a tunnel or not: Point-LIO lays nothing it has not just been told, and
                # out of a tunnel keeps which way the wearer goes by it (tunnel_hold.hpp).
                self.pace_due = PACE_EVERY
                said = TwistStamped()
                said.header.stamp = msg.header.stamp
                said.twist.linear.x, said.twist.linear.y, said.twist.linear.z = self._pace_measurement(t)
                said.twist.angular.x = 1.0 if self._in_tunnel(t) else 0.0
                hint = self.way_hint
                if hint and not t < hint[0]:
                    self.way_hint = hint = None
                said.twist.angular.y = hint[1] if hint else NO_HINT
                self.pub_pace.publish(said)
            self.car.add_imu(ax, ay, az)
            if self.up and self.raw_off:
                age = t - self.raw_off[0]
                if 0.0 <= age < Plumb.POSE_AGE_S:
                    # The latest pose, turned on by the gyro to this sample.
                    self.up.add(t, q_mul(self.raw_off[1], self.gyro.q), ax, ay, az)
                elif age >= Plumb.POSE_AGE_S and self._can_defer_level():
                    self.up.defer(t, self.gyro.q, ax, ay, az)
            b = self.bridge
            ref = b["q"] if b else self.last["off"] if self.last else None
            if ref is not None:
                # Which way the device is turned now: the last pose's, carried on by the gyro.
                orientation = q_mul(ref, self.gyro.q)
                if not b:
                    self.climb.add(t, q_vertical(orientation, ax, ay, az))
                else:
                    x, y, z = q_rotate(orientation, ax, ay, az)
                    if not b["ride"]:
                        self.climb.add(t, z)
                    # And which way is up, as the held pose has it (_held_up).
                    up = b["up"]
                    if not up[5]:
                        up[0] = t
                    up[1], up[2], up[3], up[4], up[5] = t, up[2] + x, up[3] + y, up[4] + z, up[5] + 1
            if self.log:
                self.log.row("i", t, ax, ay, az, wx, wy, wz)
            for kind, val in self.det.add_imu(t, ax, ay, az, wx, wy, wz):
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
                    # Only a confirmed stop with live odometry in the car. A late
                    # detection, an aborted ride or a held pose has its own path.
                    if (self.ride_z0 is not None and not self.bridge and self.leaving and self.leaving["car"]
                            and self.z_out is not None and self.raw_speed < 0.15):
                        self.leaving["settle"] = (t, self.z_out)
                    self._ride_ended(val)
                elif kind == "late":
                    self._rode_unseen(val)
                else:
                    rospy.logwarn("[map-frame] lift ride dropped (%s) — height unchanged", val)
                    self._ride_ended(0.0)
            b = self.bridge
            if b and b.get("glass") and self.det.slowing and not b["slowing"]:
                # Behind glass Point-LIO is of no use until the car stands still, and took 4 s to come up. Asked
                # for as the car slows, it is there as the doors open; asked for when the car has stopped, the
                # wearer was 2 m out of the car by then, on the ride recorded, and the pose still in it.
                rospy.loginfo("[map-frame] the car is slowing — Point-LIO is started again, to come up where it stands still")
                b["slowing"], b["fresh"], b["stood"] = True, False, False
                self._restart_for(b, time.monotonic())

    def _in_tunnel(self, t):
        """Whether Point-LIO is to go by the steps at t (the sensors' clock): the scans are a tunnel's, and
        were looked at within the last two seconds."""
        return self.tunnel.inside and self.tunnel_t is not None and abs(t - self.tunnel_t) < 2.0

    def _pace_at(self, t):
        if self.in_place is not None and self._in_tunnel(t) and 0 <= t - self.in_place < 1.0:
            return 0.0, Pace.STILL_SIGMA[0], Pace.MOST
        return self.pace.say(t, self.shake.now)

    def _pace_measurement(self, t):
        """Only the live filter measurement, never the restart extrapolation
        or stride learning. In watch mode the original tuple leaves unchanged."""
        base = self._pace_at(t)
        # In watch mode only the f2 log consumes the proposed update.
        if ADAPTIVE_PACE != "true" and not (ADAPTIVE_PACE == "watch" and self.log):
            return base
        if (not self._in_tunnel(t) or self.smoke or self.sight.blind
                or self.bridge or self.ride_z0 is not None):
            return base
        speed, sigma, most = base
        gait = self.pace.gait(t, self.shake.now, speed)
        if speed == 0 and self.in_place is not None and 0 <= t-self.in_place < 1.0:
            gait = "in_place" if self.pace.period(t) else "wall_stop"
        e = self._evidence(time.monotonic(), "clear")
        update = self.fusion.walk.measure(t, speed, sigma, gait, e)
        if self.log:
            self.log.row("f2", t, gait, ADAPTIVE_PACE, speed, sigma,
                         update.speed, update.sigma, update.reason)
        if ADAPTIVE_PACE == "true":
            return update.speed, update.sigma, most
        return base

    def _log_open_revisit(self, stamp, raw, height):
        """Log a cross-check only. Never set OpenHeight.risk or change the map."""
        t = self.imu_t
        if (t is None or not -.1 <= t-stamp < .5 or self.bridge or self.lost
                or self.smoke or self.ride_z0 is not None or self.late_step or self.leaving
                or self.refit or self.fresh or self.sight.blind or self.fusion.view_state != "clear"):
            self.open_revisit = None
            return
        geom = self.fusion.geom_t
        eligible = (self.reach_t is not None and 0 <= t-self.reach_t < .5
                    and self.reach is not None and 11 <= self.reach <= REACH_MAX_M
                    and geom is not None and -.2 <= t-geom < 1.2 and self.fusion.vertical
                    and not self._in_tunnel(t))
        if self.open_revisit is None:
            if not eligible:
                return
            self.open_revisit = OpenRevisit()
        row = self.open_revisit.add(stamp, raw, q_matrix(self.T[0])[2], height, eligible)
        if row is not None:
            self.log.row("open_z1", stamp, self.frame, self.inst, *row)

    def _tunnel_height(self, stamp, raw):
        """Translate poses and clouds together. Never feed the correction
        to the speed filter or associate raw coordinates across restarts."""
        if not (KEEP_LEVEL and TUNNEL_HOLD and TUNNEL_RETURN and self._in_tunnel(stamp)):
            return
        if self.smoke or self.ride_z0 is not None or self.leaving or self.refit or self.fresh:
            return
        q, (x, y, z) = self.T
        px, py, height = move_point(self.T, *raw)
        change = self.return_height.add(stamp, raw, q_matrix(q)[2], height)
        if self.log and self.return_height.keyframe:
            # Only sparse observations. The global solve runs off-board,
            # never in the sensor callback. Age avoids absolute clock loss.
            ref, dz = self.return_height.link or (stamp, 0.0)
            self.log.row("g1", stamp, self.frame, self.inst, int(len(self.return_height.track) == 1),
                         px, py, height + change, "%.4f" % (stamp-ref), dz)
            check = self.return_height.check
            if check.observation is not None:
                self.log.row("g2", stamp, self.frame, self.inst, *check.observation, int(check.conflict))
        if change:
            self.T = (q, (x, y, z + change))
            if self.log:
                self.log.row("tunnel_z", stamp, height, change)

    def on_paced(self, msg):
        """What Point-LIO did with the steps' word on the scan it has just matched: what it laid (0 nothing,
        1 standing, 2 walking, 3 no faster than a wearer on foot), its velocity after, which way it has the
        wearer going (rad in its frame, NO_HINT: not known) and how far from its frame's own it has "down"
        (rad). Into the log; and the way is kept for when this Point-LIO is no longer to be believed (_hold)."""
        v, a = msg.twist.linear, msg.twist.angular
        t = msg.header.stamp.to_sec()
        with self.lock:
            self.way = (t, a.y) if a.y > NO_HINT / 2 else None
            self.fusion.feedback(t, a.x, self.way is not None, math.hypot(v.x, v.y))
            if self.log:
                self.log.row("h", t, a.x, v.x, v.y, v.z, a.y, a.z)

    def _by_steps(self, last, v):
        """In a tunnel, the velocity (x, y; map frame) to carry a held pose on at, or None to leave it standing:
        the steps' speed, the way Point-LIO had the wearer going there. v: as the poses before `last` had it,
        which in a tunnel is Point-LIO's slide as much as the wearer's walk: gone by only for want of better."""
        speed = self._pace_at(self.imu_t)[0] if self.imu_t is not None else -1.0
        if speed == 0.0:
            return None   # he stands
        way = self.way
        if way is not None and abs(last["stamp"].to_sec() - way[0]) < 5.0:
            x, y, _ = move_point((self.T[0], (0.0, 0.0, 0.0)), math.cos(way[1]), math.sin(way[1]), 0.0)
        elif v is not None:
            x, y = v
        else:
            return None
        flat = math.hypot(x, y)
        if flat < 1e-6:
            return None
        if speed < 0.0:
            speed = min(math.hypot(*v), self.pace.stride * 2.0) if v is not None else 0.0   # no walk: no faster than one
        return (x / flat * speed, y / flat * speed) if speed > WALK_ON_MPS[0] else None

    def _look_for_tunnel(self, stamp, xyz, reflectivity):
        """Every TUNNEL_EVERY-th scan: whether what the lidar sees holds the pose across and not along
        (tunnel.py). Point-LIO is then told what the wearer's steps say of his speed (on_imu).

        While Point-LIO is away or the lidar blind there is no pose to level a scan by: it stays as it was,
        a tunnel or not, for the Point-LIO that comes up to be told at once."""
        self.scans += 1
        if not TUNNEL_HOLD or self.scans % TUNNEL_EVERY:
            return
        with self.lock:
            q = (self.raw_q if self.bridge is None and self.smoke is None and self.fusion.view_state == "clear"
                 else None)
            fusion = self.fusion
            # A rejected or still-settling pose may have updated raw_q
            # without a corresponding gyro anchor. Never mix the two.
            if (q is not None and self.ride_z0 is None and self.raw_off and self.raw_trail
                    and self.raw_off[0] == self.raw_trail[-1][0]):
                q = self.gyro.scan_orientation(self.raw_off[0], q, stamp + .05)
            # Match at mid-scan; use only rotation, not the position
            # estimated using the very steps we are checking.
            match = (q is not None and self.tunnel.inside and self.ride_z0 is None
                     and self.raw_off and abs(stamp - self.raw_off[0]) < 0.4)
            if match:
                turn = q_mul(self.raw_off[1], self.gyro.at(stamp + 0.05))
                motion = self.motion
                record = self.log is not None
        ratio, axis, up_cells = None, 0.0, 0
        still, speed, trial = False, None, None
        if q is not None:
            normals = scan_faces(xyz, q_matrix(q))
            ratio, axis = held(normals)
            up_cells = np.count_nonzero(np.abs(normals[:, 2]) > 0.85)
            if match and ratio is not None and ratio < Tunnel.OUT:
                rot = np.asarray(q_matrix(turn))
                turned = normals @ np.asarray(q_matrix(q)) @ rot.T
                still, speed = motion.add(stamp, xyz @ rot.T, reflectivity, turned, record=record)
                trial = motion.trial_still
        with self.lock:
            if fusion is not self.fusion:
                return
            was = self.tunnel.inside
            self.fusion.surfaces(stamp, ratio, up_cells, speed)
            if q is not None:
                self.tunnel.add(ratio)
            if self.fusion.view_state == "clear":
                self.tunnel_t = stamp
            weak = (match and self.tunnel.inside and ratio is not None and ratio < Tunnel.OUT
                    and not (self.bridge or self.smoke or self.sight.blind or self.ride_z0 is not None
                             or self.leaving or self.refit or self.fresh))
            self.fusion.walk.observe(stamp, weak, speed)
            if not match or not self.tunnel.inside or self.bridge or self.smoke or self.ride_z0 is not None:
                self.motion = Motion()
                self.in_place = None
            else:
                self.in_place = stamp if still else None
                if (not still and self.imu_t is not None and abs(self.imu_t - stamp) < 0.5
                        and (GAIT_GUARD != "true" or not self.pace.possible_run(self.imu_t))):
                    self.stride.match(stamp, speed, self.pace.period(self.imu_t))
                if self.log:
                    self.log.row("m", stamp, -1 if speed is None else speed, int(still))
                    self.log.row("tunnel_trial", stamp, -1 if trial is None else int(trial),
                                 int(self.pace.possible_run(stamp)))
            if self.log:
                self.log.row("t", stamp, -1.0 if ratio is None else ratio, axis, float(self.tunnel.inside),
                             self.pace.stride, self.paces.n)
            if self.tunnel.inside and not was:
                rospy.logwarn("[map-frame] a tunnel: the lidar does not hold the pose along it — Point-LIO goes by "
                              "the wearer's steps that way (%.2f m a step)", self.pace.stride)
            elif was and not self.tunnel.inside:
                rospy.loginfo("[map-frame] out of the tunnel: the lidar holds the pose all round again")

    def _needs_visibility(self):
        return TRANSIENT_GUARD == "true" or (TRANSIENT_GUARD == "watch" and bool(self.log))

    def on_scan(self, msg):
        """The lidar's own scans: whether it sees anything at all (Sight),
        and the walls of a lift car (CarWalls), Point-LIO's being no use
        there, away as it is for much of a ride."""
        if self.scan_type is None:
            self.scan_type = msg._connection_header.get("type", "")
            if not self.scan_type.endswith("/CustomMsg"):
                rospy.logwarn("[map-frame] %s is %s, not a livox CustomMsg — the heading through a lift ride "
                              "stays the gyro's alone", SCAN_TOPIC, self.scan_type)
        if not self.scan_type.endswith("/CustomMsg"):
            return
        try:
            stamp, xyz, reflectivity, (far, distant) = _livox_scan(
                msg._buff, count_distant=self._needs_visibility())
        except (struct.error, ValueError):
            return
        with self.lock:
            if self.sight.t == stamp:
                return
            if self._needs_visibility():
                # Recording can start while the scan is decoded outside the lock.
                if distant is None:
                    distant = range_counts(xyz)[1]
                state = self.fusion.visibility(stamp, far, distant, TRANSIENT_GUARD == "true")
                if state != "clear" and self.wall_history.scans:
                    self.wall_history = WallHistory()
                if self.fusion.view_state != "clear" and self.in_place is not None:
                    self.in_place = None
                if self.log:
                    self.log.row("v1", stamp, far, distant, state, TRANSIENT_GUARD)
        self._look_for_tunnel(stamp, xyz, reflectivity)
        with self.lock:
            if self.sight.t is None or stamp != self.sight.t:
                self.scan_mono = time.monotonic()
            if self.sight.add(stamp, far):
                self._sight_changed(time.monotonic())
            # Where there may be a car about: in a ride or just out of one, or by Point-LIO's last scan.
            if self.sight.blind or not (self.bridge or self.ride_z0 is not None or self.leaving
                                        or (self.reach is not None and self.reach <= self.out_m + 1.0)):
                return
            # The scan is a tenth of a second long; the gyro as it was half way through.
            car = self.car
            if car.up is None:
                return
            gravity, gyro = tuple(car.up), self.gyro.at(stamp + 0.05)
            idle = (not self.bridge and self.ride_z0 is None and not self.leaving
                    and self.shake.now < 0.5 and self.raw_speed < 0.15)
        # Only this scan stream updates the wall history. A reset swaps
        # the car object, so a late result cannot enter the new epoch.
        car.add_scan(stamp + 0.05, xyz, gyro, gravity, idle)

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

    def _car_seen(self):
        """A ride is known to have begun in the place the device is in: what
        the lidar reaches there is a car, however wide it reads.

        One did read wide: 1.5 m by 1.56 m with a wall that mirrors, behind
        which the lidar saw the wall across from it again, 2.2 to 2.57 m where
        other cars reach 1.1 to 1.7 m. Whether the device is out of a car
        (the heading taken before it and again after it, the gyro learnt, the
        walls of a floor read) went by 2.5 m, and in that car it would have
        been in and out of it standing still. The other way, taking every
        place under the 3.5 m a car may reach for one, the lobbies of two
        recorded walks kept the device "in the car" 5 to 8 s longer after
        four of their rides, with no clouds given out the while. So it goes by
        the car that was ridden in, for as long as this map lasts.
        """
        reach = getattr(self.det, "car_reach", None)
        if reach and CAR_OVER * reach > self.out_m:
            self.out_m = CAR_OVER * reach
            rospy.loginfo("[map-frame] this lift car reaches %.1f m — out of it where the lidar reaches over %.1f m",
                          reach, self.out_m)

    def _ride_started(self, t0):
        self._forget_revisit()
        if self.last is None or self.bridge:
            return
        self.open_revisit = self.reach_t = None
        self.return_height = ReturnHeight()
        self._smoke_left("a lift ride began")
        self._car_seen()
        last = self.last
        glass = bool(self.det.seen)
        self.shaft = None
        self.boarding = None if glass else (last["x"], last["y"])
        if glass:
            # Held from where the first push ended: Point-LIO's pose has been the car's and the shaft's
            # since (27° off the vertical 2 s on, on the ride recorded), and goes on so in the next one.
            rospy.logwarn("[map-frame] a lift car the lidar sees out of: Point-LIO's height had gone %+.2f m of the "
                          "%+.2f m so far — the height is the accelerometer's, and the pose is held until the car "
                          "has stopped", self.det.seen, self.det.h)
            last = next((p for p in reversed(self.trail) if p["stamp"].to_sec() <= self.det.pushed), last)
        self._no_stairs(t0)
        self.ride_z0 = next((z for t, z in reversed(self.z_hist) if t <= t0), self.last["z"])
        if self.late_step:
            # Still on its way to the floor the last ride ended at: from there.
            self.ride_z0, self.late_step = self.last["z"], 0.0
        self.ride_z0 = self._landing(self.last["x"], self.last["y"], self.ride_z0, True)[2]
        self.landed = None
        self._in_a_car_at(self.ride_z0)
        rospy.logwarn("[map-frame] lift ride — restarting Point-LIO, holding the pose meanwhile")
        q, since = self._orientation_for_ride(t0, last)
        self.bridge = {
            "x": last["x"], "y": last["y"], "z": last["z"],
            # Orientation = this, turned on by what the gyro has turned since: since when (_car_turned).
            "q": q, "q_t": since,
            "stamp": self.last["stamp"], "child": last["child"], "mono": time.monotonic(),
            "seq": self.raw_seq, "fresh": False, "old_seen": 0.0, "retried": False,
            "ride": True, "silent": False, "up": [0.0, 0.0, 0.0, 0.0, 0.0, 0],
            # Behind glass: no instance is believed until the car has stopped, and one is started for then
            # (on_imu, _ride_ended).
            "glass": glass, "slowing": False, "stood": False,
            "kill_at": None,   # when Point-LIO is to be restarted, if that is still to come (tick)
        }
        self.leaving = None
        self.arriving, self.beside = None, []
        self.refit = None
        # In a car with walls the next Point-LIO is wanted when the wearer stands still, not at once: started
        # RIDE_RESTART_WAIT_S on it is up as it always was (tick). Behind glass nothing it says is gone by
        # until the car stops, and the one there is of no use either.
        wait = 0.0 if glass else RIDE_RESTART_WAIT_S
        self.bridge["killed"] = self.bridge["mono"] + wait
        if wait:
            self.bridge["kill_at"] = self.bridge["killed"]
        else:
            self._kill_lio()

    def _hold(self, now, why, kill, last=None):
        """Point-LIO is going, gone, or not to be believed, and not for a
        lift: carry the last pose on until an instance is up to go on from it.

        Without this the next instance started a new map, and MyView, told
        so, cleared everything the wearer had walked through. last: the pose
        to go on from, when not the latest.

        The new frame is tied to where the device is held, and the wearer
        does not wait: four seconds at a walk are 4 m. So the held pose walks
        on (_walk_on) at the speed there was, turning as the gyro turns and
        stopping as the shaking stops. Over nine recorded walks, any four
        seconds of walking: left standing, the pose was 3.9 m behind (median;
        5.4 m one time in ten); walked on, 0.8 m out (1.8 m). _joined then
        looks for the walls drawn before.

        The orientation carried on is the pose's with the gyro's turn taken
        off as it was when the pose came (last["off"]). Taken off here
        instead, a second later, the gyro's sample of then was no longer
        kept and the oldest one was used, up to 0.1 s after the pose: a
        walker's trunk turns 0.5–1 rad/s, so the new frame was tied 3–8° off
        level (6.1° and 6.2° measured on two replays, the new instance's own
        map lying 1.1° and 1.6° off), and in the 8 s until it was levelled
        the height went 0.3–0.7 m out and stayed there. On the same poses and
        gyro read at the pose's own time the tie is 0.4–0.9° off.
        """
        self._forget_revisit()
        if self.smoke:
            # The instance that came up out of the smoke, before its map was found in the one drawn before.
            return self._smoke_held(now, why, kill)
        last = last or self.last
        back = [p for p in self.trail if 0.6 <= (last["stamp"] - p["stamp"]).to_sec() <= 1.2]
        v, shake = None, last["shake"]
        if back:
            shake = sum(p["shake"] for p in back) / len(back)
            dt = (last["stamp"] - back[0]["stamp"]).to_sec()
            v = ((last["x"] - back[0]["x"]) / dt, (last["y"] - back[0]["y"]) / dt)
            if not WALK_ON_MPS[0] < math.hypot(*v) < WALK_ON_MPS[1]:
                v = None
        tunnel = self.tunnel.inside
        if tunnel:
            v = self._by_steps(last, v)
        self.open_revisit = self.reach_t = None
        self.bridge = {
            "x": last["x"], "y": last["y"], "z": last["z"],
            "q": last["off"], "q_t": None,
            "stamp": last["stamp"], "child": last["child"], "mono": last["mono"],
            "seq": self.raw_seq, "fresh": False, "old_seen": 0.0, "retried": False,
            "ride": False, "silent": False, "killed": None,
            "v": v, "q0": last["q"], "shake": shake, "walked_to": last["mono"],
            # Up or down by the accelerometer (_climb), if it is to be gone by: not from a pose gone back to.
            "z0": last["z"], "climb": last is self.last and self.climb.sure(), "climbing": False,
            "up": [0.0, 0.0, 0.0, 0.0, 0.0, 0],   # the accelerometer as the held pose turns it: first and last t, sums, samples
            "tunnel": tunnel,   # the new instance is told which way the wearer goes (on_odom)
        }
        self.fast_t = None
        rospy.logwarn("[map-frame] %s — the pose is carried on%s until Point-LIO is back, the map is kept", why,
                      " at %.1f m/s%s" % (math.hypot(*v), " by the steps" if tunnel else "") if v else "")
        if kill:
            self._restart_for(self.bridge, now)
        return self.bridge

    def _imu_continuous(self, b):
        # Sensor time detects missing samples; monotonic time also catches
        # stopped clocks, buffered packets and a restart at an earlier epoch.
        return (self.imu_clock.continuous(time.monotonic(), b["mono"])
                and (self.gyro.lost_t is None or self.gyro.lost_t <= b["stamp"].to_sec()))

    def _held_up(self, b):
        """How the held pose stands to the vertical, by the accelerometer for
        as long as it has been held: (the turn that sets it upright, degrees
        it is off), or None if that was too short to say or the gyro was away.

        The new instance is tied to the held pose with all of its rotation
        (tie_frames), and the held pose is Point-LIO's. One that ran away at
        8 m/s was held where it had been "before it left", by then already
        going 2.8 m/s (the wearer walked 1.1–1.4 m/s over the same floor half
        an hour later): its own up was off as well, and the new instance was
        tied 16° over. That walk was not recorded. Beyond LEVEL_MAX_DEG the
        levelling that follows does not believe what it reads, so the map
        stayed so, through three lift rides (16.3°, 16.6°, 17.2° read and
        left), every landing taken for stairs and no floor fitting its own
        walls again.

        The held orientation turns the accelerometer into the map all the
        while. With no poses there is no change of speed to take off, so this
        is good to what the wearer speeds up or slows down by meanwhile: 1 m/s
        in HELD_UP_S is 2°. Not near enough to level by as a rule (the held
        tilt is 0.4–0.9° out, _hold), and enough to know 16° from that.
        """
        t0, t1, x, y, z, n = b["up"]
        if t1 - t0 < HELD_UP_S or n < 50 * (t1 - t0) or z < 0.5 * G * n:
            return None
        if not self._imu_continuous(b):
            return None
        flat = math.hypot(x, y)
        off = math.atan2(flat, z)
        if flat < 1e-9 * n:
            return (0.0, 0.0, 0.0, 1.0), 0.0
        return q_turn((y / flat * off, -x / flat * off, 0.0)), math.degrees(off)

    def _walk_on(self, b, now):
        """Move the held pose as far as the wearer has presumably walked since it was last moved."""
        if b["ride"] or b["v"] is None or now - b["mono"] > WALK_ON_S:
            return
        dt, b["walked_to"] = now - b["walked_to"], now
        if not self._imu_continuous(b):
            b["v"] = None   # the IMU is away as well: nothing says which way, or whether
            b.pop("going", None)
            return
        # How the device has turned about the vertical since, and whether it is still carried at a walk.
        x, y, z, w = q_mul(q_mul(b["q"], self.gyro.q), q_inv(b["q0"]))
        yaw = 2.0 * math.atan2(z, w)
        k = dt * (min(1.0, self.shake.now / b["shake"]) if b["shake"] > 0.5 else 1.0)
        c, s = math.cos(yaw), math.sin(yaw)
        b["going"] = (c * b["v"][0] - s * b["v"][1], s * b["v"][0] + c * b["v"][1])   # which way, as the device has turned
        b["x"] += b["going"][0] * k
        b["y"] += b["going"][1] * k

    def _climb(self, b, now):
        """Move the held pose up or down as far as the accelerometer says the
        wearer has gone since Point-LIO's last pose (Climb): the stairs. Not
        on a level floor, where that is less than Climb.LEAST_M and less sure
        than that the height has stayed."""
        if b["ride"] or not b["climb"] or now - b["mono"] > WALK_ON_S:
            return
        if not self._imu_continuous(b) or self.climb.z is None:
            b["climb"] = False   # the IMU is away as well: the height stays where it has got to
            return
        dz = self.climb.since_pose()
        if b["climbing"] or abs(dz) >= Climb.LEAST_M:
            if not b["climbing"]:
                rospy.loginfo("[map-frame] the wearer is on stairs: the held pose's height follows the accelerometer")
            b["climbing"] = True
            b["z"] = b["z0"] + dz

    def _restart_for(self, b, now):
        b["killed"], b["old_seen"], b["retried"] = now, now, False
        b["kill_at"] = None   # one that was still to be asked for (_ride_started) is asked for now
        self._kill_lio()

    def _no_pose(self, stamp, p, q):
        """Why what Point-LIO said is no pose of the device at all, if it is not.

        Lying still on a desk, the board busy with a replay, Point-LIO gave
        one pose stamped 0.1 s (the scan's time read as 0: its buffers are
        shared between two threads without a lock, see patch-point-lio.py),
        15755 km from the pose before, and from then on poses 1e17 m away
        with stamps as they should be. The first was passed on, being neither
        late nor, by its stamp, fast; the second was taken for a silence of
        3 s and the new instance tied to where the first had put the device.
        So such a pose is not passed on and nothing is learnt from it, and
        Point-LIO is restarted from the last one that was a pose.
        """
        x, y, z, w = q
        px, py, pz = p.x, p.y, p.z
        if not all(map(math.isfinite, (stamp, px, py, pz, x, y, z, w))):
            return "is not a number"
        try:
            norm_sq = math.fsum((x * x, y * y, z * z, w * w))
        except OverflowError:
            # Finite but corrupt components can overflow even in the sum.
            norm_sq = math.inf
        if abs(norm_sq - 1.0) > 0.1:
            return "has an orientation that is none"
        if abs(px) > MAX_RANGE or abs(py) > MAX_RANGE or abs(pz) > MAX_RANGE:
            return "is %.3g m from where its map began" % max(abs(px), abs(py), abs(pz))
        if self.raw_trail and stamp < self.raw_trail[-1][0] - STAMP_BACK_S:
            return "is stamped %.1f s before the one before it" % (self.raw_trail[-1][0] - stamp)
        return None

    def _refuse(self, now, why):
        """Point-LIO said something that is no pose (_no_pose): it is not
        passed on, and Point-LIO is restarted from the last pose that was one."""
        b = self.bridge
        if b is not None and b.get("smoke") and self.smoke["phase"] == "blind":
            return   # in smoke it says what it likes, and a new one would see no more (_into_smoke)
        if b is None:
            if KEEP_MAP and self.last and not self.lost:
                self._hold(now, "Point-LIO's pose %s" % why, True)
            else:
                # Nothing to go on from. lio_watchdog.py restarts one that stays out there.
                if now - self.refused_said > 5.0:
                    self.refused_said = now
                    rospy.logwarn("[map-frame] Point-LIO's pose %s — not passed on", why)
        elif b["killed"] is not None and not b["fresh"]:
            b["old_seen"] = now   # the instance already asked to go
        else:
            # Held for a pause, or the instance just come up: not this one either.
            rospy.logwarn("[map-frame] Point-LIO's pose %s — it is restarted, the pose is carried on", why)
            b["fresh"] = False
            self._restart_for(b, now)

    def _ran_away(self, stamp, p):
        """How fast Point-LIO's own pose has moved in the last half second, if
        nobody moves so fast: faster than MAX_SPEED, or than SLOW_RUN of it
        for SLOW_RUN_S. Once the lidar no longer holds it (smoke, a hand over
        it), the pose leaves at hundreds of m/s and does not come back; one
        started in mid-walk has left slowly, gaining 0.75 m/s²."""
        trail = self.raw_trail
        x, y, z = p.x, p.y, p.z
        trail.append((stamp, x, y, z))
        cutoff = stamp - RUN_WINDOW_S - 0.05
        while trail[0][0] < cutoff:
            trail.popleft()
        t, x0, y0, z0 = trail[0]
        dt = stamp - t
        if dt < 0.6 * RUN_WINDOW_S:
            self.raw_speed = 0.0
            return None
        self.raw_speed = v = math.hypot(x - x0, y - y0, z - z0) / dt
        if v <= SLOW_RUN * MAX_SPEED:
            self.fast_t = None
            return None
        if self.fast_t is None:
            self.fast_t = stamp
        return v if v > MAX_SPEED or stamp - self.fast_t > SLOW_RUN_S else None

    def _before_it_ran(self, slowly):
        """The last pose given out before Point-LIO's began to leave.

        slowly: it never passed MAX_SPEED. Then the last pose at a walker's
        speed is not it: on the four replays there are of one leaving so, that
        pose was 0.9–1.1 m out already and half as fast again as the wearer
        (1.4 m/s for 1.0), and walked on at that for eight seconds the pose
        was 4 m out. So further back, to before it began to gain speed: 0.6 m
        out there, and the wearer's speed to 0.05 m/s.
        """
        trail, half = self.trail, int(RUN_WINDOW_S * 10)
        calm = [i for i, p in enumerate(trail) if p["speed"] <= CALM * MAX_SPEED]
        if not calm:
            return trail[0]
        i = first = calm[-1]
        while slowly and i >= half and first - i < GAINING_S * 10 and \
                trail[i]["speed"] - trail[i - half]["speed"] >= GAINING:
            i -= 1
        # Half a second more: that speed is over RUN_WINDOW_S, and trails by as much.
        return trail[max(0, i - half)]

    # ── Smoke: the lidar seeing nothing ──────────────────────────────

    def _sight_changed(self, now):
        """The lidar has gone blind, or sees again (Sight): hold the pose, or
        have Point-LIO start afresh. Looked at with every scan that says
        otherwise than the last, and every tick: blind in a lift car is held
        once the ride is over."""
        if not SMOKE:
            return
        sm = self.smoke
        if self.sight.blind:
            if sm is None or sm["phase"] != "blind":
                self._into_smoke(now)
        elif sm and sm["phase"] == "blind":
            self._out_of_smoke(now)

    def _into_smoke(self, now):
        """The lidar sees nothing: hold the pose where the device was last
        seen from, until it sees again.

        In the smoke of a fire no point comes back from further than the
        lidar's own blind half metre (sight.py has the counts), Point-LIO
        takes none nearer, and says nothing. Until now that was a Point-LIO
        gone silent, like any other: the pose walked on for 8 s at the speed
        there had been, Point-LIO was restarted, and again ten seconds later,
        and each one that got a few points through a thinning of the smoke
        left at 11–58 m/s and was tied on where the last had got to. Three
        stays in smoke on 2026-12-20, 88 s, 66 s and 508 s through one door:
        13 restarts, poses given out up to 25 m, 20 m and 45 m from the door
        and up to 8 m under it, and back in clear air the device shown 20 m,
        19 m and 25 m from where it stood for as long as it was watched, the
        new instances tied on there and nothing drawn before within the
        2.5 m their walls were looked for.

        A new Point-LIO sees no more than the old one, so none is asked for
        while the lidar is blind, and whatever the one running says is not a
        pose (on_odom). The pose held is given out all the while (tick),
        turned as the gyro turns: where the wearer went in, which is the
        last place anything is known of. Not walked on: see sight.py for
        what steps and gyro made of those stays. No lift ride is followed
        either, the detector having no poses to go by.

        Held from the last pose of a scan that still saw (Sight.good_t): the
        smoke takes a second to close, from the front first, and Point-LIO's
        last poses are of half a view. Not further back than SMOKE_BACK_S.
        From a pose already carried on (_hold), where that has got to.
        """
        self._forget_revisit()
        if self.lost or self.ride_z0 is not None or (self.bridge and self.bridge["ride"]):
            return
        sm, b = self.smoke, self.bridge
        if sm:
            # Out of it and in again before the map was found: still where it went in the first time.
            sm.update(phase="blind", left=None, job=None, clouds=[], seen=0)
            if sm.get("pdr"):
                sm["pdr"].stop = "unanchored"  # no continuous trace through the search
            self.smoke_run += 1
        else:
            if b:
                held, q = b, b["q"]
            elif self.last:
                latest, good = self.last["stamp"].to_sec(), self.sight.good_t
                since = max(latest if good is None else good + 0.15, latest - SMOKE_BACK_S)
                held = next((p for p in reversed(self.trail) if p["stamp"].to_sec() <= since), self.last)
                q = held["off"]
            else:
                return   # no map yet: nothing to hold
            self.smoke = sm = {
                "x": held["x"], "y": held["y"], "z": held["z"], "q": q,
                "stamp": held["stamp"], "child": held["child"], "mono": held["mono"],
                "phase": "blind",      # then "back": the lidar sees, Point-LIO is starting; "join": its map is looked for
                "began": now, "n0": self.paces.n, "m0": self.paces.m,   # when, and the steps counted by then
                "left": None,          # once the lidar sees again: when, and how long and how far that was
                "job": None, "clouds": [], "seen": 0,
            }
            self.walk_axis.start = None
            if SMOKE_PDR and not b and self.imu_t is not None and self.gyro.windows >= 3:
                fit = self.walk_axis.fit(self.imu_t)
                stamp = held["stamp"].to_sec()
                if fit and 0 <= self.imu_t - stamp < 2.0 and self._imu_continuous(held):
                    origin = (held["x"], held["y"], held["z"])
                    sm["pdr"] = SmokePDR(self.imu_t, q_mul(q, self.gyro.q), self.gyro.bias, fit, origin)
                    if self.log:
                        self.log.row("pdr_start", self.imu_t, *origin, *fit[0], fit[1], *self.gyro.bias)
        self._smoke_bridge(now)
        self.leaving = self.refit = self.fresh = None
        self.arriving, self.beside = None, []
        self.landed = None   # a ride's landing still to be fitted: that is over
        rospy.logwarn("[map-frame] the lidar sees nothing (%d points of a scan from %.1f m or further) — smoke: the "
                      "pose is held where the device was last seen from, Point-LIO is neither gone by nor "
                      "restarted until the lidar sees again", self.sight.far or 0, BLIND_M)

    def _smoke_bridge(self, now):
        """The pose held through smoke (self.smoke), as one held while Point-LIO restarts (self.bridge)."""
        sm = self.smoke
        self.open_revisit = self.reach_t = None
        self.bridge = {
            "x": sm["x"], "y": sm["y"], "z": sm["z"], "q": sm["q"], "q_t": None,
            "stamp": sm["stamp"], "child": sm["child"], "mono": sm["mono"],
            "seq": self.raw_seq, "fresh": False, "old_seen": 0.0, "retried": False,
            "ride": False, "silent": False, "killed": None,
            "v": None, "q0": sm["q"], "shake": 0.0, "walked_to": now,     # not walked on,
            "z0": sm["z"], "climb": False, "climbing": False,              # nor up any stairs
            "up": [0.0, 0.0, 0.0, 0.0, 0.0, 0], "smoke": True,
        }
        self.fast_t = None
        return self.bridge

    def _log_vertical(self, sm, pdr):
        if pdr.vertical is None or not self.log:
            return
        # Window edges are IMU seconds since entry, not the later decision time.
        events = pdr.vertical.events
        for e in events[sm.get("logged_vertical", 0):]:
            self.log.row("pdr_vertical", self.imu_t, e["start"], e["end"], e["dz"],
                         e["low"], e["high"], e["steps"])
        sm["logged_vertical"] = len(events)

    def _out_of_smoke(self, now):
        """The lidar sees again: Point-LIO is started afresh, and the
        instance that then comes up is tied to the pose held (on_odom) and its
        map looked for in the one drawn before (_find_the_map).

        The one running has had no scan for as long as the smoke lasted, and
        what it makes of the first is not to be gone by: that day each was
        12–36° off the vertical when it next spoke.
        """
        sm = self.smoke
        pdr = sm.get("pdr")
        if pdr and pdr.vertical is not None and pdr.stop != "unanchored":
            if not pdr.stop:
                pdr.vertical.flush()
            self._log_vertical(sm, pdr)
            if self.log:
                self.log.row("pdr_end", self.imu_t, pdr.t-pdr.start, pdr.x, pdr.y, pdr.distance,
                             pdr.stop or ("gap" if pdr.vertical.lost else "complete"))
        sm["phase"] = "back"
        sm["left"] = {"mono": now, "seconds": now - sm["began"], "steps": self.paces.n - sm["n0"],
                      "walked": self.paces.m - sm["m0"]}
        rospy.logwarn("[map-frame] the lidar sees again after %.0f s (%d steps, about %.0f m walked meanwhile) — "
                      "Point-LIO is started afresh, the pose stays held until its map is found in the one drawn "
                      "before", sm["left"]["seconds"], sm["left"]["steps"], sm["left"]["walked"])
        self._restart_for(self.bridge, now)

    def _smoke_held(self, now, why, kill):
        """_hold, of an instance come up out of smoke whose map has not been
        found yet (it restarted, ran away, went silent): the pose is held
        where it was through the smoke, for the next one."""
        sm = self.smoke
        sm.update(phase="blind" if self.sight.blind else "back", job=None, clouds=[], seen=0)
        self.smoke_run += 1
        b = self._smoke_bridge(now)
        rospy.logwarn("[map-frame] %s, its map not yet found in the one drawn before the smoke — the pose stays "
                      "held where the device went into it", why)
        if kill and sm["phase"] == "back":
            self._restart_for(b, now)
        return b

    def _out_in_the_clear(self, now, raw, stamp):
        """A Point-LIO started after the smoke is up, its frame tied to the
        pose held, at raw in its own frame: from here its map is looked for
        in the one drawn before (_find_the_map)."""
        sm = self.smoke
        sm.update(phase="join", tied=raw, tied_stamp=stamp, at=raw, path=0.0, poses=0, due=EXIT_POSES, clouds=[], seen=0, job=None,
                  levelled=False)
        rospy.logwarn("[map-frame] Point-LIO is back %.1f s after the lidar saw again — what it sees is looked for "
                      "in the map drawn before the smoke, the pose held until then", now - sm["left"]["mono"])

    def _find_the_map(self, now, raw):
        """A pose (raw, its own frame) of the Point-LIO that came up out of
        smoke: look for what it has seen in the map drawn before, and once
        found lay its frame there. Returns what it saw meanwhile as map
        points (n, 3), then, else None.

        The frame is tied to the pose held, which is where the wearer went
        into the smoke; he has come out somewhere else, facing some other
        way (the gyro's heading is good to a degree after a minute and a
        half, and was 100° out after eight and a half). A restart anywhere
        else looks for the walls 2.5 m about (_joined), because further off
        what fits best is too often another place. Here there is nothing
        nearer to go by, so they are looked for all the way round and as far
        as was walked in the smoke (sight.find_wide), and a place is taken
        only if no other comes near it (_looked_wide): SMOKE_FIT of the
        walls seen on walls drawn before, and SMOKE_CLEAR more than the next
        best place. Failing that it is looked for again every SMOKE_EVERY
        poses, with the last SMOKE_CLOUDS scans: the wearer walks on, and
        sees more.

        Until it is found the pose held is still what goes out (on_odom) and
        nothing is drawn: a track leading off from the door at some angle,
        and then a jump, says less than a pose that stays. Not found
        SMOKE_GIVE_UP_S after the lidar saw again, the wearer is somewhere
        that was never drawn (out by another door): a new map is begun, as
        wherever else continuity is lost.

        The first look is EXIT_POSES after the tie, as for any Point-LIO
        started on a wearer walking: its first seconds swing, and the frame
        is levelled by the accelerometer first (_level), which takes as long
        to read. The looking is done in a thread of its own, the callbacks
        going on meanwhile: 4 s on an A55 at 50 m, 0.5 s at 10 m.
        """
        sm = self.smoke
        sm["poses"] += 1
        step = math.hypot(raw[0] - sm["at"][0], raw[1] - sm["at"][1])
        if step > 0.25:   # less is the pose wandering as the wearer stands
            sm["path"], sm["at"] = sm["path"] + step, raw
        job = sm["job"]
        if job is not None:
            if job["done"] is None:
                return None
            sm["job"] = None
            if job["run"] == self.smoke_run:
                got = self._map_found(now, job, raw)
                if got is not None:
                    return got
        if sm["poses"] < sm["due"]:
            return None
        out = now - sm["left"]["mono"]
        floors = sorted((f for f in self.floors if f.cells and f.seen >= WALKED_SEEN),
                        key=lambda f: abs(f.level - sm["z"]))[:3]
        if not floors:
            rospy.logwarn("[map-frame] nothing was drawn before the smoke that this could be found in — the map "
                          "goes on from where the device went into it")
            return self._smoke_left(None)
        if SMOKE_GIVE_UP_S and out > SMOKE_GIVE_UP_S:
            self._smoke_left(None)
            self._new_map("%.0f s out of the smoke and what is seen is nowhere in the map drawn before it" % out)
            return None
        sm["due"] = sm["poses"] + SMOKE_EVERY
        if not sm["clouds"]:
            return None
        if not sm["levelled"]:
            sm["levelled"] = True
            self._level(sm["tied"])
        reach = min(SMOKE_REACH_M[1], max(SMOKE_REACH_M[0], 1.2 * sm["left"]["walked"] + 3.0) + sm["path"])
        sm["job"] = job = {
            "run": self.smoke_run, "done": None, "T": self.T, "here": move_point(self.T, *raw), "reach": reach,
            "floors": floors, "cells": [np.fromiter(f.cells, np.int64, len(f.cells)) for f in floors],
            "clouds": list(sm["clouds"]), "seen": sm["seen"], "out": out,
        }
        if self.in_thread:
            threading.Thread(target=self._look_wide, args=(job,), daemon=True).start()
        else:
            self._look_wide(job)
        return None

    def _look_wide(self, job):
        try:
            job["done"] = self._looked_wide(job)
        except Exception as e:   # whatever it is, the poses go on
            rospy.logwarn("[map-frame] looking for the map drawn before the smoke: %r", e)
            job["done"] = (None, [], 0)

    @staticmethod
    def _looked_wide(job):
        """Where the scans of job lie in the floors of job: (which floor,
        [(share of the walls that fit, yaw, dx, dy), …] best first, wall
        cells seen). The floor is None if no place is clear of the others.

        Every place find_wide comes up with, on its coarse grid, is fitted
        again by find_floor on the floor's own (CELL), a degree or two and
        under a metre about, and it is that share which is gone by. Without
        the lock: nothing here is the node's.
        """
        xyz = job["xyz"] = thin(np.concatenate(job["clouds"]))
        q, t = job["T"]
        at = xyz @ np.asarray(q_matrix(q), np.float32).T + np.asarray(t, np.float32)
        here = job["here"]
        pivot = np.asarray(here[:2], np.float64)
        walls = at[(at[:, 2] > here[2] + 0.2) & (at[:, 2] < here[2] + 1.5), :2].astype(np.float64)
        walls = walls[np.hypot(walls[:, 0] - pivot[0], walls[:, 1] - pivot[1]) < FLOOR_HALF_M]
        seen = len(np.unique(np.floor(walls / CELL).astype(np.int64), axis=0)) if len(walls) else 0
        first = []
        if seen < SMOKE_WALLS:
            return None, first, seen
        for i, keys in enumerate(job["cells"]):
            old = (np.stack([(keys >> 32) - (1 << 30), (keys & 0xFFFFFFFF) - (1 << 30)], axis=1) + 0.5) * CELL
            fits = []
            for _, yaw, dx, dy in find_wide(old, walls, pivot, job["reach"], FLOOR_HALF_M):
                c, s = math.cos(yaw), math.sin(yaw)
                moved = (walls - pivot) @ np.array([[c, s], [-s, c]]) + pivot + (dx, dy)
                more, ex, ey, fit = find_floor(keys, moved, pivot + (dx, dy), 2.0, 0.8, 0.5)
                fits.append((fit, yaw + more, dx + ex, dy + ey))
            fits.sort(reverse=True)
            if SMOKE_DUMP:
                np.savez_compressed(os.path.join(SMOKE_DUMP, "look-%d-%d.npz" % (time.time() * 10, i)), cells=keys,
                                    walls=walls, pivot=pivot, reach=job["reach"], fits=np.array(fits))
            if fits and fits[0][0] >= SMOKE_FIT and fits[0][0] - (fits[1][0] if len(fits) > 1 else 0.0) >= SMOKE_CLEAR:
                return i, fits, seen
            first = first or fits
        return None, first, seen

    def _map_found(self, now, job, raw):
        """What a search for the map drawn before the smoke came to (job):
        found, the frame is laid there and what was seen since the tie is
        returned as map points; else None, and it is looked for again."""
        sm = self.smoke
        i, fits, seen = job["done"]
        if i is None:
            rospy.loginfo("[map-frame] %.0f s out of the smoke, what is seen is not yet told apart in the map drawn "
                          "before, looked for %.0f m about: %s", job["out"], job["reach"],
                          "%d wall cells in view, too few" % seen if not fits else
                          ", ".join("%d%% at %+.1f, %+.1f m and %+.0f°" % (100 * f, dx, dy, math.degrees(yaw))
                                    for f, yaw, dx, dy in fits[:3]))
            return None
        floor, (fit, yaw, dx, dy) = job["floors"][i], fits[0]
        xyz = job["xyz"]
        later = sm["clouds"][job["seen"] - sm["seen"]:] if sm["seen"] > job["seen"] else []
        if later:
            xyz = np.concatenate([xyz, thin(np.concatenate(later))])
        xyz = xyz @ np.asarray(q_matrix(self.T[0]), np.float32).T + np.asarray(self.T[1], np.float32)
        # On the floor he went in on the height held is the better, unless the ceiling says otherwise.
        same = abs(floor.level - sm["z"]) < FLOOR_SAME_M
        move = self._lay_on(floor, xyz, job["here"], None, job["reach"], False, level=not same, found=(yaw, dx, dy, fit))
        if move is None:
            return None
        at = move_point(self.T, *raw)
        left = sm["left"]
        pdr = sm.get("pdr")
        if self.log and pdr and pdr.vertical is not None and not pdr.stop:
            # The wearer may have walked many metres while the map was
            # sought. Transform the *first* returning pose, not the latest.
            anchor = move_point(self.T, *sm["tied"])
            self.log.row("pdr_anchor", self.imu_t, sm["tied_stamp"]-pdr.t, *anchor, fit, int(same))
        self.smoke_was = {"mono": now, "found": True, "seconds": left["seconds"], "steps": left["steps"],
                          "walked": left["walked"], "off": math.hypot(at[0] - sm["x"], at[1] - sm["y"])}
        self.smoke = None
        rospy.logwarn("[map-frame] out of the smoke: the map drawn before is found again %.0f s after the lidar "
                      "saw, the device %.1f m from where it went in %.0f s before (%d%% of the walls seen fit "
                      "there, %d%% at the next best place)", now - left["mono"], self.smoke_was["off"],
                      left["seconds"] + now - left["mono"], 100 * fit, 100 * fits[1][0] if len(fits) > 1 else 0)
        return xyz @ np.asarray(q_matrix(move[0]), np.float32).T + np.asarray(move[1], np.float32)

    def _smoke_left(self, why):
        """The stay in smoke is over with the map drawn before not found
        (why, or nothing was drawn): the frame stays as it was tied, where
        the device went in. Returns what was seen since as map points, or
        None."""
        sm = self.smoke
        if sm is None:
            return None
        self.smoke, self.smoke_run = None, self.smoke_run + 1
        if why:
            rospy.logwarn("[map-frame] %s before the map drawn before the smoke was found again — it goes on from "
                          "where the device went into the smoke", why)
        left = sm["left"] or {"seconds": 0.0, "steps": 0, "walked": 0.0}
        self.smoke_was = {"mono": time.monotonic(), "found": False, "seconds": left["seconds"], "steps": left["steps"],
                          "walked": left["walked"], "off": 0.0}
        if not sm["clouds"]:
            return None
        xyz = thin(np.concatenate(sm["clouds"]))
        return xyz @ np.asarray(q_matrix(self.T[0]), np.float32).T + np.asarray(self.T[1], np.float32)

    def _evidence(self, now, state):
        """Read only. A held or extrapolated output is never a fresh LIO observation."""
        if self.lost or (self.bridge and self.bridge.get("silent")):
            phase = "lost"
        elif self.ride_z0 is not None:
            phase = "lift"
        elif self.bridge:
            phase = "bridge"
        elif self.leaving or self.fresh or self.refit or self.revisit_shift:
            phase = "align"
        else:
            phase = "normal"
        t = self.imu_t
        scan = age_ms(now, self.scan_mono, t - self.sight.t) if t is not None and self.sight.t is not None else -1
        pose = age_ms(now, self.last["mono"], t - self.last["stamp"].to_sec()) if self.last and t is not None else -1
        imu = self.imu_clock.age(now) if t is not None else -1
        return self.fusion.sample(state, phase, imu, scan, pose, self.sight.far,
                                  t, t is not None and self._in_tunnel(t))

    def _sight_said(self, now):
        """What /pointlio/sight is to say, as a message, or None: said once a
        second, and at once when the state changes.

        {"state": "clear" | "blind" | "finding", "frame": the map's name,
         "t": s, "far": points of the last scan from 0.5 m on}, and from the
        lidar going blind until the map is found again: "at": [x, y, z] where
        the pose is held, "seconds" blind so far, "steps" and "walked" (m)
        in that time (not a bound), optional training-only "pdr", and, seeing again
        ("finding"), "out": s since. "last": how the last stay ended, for
        ten minutes after: {"found", "seconds", "steps", "walked", "off": m
        from where the device went in to where it was found, "ago": s}.
        """
        sm = self.smoke
        state = "clear" if not (sm or self.sight.blind) else "blind" if not sm or sm["phase"] == "blind" else "finding"
        # tick's timestamp may predate callbacks that ran while fsync waited.
        evidence = self._evidence(time.monotonic(), state) if ACT else None
        # Display-only: don't feed a height warning into pace or training.
        rh = self.return_height
        if (evidence and evidence.tunnel and rh.check.conflict and rh.last is not None
                and -0.2 <= self.imu_t-rh.last < 1.2):
            evidence = evidence._replace(conflict=evidence.conflict | HEIGHT_CONFLICT)
        if evidence and self.open_height.risk:
            evidence = evidence._replace(conflict=evidence.conflict | HEIGHT_DRIFT)
        quality = decide(evidence) if evidence else None
        pdr = sm.get("pdr") if sm and state == "blind" and SMOKE_PDR else None
        if pdr and not pdr.stop and not self._imu_continuous(sm):
            pdr.stop = "imu"
        # A stopped training trace must disappear on this tick, even if
        # the main quality was already 'lost' throughout the smoke.
        key = (self.frame, state, quality, pdr.stop if pdr else None)
        if key == self.sight_said[1] and now - self.sight_said[0] < 1.0:
            return None
        self.sight_said = (now, key)
        said = {"state": state, "frame": self.frame, "t": round(time.time(), 2), "far": self.sight.far}
        if quality:
            said["quality"] = quality._asdict()
            if self.log and self.imu_t is not None:
                self.log.row("q1", self.imu_t, *evidence, *quality)
        if sm:
            left = sm["left"] or {"seconds": now - sm["began"], "steps": self.paces.n - sm["n0"],
                                  "walked": self.paces.m - sm["m0"]}
            said.update(at=[round(sm[k], 2) for k in "xyz"], seconds=round(left["seconds"], 1), steps=left["steps"],
                        walked=round(left["walked"], 1))
            if sm["left"]:
                said["out"] = round(now - sm["left"]["mono"], 1)
            elif SMOKE_PDR:
                if pdr:
                    said["pdr"] = pdr.report(left["seconds"])
                    if self.log:
                        self._log_vertical(sm, pdr)
                        self.log.row("pdr", self.imu_t, left["seconds"], pdr.x, pdr.y, pdr.distance,
                                     said["pdr"]["status"], left["steps"])
                else:
                    said["pdr"] = {"status": "uncalibrated"}
        was = self.smoke_was
        if was and now - was["mono"] < 600.0:
            said["last"] = {"found": was["found"], "seconds": round(was["seconds"], 1), "steps": was["steps"],
                            "walked": round(was["walked"], 1), "off": round(was["off"], 1),
                            "ago": round(now - was["mono"])}
        return String(data=json.dumps(said, separators=(",", ":")))

    def on_recalibrate(self, msg):
        """The entrypoint, once the stack is up: what was seen until now was
        Point-LIO being started over, not a walk."""
        if msg.data:
            with self.lock:
                self._new_map("asked to start again")

    def _orientation_for_ride(self, t0, last):
        """The orientation to carry through a ride that began at t0, gyro taken
        off, and the time of the pose its heading is that of.

        The tilt is Point-LIO's latest. The heading is not: on the recorded
        rides it had crept up to 6° by the time the car was known to be
        moving, most of it inside the car (steel walls, and a push the lidar
        does not see). The heading of the last pose before the car, carried by
        the gyro for those ten seconds, came within 2°. Failing such a pose,
        the one the ride began with.

        As far as the gyro is then seen to run off against the car's walls,
        that is taken out where the heading is used (_car_turned).
        """
        now = last["off"]
        if self.leaving:
            # Not out of the car since the last ride (it stopped at a floor on
            # the way): still the heading that ride was given.
            t, q, since = t0, self.leaving["q"], self.leaving["q_t"]
            if since is None:
                since = t0   # a Point-LIO still settling (_hold): the heading it was tied with
        else:
            # Walk back only to the last outside pose, keeping the last pre-ride pose as fallback.
            cutoff = t0 - BEFORE_CAR_S
            chosen = None
            for h in reversed(self.q_hist):
                if h[0] <= t0:
                    if chosen is None:
                        chosen = h
                    if h[2] > self.out_m and h[0] >= cutoff:
                        chosen = h
                        break
            if chosen is None:
                # History began after the ride: apply the same preference to all available poses.
                if not self.q_hist:
                    return now, last["stamp"].to_sec()
                chosen = next((h for h in reversed(self.q_hist)
                               if h[2] > self.out_m and h[0] >= cutoff), self.q_hist[-1])
            t, q, _ = chosen
            since = t
        # Both have the gyro taken off, so they differ by what Point-LIO turned
        # and the gyro did not. Only its part about the vertical is undone.
        x, y, z, w = q_mul(q, q_inv(now))
        n = math.hypot(z, w)
        rospy.loginfo("[map-frame] heading taken from %.1f s before the ride: Point-LIO has turned "
                      "%+.1f° since that the gyro has not", t0 - t,
                      -math.degrees(math.remainder(2 * math.atan2(z, w), 2 * math.pi)))
        return q_mul((0.0, 0.0, z / n, w / n), now), since

    def _car_turned(self, since, stamp):
        """How far the heading carried by the gyro from `since` has run ahead
        by stamp, rad, by the walls of the lift car (CarWalls). 0 where they
        do not say, or it is not a ride that is carried over."""
        return (self.car.turned(since, stamp) or 0.0) if since is not None else 0.0

    def _landing(self, x, y, z, boarding=False):
        """The lift landing the device is at, a ride beginning (boarding) or
        ending here: [x, y, z] as it was when a ride last did, or as now if
        none did.

        A ride's height is the accelerometer's and good to 0.2 m in 30. The
        height between two rides is Point-LIO's, and that drifts: 160 m
        walked out of doors from a lift and back to it, it stood 1.3 m higher
        in the same car. Counted from there the ride up, right to 0.2 m, came
        out 1.5 m over the floor the walk began on. That is further than
        FLOOR_SAME_M, so the floor was taken for one never seen, the map was
        not laid back on it, and it was drawn a second time 1 m up and 7°
        round. Counted from the height the ride down had ended at, it comes
        out 0.2 m over that floor.

        Near in plan is wide: the cars of one bank stop at the same heights,
        and what tells one landing from the next is the height. Storeys are
        2.8 m apart or more, so LANDING_SAME_M is the nearer one of two.

        That is not far enough for a run. Out of a lift, 90 m out of doors
        and back at 3.5 m/s, and into the car across the lobby from it, 5.6 m
        away: Point-LIO had the height 2.4 m lower (1.9 m, the same recording
        replayed; its map lay 4° off level by then). No landing was known
        there, the ride up nine storeys came out 2.1 m under the floor the
        walk began on and 1.4 m over the one below, where a ride had begun,
        and that is where the floor was drawn: two storeys alike, one on the
        other. But no stairs had been walked since the ride down (self.stop,
        _on_one_floor), so the floor was the one that ride had ended on,
        whatever the height had done: for a ride beginning there, the height
        is that landing's. Within BANK_M of it, where it is one bank of
        lifts; further off the ground may well lie lower.
        """
        near = [at for at in self.landings
                if math.hypot(at[0] - x, at[1] - y) < LANDING_NEAR_M and abs(at[2] - z) < LANDING_SAME_M]
        at = self.stop
        if not near and boarding and at is not None and \
                math.hypot(at[0] - x, at[1] - y) < BANK_M and abs(at[2] - z) < STOREY_M:
            rospy.logwarn("[map-frame] no stairs walked since the last ride ended %.1f m from here: the same floor, "
                          "and the height is taken from then, %+.2f m from where Point-LIO has it now",
                          math.hypot(at[0] - x, at[1] - y), at[2] - z)
            return at
        if not near:
            self.landings.append([x, y, z])
            return self.landings[-1]
        at = min(near, key=lambda at: abs(at[2] - z))
        if abs(at[2] - z) > 0.1:
            rospy.logwarn("[map-frame] a lift landing known from an earlier ride: the height is taken from then, "
                          "%+.2f m from where Point-LIO has it now", at[2] - z)
        return at

    def _on_one_floor(self, x, y, z):
        """A pose, map frame, between two rides: once the device has been on
        stairs, where the last ride ended is no longer the floor it is on
        (self.stop, _landing).

        Stairs are height for path: on two recorded walks the height changed
        by 3.0–3.3 m within 8 m walked on every flight, and by 0.5 m at most
        anywhere else, indoors, out of doors at a run, and with Point-LIO's
        height running off as above (0.4 m). A ramp of 1 in 8 is taken for
        stairs too, and rightly: it leads to another storey as well.
        """
        if self.stop is None:
            return
        w = self.steps
        if w and math.hypot(x - w[-1][1], y - w[-1][2]) < 0.25 and abs(z - w[-1][3]) < 0.25:
            return   # standing: what the pose wanders by is no path
        s = w[-1][0] + math.hypot(x - w[-1][1], y - w[-1][2]) if w else 0.0
        w.append((s, x, y, z))
        while w[0][0] < s - STAIRS_RUN_M:
            w.popleft()
        zs = [r[3] for r in w]
        if max(zs) - min(zs) > STAIRS_M:
            rospy.loginfo("[map-frame] %.1f m up or down within %.0f m walked: stairs — the floor is no longer "
                          "the one the last ride ended on", max(zs) - min(zs), STAIRS_RUN_M)
            self.stairs = (self.imu_t, self.stop)
            self.stop = None
            w.clear()

    def _no_stairs(self, t0):
        """A lift ride is known to have begun at t0, some time ago (a car the
        lidar sees out of: elevator.py): what Point-LIO's height did since
        was the car's going, as far as it saw that, and no stairs walked.

        So the floor the ride began on is still the one the last ride ended
        on, if it was until then (_landing). And nothing was walked on since:
        the car was drawn as it rose, and passing FLOOR_SAME_M that began a
        floor, where a ride ending later would have looked for its walls.
        """
        if self.stairs and self.stop is None and self.imu_t is not None and self.stairs[0] >= t0:
            rospy.loginfo("[map-frame] those were no stairs but the lift: the floor it began on is still the one "
                          "the last ride ended on")
            self.stop = self.stairs[1]
        self.stairs = None
        self.floors = [f for f in self.floors if f.since is None or f.since < t0]

    def _ride_ended(self, dh):
        if self.ride_z0 is None:
            return
        here = self.bridge or self.last
        known = len(self.landings)
        raw_arrival = self.ride_z0 + dh
        at = self._landing(here["x"], here["y"], raw_arrival)
        self.landed = at if len(self.landings) > known else None   # where it is, is still to be fitted (_lay_on)
        self.stop = at
        self.steps.clear()
        z = at[2]
        self.ride_z0 = None
        near = self._floor_at(z, new=False)
        self.arriving = near if near and near.cells else None
        self.beside = sorted((f for f in self.floors if f is not self.arriving and f.cells
                              and abs(f.level - z) < ARRIVE_M), key=lambda f: abs(f.level - z))
        self.shaft = None
        if (SHAFT_RETURN and self.landed is None and self.arriving and not self.beside and abs(dh) >= 2.
                and getattr(self, "boarding", None) and not self.open_height.risk):
            self.shaft = returning_shaft(self.landings, self.boarding, raw_arrival, [self.arriving])
        self.boarding = None
        b = self.bridge
        if b:
            b["z"] = z
            if b.get("glass") and (not b["slowing"] or (b["fresh"] and not b["stood"])):
                # The instance that came up in the car saw the shaft go by as the last did, and the one asked
                # for as the car slowed has spoken before it stood. One more, now that nothing moves: the
                # pose is held as it has been until that one speaks (on_odom).
                #
                # Not if the car stood as good as still when it first spoke (RideDetector.standing): the stop
                # is told when the push is over, and by then that one has seen nothing go by. On a replay it
                # spoke 0.09 s before the stop was told, was started over for it, and the next was 2.1 s.
                rospy.loginfo("[map-frame] the car has stopped — Point-LIO is started again where it stands still")
                b["fresh"] = False
                self._restart_for(b, time.monotonic())
        else:
            self._pin_height(z)

    def _floor_at(self, z, new=True):
        """The Floor a device at height z is on; one is begun if none is, or None."""
        near = min(self.floors, key=lambda f: abs(f.level - z), default=None)
        if near is None or abs(near.level - z) >= FLOOR_SAME_M:
            if not new:
                return None
            near = Floor(z)
            near.since = self.imu_t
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
        self._smoke_left("a lift was ridden")
        self._car_seen()
        seen = self.det.seen
        rospy.logwarn("[map-frame] a lift ride seen only now that it is over: %+.2f m%s — "
                      "height moved, Point-LIO left running", dh,
                      ", %+.2f m of it in Point-LIO's height already (a car the lidar sees out of)" % seen if seen else "")
        if seen:
            self._no_stairs(self.det.began)
        if self.leaving and not self.leaving["car"]:
            # A new instance still settling (_hold): what it has seen so far is the car,
            # and the floor that was left. Nothing of that is fitted or drawn on this one.
            self.leaving["clouds"] = []
        if self.refit and self.refit.get("join"):
            self.refit = None
        self.ride_z0 = self._landing(self.last["x"], self.last["y"], self.last["z"] - seen, True)[2]
        self._in_a_car_at(self.ride_z0)
        self._ride_ended(dh)
        if self.arriving:
            # A floor from before: the height the device had in a car there, or
            # failing that was walked at, rather than where this ride came out
            # (0.3–0.8 m off when it was caught late).
            known = self.arriving.lift_z
            self._pin_height(self.arriving.level if known is None else known)
        self.arriving, self.beside = None, []   # nothing is fitted without a new instance
        if self.z_out is not None:
            lo, hi = LATE_STEP_M
            self.late_step = min(hi, max(lo, abs(self.last["z"] - self.z_out) / LATE_POSES))

    def _pin_height(self, z):
        """Shift the map frame so that Point-LIO's current height reads z."""
        self._forget_revisit()
        if self.last:
            q, (tx, ty, tz) = self.T
            self.T = (q, (tx, ty, tz + z - self.last["z"]))
            self.last["z"] = z

    def _kill_lio(self):
        def run():
            try:
                kill_node(LIO_NODE)
            except Exception as e:
                rospy.logwarn("[map-frame] could not ask %s to shut down (%s) — rosnode kill instead", LIO_NODE, e)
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

    def _landing_output(self, stamp, z):
        """Ease only the displayed stop correction, never the map or the next ride's origin."""
        stop, previous = self.leaving.pop("settle")
        t = self.imu_t
        step = LATE_STEP_M[1]
        # Do not chase a moving wearer or conceal a larger relocation.
        if (t is not None and 0 <= t - stop < LANDING_SETTLE_S and -.1 <= t - stamp < .5
                and self.reach_t is not None and 0 <= t - self.reach_t < .5
                and self.reach is not None and 0 < self.reach <= self.out_m
                and self.raw_speed < 0.15 and not self.sight.blind and not self.smoke
                and step < abs(z - previous) <= 5 * step):
            z = previous + math.copysign(step, z - previous)
            self.leaving["settle"] = (stop, z)
        return z

    # ── Point-LIO odometry ───────────────────────────────────────────

    def _learn_stride(self, stamp, p, q, fast, discontinuity):
        """Only learn from motion seen by the lidar, never from the pace
        constraint itself. Watch mode keeps the existing calibration intact."""
        held = (self.tunnel_t is not None and abs(stamp-self.tunnel_t) < 2.0 and not self.tunnel.inside
                and self.tunnel.sure and self.tunnel.median > STRIDE_HELD and not fast
                and self.bridge is None and self.smoke is None and self.ride_z0 is None
                and self.fusion.view_state == "clear")
        if GAIT_GUARD != "true":
            self.stride.add(stamp, p.x, p.y, self.paces.n, held)
            if GAIT_GUARD != "watch" or not self.log:
                return
        if discontinuity:
            self.gait_profile = GaitProfile()
        good = (held and not discontinuity and not self.sight.blind
                and decide(self._evidence(time.monotonic(), "clear")).level == "tracking")
        obs = (stamp, (p.x, p.y, p.z), q_matrix(q), self.paces.n, self.shake.now,
               self.imu_t is not None and self.pace.possible_run(self.imu_t), good)
        if GAIT_GUARD == "true":
            result = self.gait_profile.train(self.stride, *obs)
        else:
            result = self.gait_profile.observe(*obs)
        if self.log and result:
            self.log.row("gait1", stamp, self.frame, self.inst, GAIT_GUARD, *result, self.stride.m)

    def on_odom(self, msg):
        now = time.monotonic()
        seq = int(msg.header.seq)
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        q = (o.x, o.y, o.z, o.w)
        stamp = msg.header.stamp.to_sec()
        held_back = None
        with self.lock:
            restarted = self.raw_seq is not None and seq < self.raw_seq
            if restarted:
                self.open_revisit = self.reach_t = None
                self.gyro.forget()
                self.raw_trail.clear()
                self.fast_t = None
            why = self._no_pose(stamp, p, q)
            if why:
                if not restarted:
                    self.raw_seq = seq   # of a new instance it is left, so that its next pose is still seen as its first
                self._refuse(now, why)
                return
            if self.raw_trail and stamp <= self.raw_trail[-1][0]:
                # A duplicate or mildly out-of-order pose cannot refresh
                # the watchdog, rewind the filter or count as new motion.
                return
            quiet = now - self.raw_mono
            # By its own stamps: late here may be this node having been busy (a fit takes a second).
            skipped = bool(self.raw_trail) and stamp - self.raw_trail[-1][0] > STALL_MAX_S
            if restarted or (self.raw_trail and stamp - self.raw_trail[-1][0] >= .6):
                self._forget_revisit()
            fast = self._ran_away(stamp, p)
            self.raw_seq, self.raw_mono = seq, now
            self.raw_xy = (p.x, p.y)
            self.raw_q = q
            # A stride is learned of a pose the lidar holds all round, and of Point-LIO's own: not of one it was told.
            self._learn_stride(stamp, p, q, fast, restarted or skipped)
            self.pace.stride = self.stride.m
            if abs(self.stride.m - self.stride_said) >= STRIDE_SAID_M:
                rospy.loginfo("[map-frame] the wearer's step: %.2f m by the lidar (taken for %.2f m until now)",
                              self.stride.m, self.stride_said)
                self.stride_said = self.stride.m
            sm = self.smoke
            if sm and sm["phase"] == "blind":
                return   # what Point-LIO says in smoke is no pose: the one held goes out instead (tick)
            b = self.bridge
            if b is None and KEEP_MAP and self.last and not self.lost:
                if restarted:
                    b = self._hold(now, "Point-LIO restarted", False)
                elif skipped:
                    b = self._hold(now, "Point-LIO said nothing for %.1f s" % quiet, True)
                elif fast:
                    # From where it was before it left, as far as that is known.
                    b = self._hold(now, "Point-LIO's pose ran away at %.0f m/s" % fast, True,
                                   self._before_it_ran(fast <= MAX_SPEED))
                if sm and sm["phase"] == "blind":
                    return   # held again, and the lidar blind again meanwhile (_smoke_held)
            if b and not b["fresh"]:
                if restarted or (b["ride"] and quiet > 1.0 and now - b["mono"] > 1.0):
                    b["fresh"] = True
                    b["stood"] = bool(b.get("slowing")) and self.det.standing   # behind glass (_ride_ended)
                elif b["killed"] is not None:
                    b["old_seen"] = now  # the old instance is still talking
                    return
                elif skipped:
                    self._restart_for(b, now)
                    return
                else:
                    # It only paused, and goes on in the frame it had.
                    rospy.loginfo("[map-frame] Point-LIO goes on after %.1f s", quiet)
                    self.bridge = b = None
                    if sm:
                        sm["phase"] = "join"   # and its map is looked for as before (_smoke_held)
            if b:
                if seq < SKIP_FIRST or (b.get("glass") and self.ride_z0 is not None):
                    return   # settling; or in a car it sees out of, where what it says is no pose (_ride_started)
                smoky = b.get("smoke")
                self._walk_on(b, now)
                self._climb(b, now)
                held = (b["x"], b["y"], b["z"])
                upright = None if smoky else self._held_up(b)   # minutes of the gyro alone say nothing of it
                # Behind glass the pose held is one Point-LIO gave with the shaft going by already, and that
                # tips it over: 7–8° where the first push ended on the ride recorded, 15–25° three seconds on.
                # Tied to as it stood, the frame lay 9.2°, 9.2° and 10.4° off on three replays, the last beyond
                # what the levelling outside the car believes: left so, 60 m on the walk ended 10.4 m under the
                # floor it began on. In a car nothing speeds up or slows but up and down, and the wearer
                # stood still for the ride to be known: the accelerometer is right about it to a degree.
                if upright and (upright[1] > LEVEL_MAX_DEG or (b.get("glass") and upright[1] > NEW_LEVEL_DEG)):
                    rospy.logwarn("[map-frame] the held pose stood %.1f° off the vertical by the accelerometer — "
                                  "set upright before Point-LIO is tied to it", upright[1])
                    b["q"] = q_mul(upright[0], b["q"])
                hold_q = q_mul(b["q"], self.gyro.at(stamp))
                ahead = self._car_turned(b["q_t"], stamp)
                if ahead:
                    hold_q = q_mul((0.0, 0.0, math.sin(-ahead / 2), math.cos(-ahead / 2)), hold_q)
                # The lidar's cable: the IMU is in the lidar, so the gyro was away too.
                blind = not b["ride"] and not self._imu_continuous(b)
                # Out of smoke the heading is the gyro's as well, for what minutes of it are worth; which way
                # is up is the new instance's own.
                self.T = (tie_heading if blind or smoky else tie_frames)(held, hold_q, (p.x, p.y, p.z), q)
                self.bridge = None
                self.way = self.way_hint = None
                self.motion, self.in_place = Motion(), None
                self.return_height = ReturnHeight()
                going = b.get("tunnel") and (b.get("going") or b.get("v"))
                if going and not b["ride"] and not smoky and not blind:
                    # Started under a wearer walking down a tunnel, it has him standing, and nothing it sees
                    # says otherwise: it is told which way he was being walked on (tunnel_hold.hpp, Way).
                    gx, gy, _ = move_point((q_inv(self.T[0]), (0.0, 0.0, 0.0)), going[0], going[1], 0.0)
                    self.way_hint = (stamp + WAY_HINT_S, math.atan2(gy, gx))
                self.leaving = {"q": b["q"], "q_t": b["q_t"], "poses": 0, "mono": None, "off": [], "clouds": [],
                                "tied": (p.x, p.y, p.z), "car": b["ride"],
                                # Behind glass the pose stood in the car until this instance spoke, the wearer
                                # perhaps not (_ride_started): the floor is looked for as far as after a _hold.
                                "shift": JOIN_SHIFT_M if b.get("glass") else FLOOR_SHIFT_M}
                self.inst += 1
                self.fusion = Fusion()
                self.walls = []   # those were the old instance's
                self.up = Plumb(stamp)
                if smoky:
                    self.leaving = None
                    self.joins += 1
                    self.refit = None
                    self.arriving, self.beside = None, []
                    self._out_in_the_clear(now, (p.x, p.y, p.z), stamp)
                elif b["ride"]:
                    rospy.loginfo("[map-frame] Point-LIO is back after %.1fs — same map continues",
                                  now - b["mono"])
                else:
                    self.joins += 1
                    self.refit = None
                    if self.ride_z0 is None:
                        near = self._floor_at(b["z"], new=False)
                        self.arriving, self.beside = near if near and near.cells else None, []
                    rospy.logwarn("[map-frame] Point-LIO is back after %.1fs — same map continues, %.1f m on from "
                                  "where it was last heard (%d such since the start)%s", now - b["mono"],
                                  math.hypot(b["x"] - self.last["x"], b["y"] - self.last["y"]), self.joins,
                                  ", the IMU having been away too" if blind else "")
            elif restarted or self.lost:
                self._new_map("Point-LIO restarted")

            outside = (self.reach or 0.0) > self.out_m
            # Do not learn from the car. Under the callback lock both raw
            # and map offsets use the same gyro sample, even if T changes.
            gyro_q = self.gyro.learn(stamp, q) if outside else self.gyro.at(stamp)
            gyro_inv = q_inv(gyro_q)
            if self.up is None:
                self.up = Plumb(stamp)
            self.up.add_pose(stamp, p.x, p.y, p.z)
            self.raw_off = (stamp, q_mul(q, gyro_inv))
            if self.up.pending:
                if (self._can_defer_level() and not (fast or skipped or restarted or b)
                        and self.gyro.hist and self.gyro.hist[0][0] <= stamp <= self.gyro.hist[-1][0]
                        and (self.gyro.lost_t is None or stamp >= self.gyro.lost_t)):
                    self.up.catch_up(self.raw_off, self.imu_t)
                else:
                    self.up.pending.clear()
            if self.fresh_due:
                # Scans are kept back only if the device is carried at a walk: lying still, the map is level.
                self.fresh_due = False
                self.fresh = {"t": stamp, "at": (p.x, p.y, p.z), "clouds": [] if self.shake.now > 0.5 else None}
            if self.fresh and (self.ride_z0 is not None or self.leaving):
                self.fresh = None   # another instance already: that one is levelled where it is tied on
            if self.ride_z0 is not None:
                pass   # in a moving car: the frame stays as it is
            elif self.smoke:
                held_back = self._find_the_map(now, (p.x, p.y, p.z))
            elif self.leaving:
                held_back = self._leave_car(now, outside, stamp, (p.x, p.y, p.z), q)
            elif self.fresh:
                if stamp - self.fresh["t"] >= NEW_LEVEL_S:
                    held_back = self._begun()
            elif (KEEP_LEVEL and not (self.refit and self.refit.get("matching"))
                  and not self.revisit_shift and not (self.revisit_job and REVISIT == "true")):
                # While scans are held back to be fitted too (self.refit): see _keep_level.
                # Only defer the tilt during the actual search, not while collecting scans.
                self._maybe_keep_level(stamp)
            self._tunnel_height(stamp, (p.x, p.y, p.z))
            if self.revisit_shift:
                self._advance_revisit(stamp, (p.x, p.y, p.z), time.monotonic())
            x, y, z = move_point(self.T, p.x, p.y, p.z)
            if self.log and KEEP_LEVEL and not self.revisit_shift:
                if fast or skipped or restarted or b:
                    self.open_revisit = self.reach_t = None
                else:
                    self._log_open_revisit(stamp, (p.x, p.y, p.z), z)
            q = q_mul(self.T[0], q)
            off = q_mul(q, gyro_inv)
            self.q_hist.append((stamp, off, self.reach or 0.0))
            while self.q_hist[0][0] < stamp - BEFORE_CAR_S - 10.0:
                self.q_hist.popleft()
            self.last = {"x": x, "y": y, "z": z, "q": q, "off": off, "mono": now, "speed": self.raw_speed,
                         "shake": self.shake.now, "stamp": msg.header.stamp, "child": msg.child_frame_id}
            self.trail.append(self.last)
            if SMOKE and SMOKE_PDR:
                self.walk_axis.see(stamp, x, y, z, q, self.paces,
                                   not (fast or restarted or b or self.smoke or self.leaving or self.revisit_shift
                                        or self.ride_z0 is not None)
                                   and self.fusion.view_state == "clear"
                                   and (self.sight.far or 0) >= Sight.HIGH and not self._in_tunnel(stamp))
            if self.ride_z0 is None:
                if not (self.leaving and self.leaving["car"]):
                    # Out of a car the frame is not level until the heading is taken again (_leave_car): one
                    # tied 9° off after a ride behind glass, 6 m of the landing were 1.0 m of height, "stairs".
                    self._on_one_floor(x, y, z)
                self.climb.pose(stamp, z)
            else:
                self.climb.forget()   # in a moving car the pose's height is not the device's
            if self.imu_t is not None:
                self.det.add_pose(self.imu_t, x, y, z)
            z = self._height(z)
            if self.smoke:
                # Until its map is found in the one drawn before, where this instance has the device says
                # nothing of where it is: the pose held goes out, turned as the device is.
                sm = self.smoke
                x, y = sm["x"], sm["y"]
                z = self.z_out = sm["z"]
            self._remember_z(z)
            if self.leaving and "settle" in self.leaving:
                z = self._landing_output(stamp, z)
            said = (x, y, z)
            if self.log and self.imu_t is not None:
                self.log.row("o", self.imu_t, said[0], said[1], self.last["z"], z)
            msg.header.frame_id = self.frame
            if held_back is not None:
                # What was seen since the restart, now that the frame is where it stays.
                self._floor_at(self.last["z"]).add(held_back, self.last["z"], self.inst, (x, y))
                self.clouds += 1
                held_back = xyz_cloud(Header(stamp=msg.header.stamp, frame_id=self.frame), held_back)
        p.x, p.y, p.z = said
        o.x, o.y, o.z, o.w = q
        self.pub_odom.publish(msg)
        if held_back is not None:
            self.pub_cloud.publish(held_back)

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

        The gyro runs off as well: 1–4° in a ride, on a walk with three. As
        far as the car's walls showed it to (CarWalls), that is taken out.

        The same is done for an instance that came up anywhere else (_hold):
        started while the wearer walks, its first poses swing as much. What it
        saw meanwhile is returned as map points once the frame is where it
        stays (_joined). It need not get out of anything first, but it does
        wait while the device is seen to be in a car: one killed as the wearer
        stopped at the lift settled 8 s later, as the car set off. The four
        walls of the car fitted the lobby's 2 m off (99%), and the ride was
        not known for one, the frame having moved in the middle of it.
        """
        lv = self.leaving
        if lv["mono"] is None:
            lv["mono"] = now
        small = not outside and self.reach is not None   # seen to be in a small place, not just unseen
        if outside or not (lv["car"] or small):
            lv["poses"] += 1
            if lv["poses"] > EXIT_POSES - EXIT_MEAN:
                lv["off"].append(heading_off(self.T, lv["q"], self.gyro.at(stamp), raw_q))
        if lv["poses"] >= EXIT_POSES:
            ahead = self._car_turned(lv["q_t"], stamp)
            angle = sum(lv["off"]) / len(lv["off"]) - ahead
            self.T = turn_frame(self.T, angle, raw_xyz)
            self.leaving = None
            self.q_hist.clear()   # those were in the frame as it was
            rospy.loginfo("[map-frame] %s — heading taken again: Point-LIO had turned %+.1f° that the gyro had not%s",
                          "out of the lift car" if lv["car"] else "the new Point-LIO has settled",
                          -math.degrees(angle),
                          ", the gyro itself %+.1f° by the car's walls" % math.degrees(ahead) if ahead else "")
            if not lv["car"]:
                # Started in mid-walk, Point-LIO takes half a second of the accelerometer for
                # straight down, and its map lay 2.5° and 3.6° off: left so, the height was 0.4–0.75 m
                # out 15 m on. About where the device is, not where it was tied: at the first
                # of it the height was right (turned about the tie, 0.6 m under the floor).
                self._level(raw_xyz)
                return self._joined(lv, raw_xyz)
            self._level(lv["tied"])
            self.steps.clear()   # the frame was not level until now: no height for path in it (_on_one_floor)
            floors = ([self.arriving] if self.arriving else []) + self.beside
            if getattr(self, "log", None) and self.imu_t is not None:
                here = move_point(self.T, *raw_xyz)
                self.log.row("arrive1", self.imu_t, self.frame, self.inst, *here, len(floors), len(lv["clouds"]))
                if self.open_height.risk and LOOP_GUARD in ("watch", "true"):
                    old = distant_floor(self.floors, here[2])
                    if old is not None:
                        plan = Floor(old.level)
                        plan.band = old.band.copy()
                        plan.top = old.top.copy()
                        self.distant = (self.fusion, self.log, plan, self.imu_t, [])
            if floors and lv["clouds"]:
                self._back_on_floor(floors, np.concatenate(lv["clouds"][-FLOOR_CLOUDS:]), raw_xyz,
                                    lv.get("shift", FLOOR_SHIFT_M), getattr(self, "shaft", None))
            self.shaft = None
            self.arriving, self.beside = None, []
            if ALONG_WALLS and self.refit is None and self._walls_run() is not None:
                # No floor drawn before to lay the frame on: turned to the way the walls run (_along_walls).
                self.refit = {"clouds": [], "along": move_point(self.T, *raw_xyz)}
        elif now - lv["mono"] > EXIT_GIVE_UP_S:
            self.leaving = None
            self.arriving, self.beside = None, []
            rospy.loginfo("[map-frame] still in a small room %.0f s after %s — heading left as it is",
                          EXIT_GIVE_UP_S, "the ride" if lv["car"] else "Point-LIO came back")
            if not lv["car"]:
                self._level(raw_xyz)
                return self._joined(lv, raw_xyz)   # as tied: its walls would fit anywhere
            self._level(lv["tied"])

    def _up_in_map(self, *window, centered=False):
        """Which way is up in the map frame as it now is: (along x, along y,
        degrees off the frame's own up, when it was read), or None."""
        got = self.up.slope(*window, centered=centered) if self.up else None
        if got is None:
            return None
        # Both inputs are immutable tuples. A tilt changes the rotation even
        # when Plumb returns the same slope; translation never affects gravity.
        q = self.T[0]
        previous = self._up_projection
        if previous is not None and previous[0] is got and previous[1] is q:
            return previous[2]
        x, y, z = q_rotate(q, got[0], got[1], 1.0)
        # A sideways or inverted tie has no usable upward slope. In
        # particular, a negative z must not bypass the positive tilt limit.
        if not (z > 1e-9 and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return None
        result = (x / z, y / z, math.degrees(math.atan2(math.hypot(x, y), z)), got[2])
        self._up_projection = got, q, result
        return result

    def _tilt(self, slope, pivot):
        """Tilt the frame about pivot (map frame) so that what lies along x and y rises by slope."""
        tilt = _tilt_rotation(slope) or IDENTITY[0]
        # No yaw or shift: the translation p + R(-p) keeps the pivot fixed.
        x, y, z = pivot
        dx, dy, dz = q_rotate(tilt, -x, -y, -z)
        move = (tilt, (x + dx, y + dy, z + dz))
        self.T = (q_mul(tilt, self.T[0]), move_point(move, *self.T[1]))
        self.leaned[0] += slope[0]
        self.leaned[1] += slope[1]

    def _level(self, raw_xyz):
        """Tilt the frame until gravity is straight down in it, about raw_xyz
        (the instance's own frame): where it was tied. A new instance is tied
        to the last pose of the old one and gets that pose's tilt with it;
        this is before any cloud of it has gone out, so the whole of what was
        read is taken out at once.

        About where it was tied, because that is where the height is known,
        and the tilt has been there ever since: tied 3.0° off, the device had
        lost 0.3 m of height in the 9 m it walked from the car, and tilting
        about where it had got to left it that much too low for good.
        """
        up = self._up_in_map()
        if up is None:
            rospy.loginfo("[map-frame] too little from the accelerometer to level the map by — tilt left as it is")
            return
        if up[2] > LEVEL_MAX_DEG:
            rospy.logwarn("[map-frame] the accelerometer has the map %.1f° off level, which is not believed — "
                          "tilt left as it is", up[2])
            return
        self._tilt(up[:2], move_point(self.T, *raw_xyz))
        self.leaned[2:] = self.leaned[:2]
        rospy.loginfo("[map-frame] levelled by the accelerometer: the map lay %.1f° off (a level floor "
                      "rose %+.3f, %+.3f m/m in it)", up[2], -up[0], -up[1])

    def _begun(self):
        """A map was begun NEW_LEVEL_S ago: level its frame by the accelerometer
        if it lies off level, about where it began. Returns the scans kept
        back since as map points (n, 3), or None.

        A Point-LIO started with the device lying still has its map level to
        a degree or so. The board switched on in a wearer's hand out of
        doors, he walking, it lay 2.0–2.7° off from the first second to the
        lift 150 m on. (lio_imu.py keeps a "down" for a Point-LIO started in
        mid-walk, but has none yet when it has itself only just started:
        Down.sure.) An instance that comes up later is levelled once it has
        settled (_leave_car, _joined); the one a map begins with is not. That
        day it was one tied on 7 s before "asked to start again", which
        dropped the levelling it had coming.

        About where it began: that is the map's origin, and the tilt has been
        there since. Not under NEW_LEVEL_DEG, which a still start is within
        and the reading on a walker is good to. What was drawn before this is
        drawn tilted, so on a wearer the scans are kept back until now
        (on_cloud); the track of those seconds stays as it went out.

        Off unless asked for (MAP_LEVEL_NEW=true). It does what it says: on
        that walk replayed, 2.7° were taken out 10 s in. But the height at
        the lift, 67 m from the start, was no nearer for it. Two Point-LIOs
        had that walk, the one in the field and the one of the replay, their
        maps leaning different ways:

                                                 field    replay
            as Point-LIO had it                  −1.2 m   −0.0 m
            levelled here, once, 10 s in         −2.1 m   −1.8 m
            the same by what was read 60 s in    −0.6 m   −0.4 m
            along the plumb line, all the way    −0.7 m   −0.8 m
            one lean fitted to all 90 s          −1.2 m   −1.1 m

        The ground there looks level, the wearer says: no steps, no ramp. A
        fall of 1 in 100, which is what the last two rows come to, is not
        seen on foot, so that does not tell 0 m from −1 m; what was levelled
        once is the furthest out by either. One reading of 8 s on a
        walker is good to 0.4° or so, which is 0.5 m at that distance, and
        what was read went on changing by 1.2° on the way, the same in both
        maps: levelled by the first of it, both came out lowest of all. (An
        offset fixed in the device would do that as it turns, and one of 0.4°
        fits this walk, but none fits the other walks recorded: 0.2–0.7°,
        every way round.)
        """
        fr, self.fresh = self.fresh, None
        up = self._up_in_map()
        if up is not None and up[2] >= NEW_LEVEL_DEG:
            rospy.logwarn("[map-frame] the map was begun %.1f° off level, as Point-LIO is when started on a "
                          "wearer walking — levelled about where it began", up[2])
            self._level(fr["at"])
        if not fr["clouds"]:
            return None
        xyz = thin(np.concatenate(fr["clouds"]))
        return xyz @ np.asarray(q_matrix(self.T[0]), np.float32).T + np.asarray(self.T[1], np.float32)

    def _can_defer_level(self):
        # Only continuous mapping. Never replay samples into a new tie or lift.
        return (KEEP_LEVEL and self.ride_z0 is None and not self.leaving and not self.fresh
                and not self.bridge and not self.smoke and not self.lost)

    def _maybe_keep_level(self, stamp):
        due = self.up.level_due
        if due is not None and stamp < due:
            return
        if not self.up.has_level_window():
            self.up.level_due = None
            self.up.first_level = True
            return
        # Follow the sensor clock, not the arrival of each slightly late pose.
        # Never replay missed ticks or build up a large tilt while held.
        tick = due if due is not None and stamp - due < LEVEL_EVERY_S else stamp
        self.up.level_due = tick + LEVEL_EVERY_S
        elapsed = min(stamp - self.level_t, 2 * LEVEL_EVERY_S)
        self.level_t = stamp
        self._keep_level(LEVEL_STEP_DEG if self.up.first_level else LEVEL_RATE_DEG_S * elapsed)

    def _keep_level(self, max_step_deg=LEVEL_STEP_DEG):
        """Point-LIO's map leans as it goes; tilt the frame on by as much, so
        that what is drawn from here on is level and the height is counted
        along the real vertical.

        What was read is the lean of some seconds ago, the middle of the time
        it was averaged over, so the frame is tilted about where the device
        was then: the height of the steps taken since is put right with it.
        What has been drawn already stays where it is.

        On the poses of four recorded walks: round the outside of a building
        the height came back to the lobby 0.07 m out instead of 1.0 m (0.5 m,
        tilting about where the device is now instead). Indoors, where
        Point-LIO's map holds, a spot passed again is as near its old height
        as without this (0.02–0.07 m), and the height along a level floor
        spreads less (0.27 → 0.10 m after two floors of stairs). What the
        accelerometer reads swings by half a degree from one quarter of a
        minute to the next, and the height walks off with it, some 0.1 m in a
        minute: read over 7 s, a spot passed again was up to 0.16 m out;
        over 30 s the height spread more again, outdoors and after a lift.

        In the field, once: 200 m round the outside of the building and back
        into the lobby. Point-LIO's own height came back 0.02 m out that time;
        with this it was 0.45 m out, 2 mm for every metre walked, which is
        0.1° of the reading. Not an offset of the accelerometer that could be
        taken out: fitted on the level floor walked before, it had the other
        sign. So this helps when Point-LIO's map does not close and hurts when
        it does.

        Indoors over four floors (two lifts, one flight of stairs, 480 m) it
        did not close: each Point-LIO leaned 2–4° along the first corridor it
        mapped, by the accelerometer standing still as much as by the
        ceilings, which came out as planes sloping that much. One level
        corridor of 55 m lost 1.5 m, and the walk was 1.9 m low back on the
        floor it began on. The same recording replayed with this: the
        corridors' ceilings within 0.1–0.2 m along each floor instead of
        0.4–1.7 m, and 0.39 m low at the end, of which most is the first
        ride's own (37.07 m for what was 36.69 m the walk before). With a
        Point-LIO that leaned as much as the one in the field (3.2–4.5°), and
        Point-LIO is not the same twice: replayed without this it leaned 2°
        there, that corridor's ceiling came out within 0.6 m, and the end
        0.49 m low. So config/common.env turns it on.

        The same floors walked with it on: the corridors' ceilings within
        0.15–0.2 m, and back in the room the walk began in 0.08 m high.

        Also while scans are held back to be fitted to a floor drawn before
        (self.refit), 10 s or more out of every lift: a Point-LIO fresh from
        the car leans fastest just then. On that walk the frame was left as
        it was for the 16 s it took to fit the floor the walk began on,
        Point-LIO leaned from 1.2° to 2.4° in them, and the height sank
        0.37 m in the 20 m walked from the car. Replayed, 0.19 m in 10 s; with
        the frame tilted on through them 0.07 m, and the floor fitted as
        before (80 % and 91 % of the walls for 80 % and 92 %). The scans held
        are each in the frame as it was when they came, as those sent
        straight on are. What is read is 16 s' worth, so a lean that young is
        followed part of the way only.
        """
        up = self._up_in_map(LEVEL_WINDOW_S, LEVEL_MIN_S, centered=True)
        if up is None or up[2] > LEVEL_MAX_DEG:
            return
        self.up.first_level = False
        # Several ticks may share a fully corrected IMU row. Preserve the
        # transform object too: background cloud work checks its identity.
        if up[2] < 1e-7:
            return
        most = math.tan(math.radians(max_step_deg))
        k = min(1.0, most / math.hypot(up[0], up[1]))
        self._tilt((up[0] * k, up[1] * k), move_point(self.T, *self.up.where(up[3])[1:]))
        said = math.degrees(math.atan(math.hypot(self.leaned[0] - self.leaned[2], self.leaned[1] - self.leaned[3])))
        if said >= 1.0 and rospy is not None:
            self.leaned[2:] = self.leaned[:2]
            rospy.loginfo("[map-frame] kept level by the accelerometer: Point-LIO's map has leaned another %.1f° "
                          "(%.1f° since the start)", said,
                          math.degrees(math.atan(math.hypot(self.leaned[0], self.leaned[1]))))

    def _back_on_floor(self, floors, xyz, raw_xyz, shift_m=FLOOR_SHIFT_M, shaft=None):
        """A lift has brought the device to a floor it mapped before: lay the
        new instance's frame on that map. floors: the one at this height, and
        those it may be instead (_which_floor), nearest first.

        Dead reckoning through two rides and another floor came back 0.6 m and
        3° out, which draws every wall twice. xyz are the new instance's
        points of the last few seconds, in its own frame. What is in view
        beside a lift places the map to 0.1 m but turns it only to 2° or so,
        so the scans of the next ten seconds are fitted again (_fit_again).
        """
        q, t = self.T
        xyz = xyz @ np.asarray(q_matrix(q), np.float32).T + np.asarray(t, np.float32)
        here = move_point(self.T, *raw_xyz)
        for floor in floors:
            floor.tried = self.inst   # here and in _fit_again, and no more (_drawn_before)
        self._lift_fit(floors, xyz, here, shift_m, shaft=shaft)

    def _lift_fit(self, floors, xyz, here, shift_m, again=None, header=None, shaft=None):
        """Two searches after a lift. The first aligns the lobby; the second
        uses the next ten seconds. Keep odometry, IMU and visibility live
        during both FFT searches. Only the commit touches the live map."""
        job = self.refit = {"matching": True, "clouds": []}
        record = getattr(self, "log", None) and self.imu_t is not None
        first = again is None
        broad = first or "floors" in again
        if not first:
            shaft = again.get("shaft")
        reports = [] if record else None
        comparison = None

        def search(plans):
            nonlocal comparison
            if shaft:
                plan = plans[0]  # exactly one candidate, checked at arrival
                if not first:
                    comparison = shaft_fit(plan.band, xyz, here, shaft, again["previous"])
                    return plan, comparison[1] if comparison[0] == "confirmed" else None
                check = LoopCheck()
                walls = xyz[(xyz[:, 2] > here[2]+.2) & (xyz[:, 2] < here[2]+1.5), :2].astype(np.float64)
                found = self._measure_floor(plan, walls, here, (FLOOR_TURN_DEG, FLOOR_WIDE_DEG, .5),
                                            shift_m, "lift", reports, check=check)
                # A clipped solution on the first view must not drag the
                # second one towards it. Verify both in the original frame.
                if check.status == "boundary" and check.rival > check.score + LoopCheck.MARGIN:
                    comparison = shaft_fit(plan.band, xyz, here, shaft)
                    return plan, None
                return plan, found
            if broad:
                return self._which_floor(plans, xyz, here, shift_m, reports)
            walls = xyz[(xyz[:, 2] > here[2]+0.2) & (xyz[:, 2] < here[2]+1.5), :2].astype(np.float64)
            turns = (REFIT_TURN_DEG, REFIT_WIDE_DEG, 0.25)
            return plans[0], self._measure_floor(plans[0], walls, here, turns, shift_m, "refit", reports)

        def commit(floor, found, correction=None, wall_direction=None):
            if reports and self.log:
                for report in reports:
                    self.log.row("loop1", self.imu_t, self.frame, self.inst, *report)
            if comparison:
                status, candidate, stats = comparison
                if self.log:
                    self.log.row("shaft1", self.imu_t, self.frame, self.inst, status, *shaft[0], *shaft[1],
                                 *here, math.degrees(candidate[0]), *candidate[1:], *stats)
                if status == "confirmed":
                    correction = ((0., 0., 0.), "independent horizontal views only")
            move = None
            if found is not None:
                move = self._lay_on(floor, xyz, here, None, shift_m, not first, found=found,
                                    correction=correction)
                if not first and broad and move is None and ALONG_WALLS:
                    if self.in_thread:
                        move = self._apply_wall_run(again["pivot"], wall_direction)
                    else:
                        move = self._along_walls(again["pivot"], xyz, here)
            pending = job["clouds"]
            if first:
                if move is not None and pending:
                    R = np.asarray(q_matrix(move[0]), np.float32).T
                    d = np.asarray(move[1], np.float32)
                    pending = [scan @ R + d for scan in pending]
                self.refit = {"floor": floor, "clouds": pending, "pivot": here}
                if comparison:
                    self.refit.update(shaft=shaft, previous=(here, comparison[1]) if comparison[0] == "pending" else None,
                                      owner=self.fusion, observed=self.imu_t)
                if move is None:
                    self.refit["floors"] = floors
            else:
                self.refit = None
            return move

        def cloud(move):
            pts = np.concatenate([xyz] + job["clouds"]) if job["clouds"] else xyz
            if move is not None:
                pts = pts @ np.asarray(q_matrix(move[0]), np.float32).T + np.asarray(move[1], np.float32)
            return xyz_cloud(header, thin(pts))

        if not self.in_thread:
            move = commit(*search(floors))
            return None if first else cloud(move)

        # Only immutable geometry goes to the worker. An old job must
        # never change a new map, another ride, or a restarted sensor epoch.
        frame, inst, fusion, transform = self.frame, self.inst, self.fusion, self.T
        plans = []
        for floor in floors:
            plan = Floor(floor.level)
            plan.cells = floor.cells.copy()
            plan.top = floor.top.copy()
            if shaft:
                plan.band = floor.band.copy()
            plans.append(plan)
        started = time.monotonic()

        def current():
            return (self.frame == frame and self.inst == inst and self.fusion is fusion
                    and not (self.bridge or self.lost or self.smoke or self.leaving)
                    and self.ride_z0 is None)

        def run():
            try:
                plan, found = search(plans)
                correction = wall_direction = None
                if found is not None and not comparison:
                    if found[3] >= FLOOR_FIT:
                        correction = self._floor_correction(plan, xyz, here, found, not first, True)
                    elif not first and broad and ALONG_WALLS:
                        wall_direction = wall_run(at_lidar_height(xyz, here[2]), here[:2])
                with self.lock:
                    if self.refit is not job:
                        return
                    now = time.monotonic()
                    elapsed = now - started
                    reason = ("epoch" if not current() else "transform" if self.T is not transform else
                              "tunnel" if self.tunnel.inside else "timeout" if elapsed > LIFT_FIT_MAX_S else
                              "blind" if self.sight.blind else None)
                    if not reason:
                        quality = decide(self._evidence(now, "clear"))
                        if quality.level == "lost":
                            reason = quality.reason
                    if reason:
                        self.refit = None
                        if self.log and self.imu_t is not None:
                            self.log.row("fit_skip1", self.imu_t, frame, inst, "lift" if first else "refit",
                                         elapsed, reason)
                        rospy.logwarn("[map-frame] discarded outdated lift fit (%.2f s)", elapsed)
                        return
                    if self.log and self.imu_t is not None:
                        self.log.row("fit1", self.imu_t, frame, inst, "lift" if first else "refit",
                                     elapsed, len(job["clouds"]))
                    move = commit(floors[plans.index(plan)], found, correction, wall_direction)
                if not first:
                    msg = cloud(move)
                    with self.lock:
                        if current():
                            self.pub_cloud.publish(msg)
            except Exception as exc:
                with self.lock:
                    if self.refit is job:
                        self.refit = None
                rospy.logwarn("[map-frame] lift floor search failed: %r", exc)

        job["worker"] = threading.Thread(target=run, name="lift-fit", daemon=True)
        job["worker"].start()

    def _floor_match(self, floor, walls, here, turns, shift_m, source, threshold=FLOOR_FIT):
        """None means a plausible but unsafe loop. Do not skip straight
        to a different storey: wait for more of the floor to come into view."""
        record = getattr(self, "log", None) and self.imu_t is not None
        reports = [] if record else None
        found = self._measure_floor(floor, walls, here, turns, shift_m, source, reports, threshold)
        self.raw_mono = time.monotonic()  # callbacks waited while fitting
        for report in reports or ():
            self.log.row("loop1", self.imu_t, self.frame, self.inst, *report)
        return found

    @staticmethod
    def _measure_floor(floor, walls, here, turns, shift_m, source, reports, threshold=FLOOR_FIT, check=None):
        turn_deg, wide_deg, step_deg = turns
        if check is None and (LOOP_GUARD == "true" or (LOOP_GUARD == "watch" and reports is not None)):
            check = LoopCheck()
        found = find_floor(floor.cells, walls, here[:2], turn_deg, shift_m, step_deg, wide_deg,
                           check=check, min_fit=threshold)
        if check is None:
            return found
        yaw, dx, dy, fit = found
        status = check.status if fit >= threshold else "no_fit"
        if reports is not None and LOOP_GUARD != "false":
            reports.append((source, LOOP_GUARD, status, floor.level, *here, math.degrees(yaw), dx, dy, fit,
                            check.cells, check.score, check.rival))
        if LOOP_GUARD == "true" and status not in ("unique", "no_fit"):
            rospy.logwarn("[map-frame] %s loop deferred: %s, support %.2f vs %.2f",
                          source, status, check.score, check.rival)
            return None
        return found

    def _which_floor(self, floors, xyz, here, shift_m, reports):
        """Of floors, nearest in height first, the first whose walls are the
        ones seen: (it, where find_floor has them). Failing one, the first.
        A vetoed placement returns (floor, None), not an unseen floor.

        The height a ride ends at is where it began, and that is Point-LIO's:
        156 m walked out of doors between two rides, it stood 1.8 m lower by
        the lift it had come down in. The ride back up, right to 0.1 m, came
        out 1.9 m under the floor the walk began on and 0.2 m from a landing
        of the stairs taken down from it. The lobby did not fit the
        stairwell (4%), nothing else was tried, and the floor was drawn again
        2 m down and 12° round. Its walls were there to be found.

        They do not tell two storeys built alike apart. Those are a storey's
        height apart, and of two the nearer is tried first: right while the
        height is less than half a storey out. Near the midpoint, defer
        if the same placement fits both.
        """
        walls = xyz[(xyz[:, 2] > here[2] + 0.2) & (xyz[:, 2] < here[2] + 1.5), :2].astype(np.float64)
        first = window = None
        for floor in floors:
            if first is not None:
                if window is None:
                    window = WallWindow(walls, here[:2], FLOOR_WIDE_DEG)
                if window.coverage(floor.cells, shift_m) < FLOOR_FIT:
                    continue
            found = self._measure_floor(floor, walls, here, (FLOOR_TURN_DEG, FLOOR_WIDE_DEG, 0.5),
                                        shift_m, "lift", reports)
            if found is None:
                return floor, None
            if found[3] >= FLOOR_FIT:
                if ambiguous_floor(floors, floor, walls, here, found):
                    rospy.logwarn("[map-frame] two storeys fit at similar heights — no lift loop yet")
                    return floor, (0., 0., 0., 0.)
                if first is not None:
                    rospy.logwarn("[map-frame] the walls here are those of a floor mapped %+.2f m from this height, "
                                  "not of the one nearest (%d%%)", floor.level - here[2], 100 * first[1][3])
                return floor, found
            if first is None:
                first = (floor, found)
        return first

    def _joined(self, lv, raw_xyz):
        """A Point-LIO restarted where the wearer happened to be has settled:
        lay its frame on the map drawn before, and return what it has seen
        since as map points (n, 3), or None.

        The frame was tied to where the held pose had been walked on to
        (_hold), which is a metre or two from where the device was. Where
        what is seen does not fit, the next ten seconds' scans are tried as
        well (_fit_again); where nothing was drawn before, or those do not
        fit either, the frame stays as tied.

        Replayed, Point-LIO killed in mid-walk at 1.2 m/s and back 3.6 s
        later, the pose left standing meanwhile and the walls looked for 7 m
        off: once put right by 4.05 m, to within 0.2 m of the same walk with
        nothing killed; once not fitted (54%); twice put 4 m the wrong way.
        Hence the walking on, and JOIN_SHIFT_M.
        """
        floor, self.arriving = self.arriving, None
        if floor is not None:
            floor.tried = self.inst   # here and in _fit_again, and no more (_drawn_before)
        if not lv["clouds"]:
            return None
        xyz = thin(np.concatenate(lv["clouds"]))   # every callback waits while this is fitted
        xyz = xyz @ np.asarray(q_matrix(self.T[0]), np.float32).T + np.asarray(self.T[1], np.float32)
        if floor is None:
            rospy.logwarn("[map-frame] nothing drawn here before that the new Point-LIO's map could be laid on — "
                          "left where the device was taken to be")
            return xyz
        here = move_point(self.T, *raw_xyz)
        T = self._lay_on(floor, xyz, here, (FLOOR_TURN_DEG, FLOOR_WIDE_DEG, 0.5), JOIN_SHIFT_M, True, level=False)
        if T is None:
            # Kept back with the scans to come: drawn where they are now, they would be
            # what those fit best, and the walls would stay double.
            self.refit = {"floor": floor, "clouds": [], "join": JOIN_SHIFT_M, "before": xyz}
            return None
        return xyz @ np.asarray(q_matrix(T[0]), np.float32).T + np.asarray(T[1], np.float32)

    def _fit_again(self, header):
        """Returns the scans held back since _back_on_floor as one cloud, in the frame as it now is."""
        rf, self.refit = self.refit, None
        xyz = np.concatenate(rf["clouds"])
        here = (self.last["x"], self.last["y"], self.last["z"])
        if rf.get("join"):
            # Not fitted yet (_joined): as far and as wide as the first time.
            T = self._lay_on(rf["floor"], xyz, here, (FLOOR_TURN_DEG, FLOOR_WIDE_DEG, 0.5), rf["join"], True, level=False)
        elif "pivot" in rf:
            if "shaft" in rf and (rf["previous"] is None or rf["owner"] is not self.fusion
                                  or self.imu_t is None or not 4 <= self.imu_t-rf["observed"] <= 14):
                return xyz_cloud(header, thin(xyz))
            return self._lift_fit(rf.get("floors") or [rf["floor"]], xyz, here, REFIT_SHIFT_M, rf, header)
        elif rf.get("walked"):
            T = self._walked_back(rf, xyz, here)
        elif "along" in rf:
            T = self._along_walls(rf["along"], xyz, here)
        else:
            T = self._lay_on(rf["floor"], xyz, here, (REFIT_TURN_DEG, REFIT_WIDE_DEG, 0.25), REFIT_SHIFT_M, True)
        if "before" in rf:
            xyz = np.concatenate([rf["before"], xyz])   # goes where the rest goes, and had no say in where
        if T is not None:
            xyz = xyz @ np.asarray(q_matrix(T[0]), np.float32).T + np.asarray(T[1], np.float32)
        xyz = thin(xyz)
        if rf.get("walked"):
            self._drawn_again(rf, T, xyz, here[2])
        elif "along" in rf:
            # A floor not drawn before: what is by its lift.
            self._floor_at(here[2]).add(xyz, here[2], self.inst, here[:2])
        return xyz_cloud(header, xyz)

    def _walls_seen(self, xyz, z):
        """A scan sent on as it came, map frame, the device at height z and
        not in a car: every RUN_CLOUDS / 2 of them (every other scan is
        looked at, so 5 s), which way the walls in them run is read
        (wall_run) and, clear enough, kept (self.runs). Not within RUN_STEP_M
        of the last one kept."""
        self.walls.append(at_lidar_height(xyz, z))
        if len(self.walls) < RUN_CLOUDS // 2:
            return
        heap, self.walls = self.walls, []
        here = (self.last["x"], self.last["y"], z)
        if self.run_at is not None and math.dist(here, self.run_at) < RUN_STEP_M:
            return
        got = wall_run(np.concatenate(heap), here)
        if got is not None and got[1] >= RUN_SHARP and got[2] >= RUN_NEXT:
            self.runs = self.runs[1 - RUN_LAST:] + [got[0]]
            self.run_at = here

    def _walls_run(self):
        """Which way the walls last drawn run in the map, rad in [0, π/2): the
        median of the last RUN_LAST readings (_walls_seen), or None with
        fewer than RUN_SEEN of them."""
        runs = self.runs[-RUN_LAST:]
        if len(runs) < RUN_SEEN:
            return None
        return (runs[0] + float(np.median([(r - runs[0] + math.pi / 4) % (math.pi / 2) - math.pi / 4
                                           for r in runs]))) % (math.pi / 2)

    def _along_walls(self, pivot, xyz, here):
        """Out of a lift on a floor not drawn before: turn the frame so that
        this floor's walls run the way the walls last drawn before the ride
        do, about pivot (map frame), where the heading was taken again. xyz:
        the scans held since, map frame; here: where the device is. Returns
        the move, or None.

        The floors of a building stand on one another, their walls the same
        way round, and the heading a ride is given does not keep that: it is
        the gyro's from the last pose before the car to 8 s out of it, and
        what the gyro runs off meanwhile is put right only as far as the
        car's walls show it (CarWalls). On a walk of 410 m (down by one lift
        in three legs, along the floor to another, down, back along the
        ground floor to the first, up, and two floors of stairs to where it
        began) they showed nothing: a car lined with polished steel sent back
        3200 of a scan's 20000 points, most of them off its ceiling 0.7 m
        over the lidar. The walls of the four floors, which run one way in
        the building, ran 2.6°, 4.9° and 7.7° round from the first floor's
        in the map, every ride another 2–3° the same way, and back on the
        first floor 8.1°: the device was shown 3.3 m from where it lay, and
        its walls were looked for 2.5 m and 6° round (REFIT_SHIFT_M), five
        times for nothing and the sixth to a fit that was not the one (80%,
        1.2 m and 2° short).

        Which way the walls run is read from the scans as they are drawn
        (_walls_seen), and the last RUN_LAST readings before the ride say how
        this floor's should (_walls_run): the 20 m or more walked up to the
        lift. Not all there have been: a Point-LIO's map bends in its first
        minute, on two walks by 1.7° and 2.8° between the room it was begun
        in and the corridor outside, and with half of the readings made
        before the bend the floor below was turned 1.4° from the corridor
        the lift stands in. This floor's are read from the first RUN_CLOUDS
        scans after the heading was taken, held back as they are for a floor
        mapped before (on_cloud, _fit_again), so that nothing is drawn
        twice. Not from those before it: there Point-LIO's own heading is
        still settling.

        It is not always done settling by then, and that is left as it is.
        One recorded floor was replayed five times: 20 s after the heading
        was taken, as the wearer turned out of the lift lobby into the
        corridor, the new Point-LIO's map bent, and the 55 m of corridor lay
        1.2° from the lobby, twice one way and three times the other. The
        lobby is what is turned here, so the corridor is that far out. Going
        by the next readings as well was tried and taken out: in two of
        those replays two readings in a row, 1.3° and 1.7° off, had the
        frame turned by as much, and within the second Point-LIO's map bent
        2.3° the other way, the corridor now 2.4° out.

        About where the heading was taken, as that was turned (_leave_car):
        the place there is dead reckoning's, and stays. Not further than
        RUN_MAX_DEG: a floor mapped before has been found 7° round after
        one ride, and more is another building, or a wing built askew. Where a
        floor drawn before is there to lay the frame on, that is done
        instead (_back_on_floor), and the walls say more than which way
        they run; where none of those at this height fits, this is done after
        all (_fit_again).
        """
        got = wall_run(at_lidar_height(xyz, here[2]), here[:2])
        self.raw_mono = time.monotonic()   # that Point-LIO was not heard meanwhile is this node's doing (tick)
        return self._apply_wall_run(pivot, got)

    def _apply_wall_run(self, pivot, got):
        want = self._walls_run()
        if want is None or got is None or got[1] < RUN_SHARP or got[2] < RUN_NEXT:
            rospy.loginfo("[map-frame] which way the walls run on this floor is not clear enough to turn the map "
                          "by (%s) — heading left as the ride gave it",
                          "too little seen" if got is None else "no walls drawn before to go by" if want is None
                          else "%.1f and %.1f times better than any other way" % got[1:])
            return None
        angle = (want - got[0] + math.pi / 4) % (math.pi / 2) - math.pi / 4
        if abs(angle) > math.radians(RUN_MAX_DEG):
            rospy.logwarn("[map-frame] the walls of this floor run %+.1f° from those drawn before, which is not "
                          "believed of the heading a ride was given — left as it is", -math.degrees(angle))
            return None
        move = shift_frame(IDENTITY, angle, pivot, (0.0, 0.0, 0.0))
        self.T = (q_mul(move[0], self.T[0]), move_point(move, *self.T[1]))
        self.q_hist.clear()   # those were in the frame as it was (_orientation_for_ride)
        self.steps.clear()
        self.walls = []
        rospy.logwarn("[map-frame] the walls of this floor ran %+.1f° from those last drawn before the ride — "
                      "the map is turned to them, about where the heading was taken out of the car",
                      -math.degrees(angle))
        return move

    def _drawn_before(self, z):
        """The floors within ARRIVE_M of height z that an earlier Point-LIO
        drew and the one now running has neither drawn on nor been laid on,
        nearest first. Not the landings of the stairs (WALKED_SEEN).

        While there are any, the scans are held back and the frame is fitted
        to what was drawn (on_cloud, _fit_again, _walked_back), as after a
        lift. A lift's stop at a floor mapped before lays the map back on it
        (_back_on_floor); the stairs did not. Down by lift, up two rides to
        another floor and from there up the stairs to the floor the walk
        began on, the map had turned 2° on the way, and the rooms walked
        through again were drawn again, 2° round.

        Not a floor the running Point-LIO has drawn on: it fits its scans to
        its own map of that, and is where it was. And by more than the
        height (FLOOR_SAME_M): that is Point-LIO's, and up 7.8 m of stairs it
        made 6.9. The floor at the top was 1.2 m off, a landing nearer.
        """
        return sorted((f for f in self.floors if f.inst != self.inst and f.tried != self.inst
                       and f.seen >= WALKED_SEEN and f.cells and abs(f.level - z) < ARRIVE_M),
                      key=lambda f: abs(f.level - z))

    def _walked_back(self, rf, xyz, here):
        """Fit the scans held since the device came by a floor drawn before
        (_drawn_before) to its walls. Returns the move, or None.

        The height stays the one held unless the ceiling says otherwise: the
        device may be on the stairs yet, or on its way past."""
        rf["near"] = near = self._drawn_before(here[2])
        if self.tunnel.inside:
            return None   # its walls fit anywhere along it (_lay_on)
        walls = xyz[(xyz[:, 2] > here[2] + 0.2) & (xyz[:, 2] < here[2] + 1.5), :2].astype(np.float64)
        window = WallWindow(walls, here[:2], REFIT_WIDE_DEG)
        for floor in near:
            if window.coverage(floor.cells, REFIT_SHIFT_M) < FLOOR_FIT:
                continue   # not where its walls are, whatever is done with them
            found = self._floor_match(floor, walls, here, (REFIT_TURN_DEG, REFIT_WIDE_DEG, 0.25),
                                      REFIT_SHIFT_M, "stairs", WALKED_FIT)
            if found is None:
                return None
            yaw, dx, dy, fit = found
            # As far as was looked is no fit: the best may lie further, and what fits there is something else.
            most = REFIT_SHIFT_M - CELL / 2
            if fit < WALKED_FIT or max(abs(dx), abs(dy)) > most or abs(math.degrees(yaw)) > REFIT_WIDE_DEG - 0.01:
                rospy.loginfo("[map-frame] by a floor drawn before, but what is seen does not fit it well enough "
                              "to go by (%d%%, %+.1f, %+.1f m off and %+.1f° round)", 100 * fit, dx, dy,
                              math.degrees(yaw))
                continue
            if ambiguous_floor(near, floor, walls, here, found):
                rospy.logwarn("[map-frame] two storeys fit at similar heights — no stair loop yet")
                return None
            return self._lay_on(floor, xyz, here, None, REFIT_SHIFT_M, True, level=False, found=found)
        return None

    def _drawn_again(self, rf, T, xyz, z):
        """After _walked_back: xyz (map frame, thinned) are the scans it was
        tried with, T the move if they fitted. Not fitted, they are tried
        again with the next ones, and kept out of the floors' walls until
        then: drawn in, they would be what the next fit best."""
        near = rf["near"]
        if T is None and near and rf["walked"] > 1:
            self.refit = {"clouds": [], "walked": rf["walked"] - 1, "seen": rf["seen"] + [(xyz, z)]}
            return
        if near:
            if T is None:
                rospy.loginfo("[map-frame] what is seen here does not fit the floor drawn before — "
                              "left as dead reckoning has it")
            for floor in near:
                floor.tried = self.inst   # laid on one, the frame is on them all
        up = move_point(T, self.last["x"], self.last["y"], z)[2] - z if T is not None else 0.0
        for old, old_z in rf["seen"] + [(xyz, z)]:
            if T is not None and old is not xyz:
                old = old @ np.asarray(q_matrix(T[0]), np.float32).T + np.asarray(T[1], np.float32)
            self._floor_at(old_z + up).add(old, old_z + up, self.inst)

    @staticmethod
    def _floor_correction(floor, xyz, here, found, slope, level):
        """Pure geometry: the expensive ceiling sort and slope fit can run off lock."""
        yaw, dx, dy, _ = found
        fitted = shift_frame(IDENTITY, yaw, here, (dx, dy, 0.0))
        moved = xyz @ np.asarray(q_matrix(fitted[0]), np.float32).T + np.asarray(fitted[1], np.float32)
        up = floor.height_off(moved, here[2], slope)
        by = "the ceiling"
        # Compare the correction at the aligned device, not at the map
        # origin: on a 3% slope those differ by 2.4 m after 80 m.
        dz = None if up is None else up[0] + up[1] * (here[0] + dx) + up[2] * (here[1] + dy)
        # Further than 1.5 m it is some other ceiling, unless that is how far the floor itself is (_which_floor).
        if dz is None or (abs(dz) > 1.5 and (not level or abs(dz - (floor.level - here[2])) > 0.5)):
            up, by = (floor.level - here[2], 0.0, 0.0), "the height it was walked at before"
            if not level:
                up, by = (0.0, 0.0, 0.0), "nothing: too little ceiling in view"
        return up, by

    def _lay_on(self, floor, xyz, here, turns, shift_m, slope, level=True, found=None, correction=None):
        """Fit map-frame points xyz, seen from here, to floor and move the
        frame by what it takes. Returns that move as a transform, or None.
        turns: (degrees tried first, degrees tried at most, step). level: with
        too little ceiling to go by, take the height the floor was walked at
        (after a lift; without one the height held is the better, and a
        ceiling 1.5 m off is the next storey's). found: what find_floor has
        said already (_which_floor)."""
        if self.tunnel.inside:
            # Its walls fit as well anywhere along it: on the walk recorded in one, fitted 2.5 m along, as
            # far as was looked, three times of four.
            rospy.loginfo("[map-frame] in a tunnel the walls drawn before fit anywhere along it — the frame is left "
                          "as the steps have it")
            return None
        if found is None:
            walls = xyz[(xyz[:, 2] > here[2] + 0.2) & (xyz[:, 2] < here[2] + 1.5), :2].astype(np.float64)
            found = self._floor_match(floor, walls, here, turns, shift_m, "refit" if level else "restart")
            if found is None:
                return None
        yaw, dx, dy, fit = found
        if fit < FLOOR_FIT:
            rospy.loginfo("[map-frame] this floor was mapped before, but what is seen now does not fit "
                          "it (%d%%) — left as dead reckoning has it", 100 * fit)
            return None
        up, by = correction or self._floor_correction(floor, xyz, here, found, slope, level)
        # The plane is given at (0, 0); the tilt is made about the device.
        px, py = here[0] + dx, here[1] + dy
        move = shift_frame(IDENTITY, yaw, here, (dx, dy, up[0] + up[1] * px + up[2] * py), up[1:])
        self._forget_revisit()
        self.distant = None   # don't combine observations across a placement
        self.T = (q_mul(move[0], self.T[0]), move_point(move, *self.T[1]))
        self.q_hist.clear()   # those were in the frame as it was (_orientation_for_ride)
        self.steps.clear()    # and so were these: the frame went up or down, not the device (_on_one_floor)
        self.walls = []   # and these (_walls_seen); the walls drawn before say more than which way they run
        if level and self.landed is not None:
            # The landing this ride ended at was put down where dead reckoning had the device.
            self.landed[:] = move_point(move, *self.landed)
        rospy.logwarn("[map-frame] back on a floor mapped before — laid on it: moved %+.2f, %+.2f m, turned "
                      "%+.1f° (%d%% of the walls fit), height %+.2f m by %s, tilt %.1f°", dx, dy,
                      math.degrees(yaw), 100 * fit, up[0] + up[1] * px + up[2] * py, by,
                      math.degrees(math.atan(math.hypot(up[1], up[2]))))
        return move

    def _new_map(self, why):
        self._forget_revisit()
        self.gen += 1
        self.fusion = Fusion()
        self.wall_history = WallHistory()
        self.open_height = OpenHeight()
        self.open_revisit = self.reach_t = None
        self.distant = None
        self.band_budget = 80000
        self.car = CarWalls()
        self.T = IDENTITY
        self.ride_z0 = None
        self.late_step = 0.0
        self.bridge = None
        self.leaving = None
        self.smoke, self.smoke_run = None, self.smoke_run + 1
        self.floors, self.arriving, self.beside, self.refit = [], None, [], None
        self.walls, self.runs, self.run_at = [], [], None
        self.inst += 1
        self.landings, self.landed, self.stop = [], None, None
        self.boarding = self.shaft = None
        self.stairs = None
        self.fresh, self.fresh_due = None, LEVEL_NEW
        self.steps.clear()
        self.up, self.raw_off = None, None
        self.way = self.way_hint = None
        self.motion, self.in_place = Motion(), None
        self.return_height = ReturnHeight()
        self.pace = Pace(STRIDE_FIRST_M)
        self.stride = Stride()
        self.stride.m = self.stride_said = STRIDE_FIRST_M
        self.leaned = [0.0, 0.0, 0.0, 0.0]
        self.lost = False
        self.last, self.z_out = None, None   # of the map that was
        self.trail.clear()
        self.walk_axis = WalkingAxis()
        self.gait_profile = GaitProfile()
        self.z_hist.clear()
        self.det.reset()
        self.q_hist.clear()
        self.out_m = CAR_OUT_M
        rospy.logwarn("[map-frame] %s — new map %s", why, self.frame)

    def _remember_z(self, z):
        if self.imu_t is None:
            return
        self.z_hist.append((self.imu_t, z))
        while self.z_hist[0][0] < self.imu_t - 30.0:
            self.z_hist.popleft()

    # ── Registered cloud ─────────────────────────────────────────────

    def _forget_revisit(self):
        # Leave a running worker to finish on its immutable snapshot. A
        # changed token prevents even a late answer from touching this map.
        self.revisit = self.revisit_job = self.revisit_shift = None

    def _revisit_safe(self, now):
        if (not self.last or self.imu_t is None or self.bridge or self.lost or self.smoke
                or self.ride_z0 is not None or self.late_step or self.leaving or self.fresh
                or self.refit or self.sight.blind or self.tunnel.inside
                or self.fusion.view_state != "clear"):
            return False
        evidence = self._evidence(now, "clear")
        return decide(evidence).level != "lost" and evidence.geometry not in ("obstructed", "settling")

    def _observe_revisit(self, stamp, here, xyz):
        """Called under the callback lock. Only the worker searches walls."""
        if (not self._revisit_safe(time.monotonic()) or not -.1 <= self.imu_t-stamp < .6
                or abs(self.last["stamp"].to_sec()-stamp) > .3):
            if self.revisit:
                self.revisit.interrupt()
                self.revisit_job = None
            return
        if self.revisit is None:
            self.revisit = History()
        history = self.revisit
        if history.last is not None and stamp-history.last > .6:
            self.revisit_job = None
        job = history.add(stamp, here, xyz[::max(1, (len(xyz)+3999)//4000)])
        if not job or (self.revisit_worker and self.revisit_worker.is_alive()):
            return
        frame, inst, fusion, transform = self.frame, self.inst, self.fusion, self.T
        started = time.monotonic()
        self.revisit_job = job

        def search():
            try:
                status, loop = match_revisit(*job)
                with self.lock:
                    now = time.monotonic()
                    if (self.revisit_job is not job or self.revisit is not history
                            or frame != self.frame or inst != self.inst or fusion is not self.fusion
                            or now-started > LIFT_FIT_MAX_S or not self._revisit_safe(now)
                            or not -.1 <= self.imu_t-stamp <= LIFT_FIT_MAX_S
                            or (REVISIT == "true" and transform is not self.T)):
                        return
                    if loop:
                        current = tuple(self.last[k] for k in "xyz")
                        if math.dist(current[:2], here[:2]) > 4. or abs(current[2]-here[2]) > .5:
                            return
                        if REVISIT == "true":
                            history.placed(self.imu_t, loop)
                            self.revisit_shift = Transition(loop, self.last["stamp"].to_sec())
                            self.open_revisit = None
                            self.open_height.break_walk()
                            self.distant = None
                            self.walls = []
                    if self.log:
                        detail = ((stamp-loop.ref, *loop.pivot, math.degrees(loop.yaw), *loop.delta,
                                   loop.before, loop.after) if loop else ())
                        self.log.row("revisit1", stamp, frame, inst, REVISIT, status, now-started, *detail)
            except Exception as exc:
                rospy.logwarn("[map-frame] same-instance wall search failed: %r", exc)
            finally:
                with self.lock:
                    if self.revisit_job is job:
                        self.revisit_job = None

        self.revisit_worker = threading.Thread(target=search, daemon=True, name="revisit-fit")
        self.revisit_worker.start()

    def _advance_revisit(self, stamp, raw, now):
        shift = self.revisit_shift
        step = shift.step(stamp, move_point(self.T, *raw)) if self._revisit_safe(now) else None
        if step is None:
            self._forget_revisit()
            return
        self.T = shift_frame(self.T, *step)
        # Moving the map is not the wearer climbing or turning in a lift.
        self.steps.clear()
        self.q_hist.clear()
        self.trail.clear()
        self.climb.forget()
        if shift.progress >= 1.:
            self.revisit_shift = None

    def _watch_distant(self, msg, transform, fusion):
        """Sample after exiting, independently of the normal fit and its timeout.
        No publishing or waiting for the result. Only the recorder reads it."""
        sample = cloud_xyz(msg)[::4][:2500].copy()
        with self.lock:
            if self.distant is None or fusion is not self.fusion:
                return
            owner, log, plan, start, scans = self.distant
            t = self.imu_t
            if (owner is not fusion or log is not self.log or self.T is not transform
                    or not self.last or t is None or not 0 <= t-start <= 13
                    or self.sight.blind or self.tunnel.inside or self.bridge or self.lost
                    or self.smoke or self.ride_z0 is not None or self.leaving
                    or (scans and not 0 < t-scans[-1][0] < .6)):
                self.distant = None
                return
            here = tuple(self.last[k] for k in "xyz")
            scans.append((t, here, sample))
            if len(scans) < REFIT_CLOUDS:
                return
            self.distant = None
            if t-start < 8:
                return
            frame, inst = self.frame, self.inst

        def compare():
            try:
                half = len(scans)//2
                windows = [(part[-1][1], thin(np.concatenate([s[2] for s in part])))
                           for part in (scans[:half], scans[half:])]
                result = distant_fit(plan, windows)
                with self.lock:
                    if self.fusion is owner and self.log is log:
                        log.row("distant1", t, frame, inst, plan.level, *here, *result)
            except Exception as exc:
                rospy.logwarn("[map-frame] diagnostic lift comparison failed: %r", exc)

        threading.Thread(target=compare, name="lift-watch", daemon=True).start()

    def on_cloud(self, msg):
        at = self.raw_xy
        reach = scan_reach(msg, *at) if at else None
        with self.lock:
            self.reach = reach
            self.reach_t = self.imu_t if reach is not None else None
            if reach is not None and self.imu_t is not None and not (self.bridge and self.bridge.get("glass")):
                # (Not behind glass: the scans are laid where a Point-LIO has them that is not believed there.)
                self.det.add_scan(self.imu_t, reach)
                if self.log:
                    self.log.row("s", self.imu_t, reach)
            if ACT and not self.open_height.risk and not self.revisit_shift:
                t = self.imu_t
                last = self.last
                if (last and t is not None and reach is not None and 0 < reach <= REACH_MAX_M
                        and not (self.bridge or self.lost or self.ride_z0 is not None or self.late_step
                                 or self.smoke or self.leaving or self.fresh or self.refit or self._in_tunnel(t))
                        and self.fusion.view_state == "clear" and not self.sight.blind
                        and -.1 <= t-last["stamp"].to_sec() < .5):
                    self.open_height.observe(t, last["x"], last["y"], last["z"], reach)
                elif self.open_height.samples:
                    self.open_height.break_walk()
            # Inside the car there is nothing to map, and its height is not Point-LIO's.
            if self.bridge or self.lost or self.ride_z0 is not None or self.late_step:
                return
            if KEEP_MAP and (reach or 0.0) > REACH_MAX_M:
                return   # of a pose that ran away, and here before the pose that says so
            if self.smoke:
                # Out of smoke: kept until the map drawn before is found by them (_find_the_map).
                sm = self.smoke
                sm["clouds"] = sm["clouds"][1 - SMOKE_CLOUDS:] + [thin(cloud_xyz(msg))]
                sm["seen"] += 1
                return
            if self.leaving:
                # On the way out the frame is still to be turned (_leave_car). Kept
                # for _back_on_floor if this floor is known, published never.
                lv = self.leaving
                if not lv["car"]:
                    # Not a car: kept whatever the floor, and sent once the frame has settled (_joined).
                    lv["clouds"] = lv["clouds"][1 - JOIN_CLOUDS:] + [thin(cloud_xyz(msg))]
                elif self.arriving or self.beside:
                    lv["clouds"] = lv["clouds"][1 - FLOOR_CLOUDS:] + [cloud_xyz(msg)]
                return
            if self.fresh_due:
                return   # a scan ahead of the first pose of a map: whether it is to be kept back is not yet known
            if self.fresh and self.fresh["clouds"] is not None:
                # A map begun on a wearer: sent as one once its frame has been levelled (_begun).
                self.fresh["clouds"] = self.fresh["clouds"][1 - JOIN_CLOUDS:] + [thin(cloud_xyz(msg))]
                return
            if self.revisit_shift:
                return  # never draw a streak of intermediate walls while the pose catches up
            T, msg.header.frame_id = self.T, self.frame
            fusion = self.fusion
            z = self.last["z"] if self.last else None
            at = (self.last["x"], self.last["y"]) if self.last else None
            self.clouds += 1
            remember = ACT and z is not None and self.clouds % 2 == 0
            if ACT and z is not None and not self.refit and self._drawn_before(z):
                self._forget_revisit()
                rospy.loginfo("[map-frame] by a floor an earlier Point-LIO drew (%+.2f m from this height) — the scans "
                              "are held until they are fitted to it", self._drawn_before(z)[0].level - z)
                self.refit = {"clouds": [], "walked": WALKED_TRIES, "seen": []}
            refit = self.refit
            watch = self.distant is not None
        if T != IDENTITY:
            move_cloud(msg, T)
        if watch:
            self._watch_distant(msg, T, fusion)
        if refit:
            # Held back until the frame has been fitted again, then sent as one.
            xyz = cloud_xyz(msg)
            with self.lock:
                if self.refit is not refit or self.fusion is not fusion:
                    return
                if refit.get("matching"):
                    if len(refit["clouds"]) < REFIT_CLOUDS:
                        refit["clouds"].append(xyz)
                    return
                refit["clouds"].append(xyz)
                if len(self.refit["clouds"]) < (RUN_CLOUDS if "along" in self.refit else REFIT_CLOUDS):
                    return
                msg = self._fit_again(msg.header)
            if msg is not None:
                self.pub_cloud.publish(msg)
            return
        xyz = None
        delayed = None
        if REVISIT == "true" or (REVISIT == "watch" and self.log):
            if remember:
                xyz = cloud_xyz(msg)
            stamp = msg.header.stamp.to_sec()
            with self.lock:
                if (fusion is not self.fusion or self.revisit_shift or self.bridge or self.smoke
                        or self.ride_z0 is not None or self.lost or self.refit):
                    return
                if remember and T is self.T:
                    self._observe_revisit(stamp, (*at, z), xyz)
                if REVISIT == "true" and self.revisit:
                    if self.revisit.defer(stamp, xyz):
                        return
                    if self.revisit.buffer:
                        delayed = self.revisit, self.revisit.release()
        if delayed:
            # Reproject the provisional submap once, never through each
            # intermediate correction. Deduplicate outside the IMU lock.
            history, (move, batches) = delayed
            old = np.concatenate(batches)
            if move:
                old = move.apply(old)
            if xyz is None:
                xyz = cloud_xyz(msg)
            msg = xyz_cloud(msg.header, thin(np.concatenate((old, xyz))))
            with self.lock:
                if history is not self.revisit or self.revisit_shift or self.lost:
                    return
        self.pub_cloud.publish(msg)
        if remember:
            if xyz is None:
                xyz = cloud_xyz(msg)
            with self.lock:
                if fusion is not self.fusion or fusion.view_state != "clear":
                    return
                if TRANSIENT_GUARD == "true" and T != self.T:
                    return
                floor = self._floor_at(z)
                cells = None
                if TRANSIENT_GUARD == "true" or (TRANSIENT_GUARD == "watch" and self.log):
                    stamp = msg.header.stamp.to_sec()
                    raw = set(wall_cells(xyz, z).tolist())
                    stable = (self.wall_history.stable((floor, fusion, T), stamp, raw)
                              if fusion.view.state == "clear" else set())
                    cells = stable if TRANSIENT_GUARD == "true" else raw
                    if self.log:
                        self.log.row("w1", stamp, self.frame, self.inst, TRANSIENT_GUARD, len(raw), len(stable))
                floor.add(xyz, z, self.inst, at, cells)
                if ((SHAFT_RETURN or (self.log and LOOP_GUARD in ("watch", "true"))) and not self.open_height.risk
                        and self.band_budget > 0 and reach is not None and reach < 11):
                    old_size = len(floor.band)
                    narrow = wall_cells(xyz, z, .85)[:self.band_budget].tolist()
                    floor.band.update(narrow if cells is None else cells.intersection(narrow))
                    self.band_budget -= len(floor.band)-old_size
                if ALONG_WALLS and (reach or 0.0) > self.out_m:
                    self._walls_seen(xyz, z)

    # ── Held pose while Point-LIO restarts ───────────────────────────

    def _record(self, now):
        """Start or stop the ride log as the settings page's box says."""
        if LOG_DIR or not (RECORD_FLAG and RECORD_LOG_DIR) or now - self.log_asked < 2.0:
            return
        self.log_asked = now
        want = record_wanted()
        if want == (self.log is not None):
            return
        if want:
            try:
                log = RideLog(RECORD_LOG_DIR)
            except OSError as e:
                rospy.logwarn_throttle(60.0, "[map-frame] test data: cannot write the ride log: %s", e)
                return
            with self.lock:
                self.log = log
            rospy.loginfo("[map-frame] test data: recording what the lift detector is fed to %s", log.path)
        else:
            with self.lock:
                log, self.log = self.log, None
                self.open_revisit = None
            log.close()
            rospy.loginfo("[map-frame] test data: recording stopped")

    def tick(self):
        now = time.monotonic()
        self._record(now)
        if self.log and now - self.log_synced > 2.0:
            self.log_synced = now
            with self.lock:
                fd = self.log.flush()
            if fd is not None:
                os.fsync(fd)
        with self.lock:
            self._sight_changed(now)
            said = self._sight_said(now)
        if said is not None:
            self.pub_sight.publish(said)
        with self.lock:
            b = self.bridge
            quiet = now - self.raw_mono
            if not b:
                if not (KEEP_MAP and self.last and not self.lost and quiet > HOLD_AFTER_S):
                    return
                b = self._hold(now, "Point-LIO has said nothing for %.1f s" % quiet, False)
            if b.get("kill_at") is not None and now >= b["kill_at"]:
                b["kill_at"] = None
                self._kill_lio()
            age = now - b["mono"]
            old_alive = not b["fresh"] and now - b["old_seen"] < 1.0
            smoky = bool(b.get("smoke"))
            if smoky and self.smoke["phase"] == "blind":
                pass   # nothing is asked of Point-LIO while the lidar sees nothing: another would see no more
            elif b["killed"] is None:
                if not b["fresh"] and quiet > STUCK_S:
                    # Stuck, or starved of scans. Not sooner: one that somebody else
                    # has just restarted takes five seconds to speak.
                    self._restart_for(b, now)
            elif old_alive and now - b["killed"] > KILL_GIVE_UP_S:
                if b["ride"]:
                    # Could not restart it. Carry on with the instance we have.
                    rospy.logwarn("[map-frame] Point-LIO would not restart — keeping the old instance")
                    self.bridge = None
                    if self.ride_z0 is None:
                        self._pin_height(b["z"])
                    return
                self._restart_for(b, now)   # its pose is no use: nothing to carry on with
            elif old_alive and now - b["killed"] > KILL_RETRY_S and not b["retried"]:
                b["retried"] = True
                self._kill_lio()
            away = age
            if b.get("glass"):
                # Held for the ride, however long; Point-LIO is waited for from when the car stopped.
                away = 0.0 if self.ride_z0 is not None else now - b["killed"]
            if not old_alive and away > BRIDGE_MAX_S and not smoky:
                if not KEEP_MAP:
                    rospy.logwarn("[map-frame] Point-LIO did not come back in %.0fs", age)
                    self.bridge = None
                    self.ride_z0 = None
                    self.lost = True
                    self.det.reset()
                    return
                # Nobody knows where the device is by now. Say nothing rather than
                # that it stands still; the map goes on when Point-LIO does.
                if not b["silent"]:
                    b["silent"] = True
                    rospy.logwarn("[map-frame] Point-LIO has not come back in %.0fs — no pose until it does, "
                                  "the map is kept", age)
                return
            self._walk_on(b, now)
            self._climb(b, now)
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
