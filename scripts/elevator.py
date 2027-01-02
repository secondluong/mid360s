"""Tell a lift ride from the IMU, and measure how far it went.

Inside a lift car the lidar sees only walls that travel with it. Point-LIO
therefore holds its height while the car moves, and afterwards matches the new
floor against its map of the old one. The accelerometer still feels the car:
one push as it starts and an opposite one as it stops. RideDetector finds that
pair and integrates the height in between.

The push alone is not enough: picking the device up or turning it in the hand
produced one in the field. Normally the device must also be held steady,
Point-LIO see it neither climb nor walk, and the lidar see a space the size
of a lift car. For a long push in a small closed car, continuous evidence
that the device stayed in place can allow a change of tilt.

Whoever wears the device will not stand still for it, and a ride that is
missed draws the next floor on top of this one. So when only the wearer was
against it (the hand not steady, a step or two as the car starts), the push
is followed all the same, and if the matching push the other way comes while
the lidar still sees a car and Point-LIO no change of height, the ride is
reported then, as "late". Nor does moving about in the car end a ride that
was seen to start: only leaving the car does.

A car with glass walls is the other way about. The lidar sees out of it, the
shaft and the floors going by, and Point-LIO's height goes with the car, but
only part of the way: on the one recorded, 1.05 m of the first 1.33 m and
0.57 m/s of the 1.06 m/s after, until nine seconds on it ran away. By the
first push alone that is a device being picked up. It is a ride once the push
has left a speed that stays, the wearer stands still, the lidar still sees no
more than a car, and Point-LIO has fallen behind the accelerometer by more
than it is out on stairs (_sees_out); or, in a ride too short for that, when
the car stops and Point-LIO has seen only part of it (_rode_unseen).

A push is measured from what the accelerometer reads at rest, and that level
is only taken while the device is at rest: held still, or stood in a car. A
walk shakes around it; a run reads 0.2 to 0.6 m/s² under it for as long as it
lasts, which taken for the level made a car starting 30 s later look like one
stopping. Nor is a push that was turned down the start of anything once the
device has walked on, or stayed in a room: the next one is then judged afresh.

No ROS and no numpy, so the logic can be tested anywhere.
"""

import collections
import math

G = 9.81

IDLE, PUSH, RIDE = "idle", "push", "ride"


class RideDetector:
    BOX_S = 0.6          # smoothing window for the vertical acceleration
    TILT_TAU_S = 2.0     # how fast "up" follows the accelerometer
    BASE_TAU_S = 5.0     # how fast the at-rest level follows bias drift
    WARMUP_S = 3.0
    QUIET_MAX = 0.5      # m/s² RMS in the smoothing window: held still, or stood in a lift
                         # (0.05 to 0.25, 0.5 moving about in the car). A walk is 1,
                         # a run over 3, and neither says what the level at rest is:
                         # a run read 0.2 to 0.6 under it for as long as it lasted.
    QUIET_S = 1.0        # that still for this long, for a level never yet seen at rest
    A_GATE = 0.08        # m/s²: below this the car is not accelerating
    END_HOLD_S = 0.2     # quiet time that ends a push

    # The first push of a lift
    A_ON = 0.25          # m/s² at its peak
    PUSH_MIN_S = 1.2     # a jerk of the hand is over sooner
    PUSH_MAX_S = 8.0     # a longer one is a bias step
    V_MIN = 0.4          # m/s gained
    H_MIN = 0.2          # m travelled
    ROUGH_MAX = 1.0      # m/s² RMS: walking shakes harder
    TURN_MAX = 0.4       # rad/s RMS of tipping: the hand was not steady. Rides in the
                         # hand: up to 0.2; worn, 0.35 on one that 0.3 here turned down,
                         # so its floor was wrong for the 15 s until the car stopped.
                         # Turning on the spot does not count: people turn to the door
                         # as the car starts, 0.45 rad/s on the ride that was missed for it.
    TILT_MAX = 20.0      # degrees "up" moved in the body; a real ride had 8
    LIO_FRESH_S = 0.6
    LIO_MAX_XY = 0.3     # m moved while the car starts: taking steps
    SCANS_MIN = 3

    # Extra evidence required to tolerate a change of tilt (_steady_car).
    CAR_TURN_MAX = 0.5   # rad/s RMS
    CAR_TILT_MAX = 40.0  # degrees
    CAR_GAP_S = 0.25     # 10 Hz scans and poses, allow a missed frame
    CAR_BRIDGE_S = 0.35  # two missed frames, once, covered by the other stream
    CAR_COVER_S = 0.15   # normal 10 Hz cadence plus jitter
    CAR_DRIFT_M = 0.15   # 3-D displacement relative to the car

    # The ride
    STOP_FRAC = 0.25     # of top speed: slower than this is stopped
    STOP_V = 0.15        # m/s
    STAND_V = 0.3        # m/s: a car slowing at 0.6 m/s² has 8 cm to go (standing)
    STOP_HOLD_S = 4.0    # that slow for this long is stopped, pushes or not. Lifts
                         # creep the last of the way: up to 2.6 s on the rides recorded.
    STOP_SETTLE_S = 1.0  # the height is then the one this long after it slowed
    MIN_DH = 0.8         # m: less is not a change of floor
    RIDE_MAX_S = 90.0
    OPEN_SCANS = 10      # this many scans in a row reaching past the car
    IMU_GAP_S = 0.2
    IMU_PERIOD_S = 0.005  # Mid-360, 200 Hz
    IMU_FILL_S = 0.065    # longer intervals can span a reversal, not a straight line

    # A car the lidar sees out of (_sees_out)
    OUT_STEADY = 0.75    # of the speed the first push left is still there: picked up, it is gone again
    OUT_QUIET_S = 1.0    # the wearer has stood still this long: on stairs nobody does
    OUT_MIN_SHARE = 0.12  # behind glass some shaft motion must actually be visible
    OUT_CONFIRM_S = 6.0   # after the push: don't promote an ageing IMU integral
    OUT_LAG = 0.15       # of the height by the accelerometer is missing from Point-LIO's,
    OUT_LAG_M = 1.0      # and this much at least. Recorded: 40%, and 1.0 m two seconds after the push; the
                         # same recording replayed, Point-LIO went with the car further, and 23% were missing
                         # for seconds on end. The accelerometer alone is 4% out by then, 10% at the worst
                         # by the end of a ride (what _height takes out).

    def __init__(self, car_max_m=3.5):
        # How far the lidar may reach sideways inside a car (see add_scan).
        # Not the size of the car: behind a wall that mirrors, the lidar sees
        # the wall across from it once more. A car 1.5 m by 1.56 m, one wall a
        # mirror, read 2.3 to 2.57 m, and at 2.5 m two rides of four were
        # turned down for it. Rooms and corridors read 4 m and more; with no
        # limit at all the strides of a run are followed into the next lift.
        self.car_max_m = car_max_m
        self.car_reach = None   # how far the lidar reached through the last push that it let pass
        self.seen = 0.0         # of the ride last reported, how much Point-LIO's own height had gone with it, m
        self.began = None       # and when it began, if that is known only later: the first push, and its end
        self.pushed = None
        self._base = None    # the sensor's own, so it outlives reset()
        self._guess = True   # it was never yet taken with the device at rest
        self._poses = collections.deque()
        self._scans = collections.deque()
        self.reset()

    def reset(self):
        self.state = IDLE
        self.up = None       # unit vector, body frame
        self.v = 0.0         # m/s, up positive
        self.h = 0.0         # m since the first push began
        self._t = None
        self._t_first = None
        self._win = collections.deque()
        self._fill = collections.deque()
        self._sum = 0.0
        self._sumsq = 0.0
        self._t_rough = None     # when the device was last not quiet
        self._in_push = False
        self._unmatched = None   # a lift-like push that was turned down: when, its speed, where,
                                 # and the scans in a row since that reached past a car
        self._shadow = None      # that push followed on, when only the hand was against it,
                                 # or Point-LIO's height going the same way ("out": the speed it left)
        self._went_with = None   # the push just judged: Point-LIO's height went with it, in what is a car otherwise

    @property
    def riding(self):
        return self.state == RIDE

    @property
    def slowing(self):
        """In a ride, and a good part of its speed gone: the car is coming to its stop (or to one of two)."""
        return self.state == RIDE and self.v * self._sign < self.OUT_STEADY * self._v_top

    @property
    def standing(self):
        """In a ride, and its speed as good as gone: as slow as it is when the stop is told once the push is
        over, and no faster than STAND_V, so that what is left of the way is a hand's breadth."""
        return self.state == RIDE and (abs(self.v) <= min(max(self.STOP_FRAC * self._v_top, self.STOP_V), self.STAND_V)
                                       or self.v * self._sign < 0)

    def add_pose(self, t, x, y, z):
        """Point-LIO's pose, on the IMU clock, in a frame that survives restarts."""
        self._poses.append((t, x, y, z))
        sh, un = self._shadow, self._unmatched
        if sh and sh["pose"] and math.dist(sh["pose"][1:3], (x, y)) > self.car_max_m:
            self._shadow = None   # further than a car is wide: it was not a ride
        if un and un["xy"] and math.dist(un["xy"], (x, y)) > self.car_max_m:
            self._unmatched = None
        while self._poses[0][0] < t - 30.0:
            self._poses.popleft()

    def add_scan(self, t, reach):
        """How far the lidar sees sideways, m: the 80th percentile of the
        horizontal range in one scan. 1.1 to 1.7 in a lift car, up to 2.6 in
        one with a wall that mirrors, 4 and more in a room."""
        self._scans.append((t, reach))
        if reach > self.car_max_m:
            self._shadow = None
        un = self._unmatched
        if un:
            un["open"] = un["open"] + 1 if reach > self.car_max_m else 0
            if un["open"] >= self.OPEN_SCANS:
                self._unmatched = None   # a room, and still a room: it was not a ride
        while self._scans[0][0] < t - 30.0:
            self._scans.popleft()

    def add_imu(self, t, ax, ay, az, gx, gy, gz):
        """Feed one sample (m/s², rad/s). Returns a list of
        ("start", t0) | ("stop", dh) | ("abort", why) | ("reject", why) | ("late", dh).

        "reject" is a push that moved like a lift starting but failed one of
        the other checks; nothing follows from it, unless it is "late": a
        whole ride of dh, known only now that the car has stopped.
        """
        if self._t is None:
            n = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
            self.up = (ax / n, ay / n, az / n)
            self._t = self._t_first = t
            return []
        dt = t - self._t
        if dt <= 0:
            return []
        if dt > self.IMU_GAP_S:
            was_riding = self.riding
            self.reset()
            return [("abort", "imu gap")] if was_riding else []
        self._t = t

        mean, var = self._smooth(t, self._vertical(dt, ax, ay, az, gx, gy, gz))
        quiet = var <= self.QUIET_MAX ** 2 and t - self._t_first >= self.BOX_S   # a window's worth to tell by
        if not quiet or self._t_rough is None:
            self._t_rough = t
        if t - self._t_first < self.WARMUP_S:
            if self._guess:   # else the level from before reset() is the better one
                self._base = mean
            return []
        if self._guess and self.state != RIDE and t - self._t_rough >= self.QUIET_S:
            # At rest: this is the level. (Switched on while on the move, what
            # was taken for it until now was a stride.)
            self._base, self._guess, self.state = mean, False, IDLE
        u = mean - self._base

        events = []
        sh = self._shadow
        if sh and "out" in sh and t - sh["t1"] > self.OUT_CONFIRM_S:
            # Keep the unmatched push for suppressing a spurious opposite
            # start, but don't integrate a pickup for another minute. A
            # stationary hand with a small bias can acquire lift speed.
            self._shadow = sh = None
        if sh:
            sh["v"] += u * dt
            sh["h"] += sh["v"] * dt
            if t - sh["t0"] > self.RIDE_MAX_S:
                self._shadow = None
            elif "out" in sh and self.state != RIDE and self._sees_out(t, sh):
                return [self._ride_known(t, sh)]
        if self.state == IDLE:
            if abs(u) <= self.A_GATE:
                if quiet and not sh:   # not sh: as in a ride, the level it began with
                    self._base += (mean - self._base) * dt / self.BASE_TAU_S
                return events
            else:
                self.state = PUSH
                self._sign = 1.0 if u > 0 else -1.0
                self._t0 = self._t_open = t
                self.v = self.h = self._h_open = 0.0
                self._v_all = self._h_all = 0.0
                self._peak = self._rough = self._turn = 0.0
                self._n = self._n_push = 0
                self._up0 = self.up

        if self.state != IDLE:
            # Everything, gate or not: the height once the car has stopped.
            self._v_all += u * dt
            self._h_all += self._v_all * dt

        if self.state == PUSH:
            about_up = gx * self.up[0] + gy * self.up[1] + gz * self.up[2]
            self._turn += gx * gx + gy * gy + gz * gz - about_up * about_up
            self._n_push += 1
            if self._sign * u > self.A_GATE:
                self.v += u * dt
                self._t_open = t
                self._peak = max(self._peak, abs(u))
                self._rough += var
                self._n += 1
            self.h += self.v * dt
            if self._t_open == t:
                self._h_open = self.h
            if self._sign * u < -self.A_GATE or t - self._t_open >= self.END_HOLD_S:
                start, why = self._lift_started(t)
                if start is None:
                    self.state = IDLE
                    if isinstance(why, float):
                        events.append(("late", why))
                    elif why:
                        events.append(("reject", why))
                else:
                    self.state = RIDE
                    self._t_ride = t
                    self._v_top = abs(self.v)
                    self._xy = start[1:3]
                    self._in_push = False
                    self._t_fast, self._slowed = t, None
                    self.seen = 0.0
                    events.append(("start", self._t0 - self.BOX_S / 2))
            elif t - self._t0 > self.PUSH_MAX_S:
                # A step of the bias — if the device is at rest. On a run the
                # strides make one push of many, and the middle of a stride was
                # taken for the level: 0.9 m/s² off, then 0.22, and with that
                # the ride after it was missed (its start read as a stop).
                if quiet:
                    self._base, self._guess = mean, False
                self.state = IDLE

        elif self.state == RIDE:
            if abs(u) > self.A_GATE:
                self.v += u * dt
                self._t_open = t
                self._in_push = True
            self.h += self.v * dt
            self._v_top = max(self._v_top, abs(self.v))
            slow = abs(self.v) <= max(self.STOP_FRAC * self._v_top, self.STOP_V) or self.v * self._sign < 0
            if not slow:
                self._t_fast, self._slowed = t, None
            elif self._slowed is None and t - self._t_fast >= self.STOP_SETTLE_S:
                self._slowed = (self._v_all, self._h_all, t)
            if self._in_push and t - self._t_open >= self.END_HOLD_S:
                self._in_push = False
                if slow:
                    events.append(self._stopped(t))
            elif t - self._t_fast >= self.STOP_HOLD_S:
                # A wearer on the move keeps the accelerometer busy, so the
                # stopping push never ends; the speed is gone all the same.
                events.append(self._stopped(t, self._slowed))
            if self.state == RIDE:
                why = self._left_the_car(t)
                if why:
                    # Out of the car, so it has stopped. If the speed says so
                    # too, that was the ride; if not, the start was no start.
                    events.append(self._stopped(t, self._slowed) if slow and t - self._t_ride < self.RIDE_MAX_S
                                  else self._abort(why))
        return events

    def _vertical(self, dt, ax, ay, az, gx, gy, gz):
        """Specific force along gravity. Projecting on a gyro-carried "up"
        keeps hand shake from adding to it the way taking the norm would."""
        ux, uy, uz = self.up
        # A world-fixed direction seen from the turning body: du/dt = u × ω.
        nx = ux + (uy * gz - uz * gy) * dt
        ny = uy + (uz * gx - ux * gz) * dt
        nz = uz + (ux * gy - uy * gx) * dt
        n = math.sqrt(ax * ax + ay * ay + az * az)
        if abs(n - G) < 1.5:
            k = dt / self.TILT_TAU_S
            nx += (ax / n - nx) * k
            ny += (ay / n - ny) * k
            nz += (az / n - nz) * k
        n = math.sqrt(nx * nx + ny * ny + nz * nz)
        self.up = (nx / n, ny / n, nz / n)
        return ax * self.up[0] + ay * self.up[1] + az * self.up[2]

    def _smooth(self, t, a):
        d = a - G
        # A short outage in a push can empty the tail of the box filter
        # early and end braking too soon. Restore only the missing weight
        # in the mean, never extra votes for quiet or extra detector ticks.
        if self._win and (self.state != IDLE or self._shadow):
            prev, v = self._win[-1]
            gap = t - prev
            if (0.02 < gap <= self.IMU_FILL_S and not self._fill
                    and len(self._win) >= 0.9 * self.BOX_S / self.IMU_PERIOD_S):
                steps = round(gap / self.IMU_PERIOD_S)
                for i in range(1, steps):
                    self._fill.append((prev + gap*i/steps, v + (d-v)*i/steps))
        self._win.append((t, d))
        self._sum += d
        self._sumsq += d * d
        cutoff = t - self.BOX_S
        while self._win[0][0] < cutoff:
            _, old = self._win.popleft()
            self._sum -= old
            self._sumsq -= old * old
        n = len(self._win)
        mean = self._sum / n
        var = self._sumsq / n - mean * mean
        if not var > 0.0:  # Like max(0.0, var), including roundoff below zero and NaN.
            var = 0.0
        if self._fill:
            while self._fill and self._fill[0][0] < cutoff:
                self._fill.popleft()
            mean = (self._sum + sum(x for _, x in self._fill)) / (n + len(self._fill))
        return mean, var

    def _pose_at(self, t):
        for p in reversed(self._poses):
            if p[0] <= t:
                return p if t - p[0] <= self.LIO_FRESH_S else None
        return None

    def _lift_started(self, t):
        """(pose where the first push ended, None) if that push was a lift
        starting, else (None, why not). No reason when it did not even move
        like one. (None, dh) when it was the stop of a ride whose start was
        turned down for the hand alone: how far that ride went."""
        if (self._peak < self.A_ON or abs(self.v) < self.V_MIN or abs(self._h_open) < self.H_MIN
                or self._t_open - self._t0 < self.PUSH_MIN_S):
            return None, None
        # The car stopping pushes just like a car starting the other way.
        # After a start that was turned down, that is what the next push is —
        # for as long as the device may still be in that car. Once it has gone
        # further than a car is wide, or the lidar has kept seeing a room, there
        # was no ride to stop: strides on a run are turned down as pushes one
        # after the other, and the lift taken a minute later started with the
        # push that undoes them.
        prev, self._unmatched = self._unmatched, None
        sh, self._shadow = self._shadow, None
        if prev and t - prev["t"] < self.RIDE_MAX_S and -2.0 < self.v / prev["v"] < -0.5:
            return None, (sh and self._rode_unseen(t, sh)) or "the stop of a ride that was not followed"
        lidar = self._lidar_disagrees(t)
        busy = None if lidar else self._wearer_busy(t)
        if busy or lidar:
            at = self._poses[-1] if self._poses else None
            self._unmatched = {"t": t, "v": self.v, "xy": at and at[1:3], "open": 0}
            if lidar and self._went_with and sh and "out" in sh and sh["v"] * self.v > 0:
                # The car behind glass gaining speed a second time: the same ride, followed on as it was.
                self._shadow, sh["out"] = sh, abs(sh["v"])
            elif not lidar or self._went_with:
                self._shadow = {"t0": self._t0, "v": self._v_all, "h": self._h_all,
                                "pose": self._pose_at(self._t0 - self.BOX_S / 2)}
                if lidar:
                    self._shadow["out"], self._shadow["t1"] = abs(self.v), t
            return None, lidar or busy
        return self._pose_at(self._t_open - self.BOX_S / 2), None

    def _wearer_busy(self, t):
        """Why this push cannot be trusted on its own, though it may well be a lift."""
        rough = math.sqrt(self._rough / max(self._n, 1))
        if rough > self.ROUGH_MAX:
            return "shaking %.1f m/s²" % rough
        turn = math.sqrt(max(self._turn, 0.0) / max(self._n_push, 1))
        dot = sum(a * b for a, b in zip(self.up, self._up0))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        if turn > self.TURN_MAX or tilt > self.TILT_MAX:
            if turn > self.CAR_TURN_MAX or tilt > self.CAR_TILT_MAX or not self._steady_car(t):
                return "tipping %.2f rad/s" % turn if turn > self.TURN_MAX else "tilted %.0f°" % tilt
        lag = self.BOX_S / 2
        a, b = self._pose_at(self._t0 - lag), self._pose_at(self._t_open - lag)
        if math.dist(a[1:3], b[1:3]) > self.LIO_MAX_XY:
            return "walking %.2f m" % math.dist(a[1:3], b[1:3])
        return None

    def _steady_car(self, t):
        """t6-203 walk1: 35° of tilt, but under 10 cm of motion in a 1.5 m car.

        Require a strong, quiet push ending in a coast, not a reversal.
        Check the whole path from a second before onset: a pickup and
        return may leave both endpoints in exactly the same place.
        """
        onset = self._t0 - self.BOX_S / 2
        if (self._guess or self._t_rough >= onset or self._t_open - self._t0 < 2.5
                or abs(self.v) < 1.3 or abs(self._h_open) < 1.5
                or t - self._t_open < self.END_HOLD_S):
            return False

        since = onset - 1.0
        poses = [p for p in self._poses if p[0] >= since]
        scans = [s for s in self._scans if s[0] >= since]
        if not self._car_coverage(since, t, poses, scans):
            return False
        reach = [r for _, r in scans]
        return (all(1.0 <= r <= 2.0 for r in reach) and max(reach) - min(reach) <= 0.25
                and all(math.dist(poses[0][1:], p[1:]) <= self.CAR_DRIFT_M for p in poses))

    def _car_coverage(self, since, t, poses, scans):
        """Allow one short interior hole, never missing history or a stale tail."""
        bridged = False
        for stream, other in ((poses, scans), (scans, poses)):
            if (not stream or stream[0][0] - since > self.CAR_GAP_S
                    or not 0 <= t - stream[-1][0] <= self.CAR_GAP_S):
                return False
            for a, b in zip(stream, stream[1:]):
                gap = b[0] - a[0]
                if not 0 <= gap <= self.CAR_BRIDGE_S:
                    return False
                if gap <= self.CAR_GAP_S:
                    continue
                # Two missing frames: the other sensor must have observed
                # the interval at normal cadence. Don't join a position
                # or range jump across a hole, even inside the car limits.
                if bridged or math.dist(a[1:], b[1:]) > 0.08:
                    return False
                coverage = [a[0]] + [p[0] for p in other if a[0] < p[0] < b[0]] + [b[0]]
                if len(coverage) < 4 or any(y-x > self.CAR_COVER_S for x, y in zip(coverage, coverage[1:])):
                    return False
                bridged = True
        return True

    def _lidar_disagrees(self, t):
        """Why this push was not a lift, whatever the wearer was doing."""
        # The smoothed signal trails the motion by half a window.
        lag = self.BOX_S / 2
        a = self._pose_at(self._t0 - lag)
        b = self._pose_at(self._t_open - lag)
        self._went_with = None
        if a is None or b is None or b[0] - a[0] < 0.3 or self._pose_at(t) is None:
            return "no Point-LIO pose"
        reach = [r for ts, r in self._scans if ts >= self._t0 - lag]
        room = ("walking %.2f m" % math.dist(a[1:3], b[1:3]) if math.dist(a[1:3], b[1:3]) > self.car_max_m
                else "no scans" if len(reach) < self.SCANS_MIN
                else "lidar reaches %.1f m — wider than a lift car" % max(reach) if max(reach) > self.car_max_m
                else None)
        if abs(b[3] - a[3]) > max(0.1, 0.2 * abs(self._h_open)):
            # Stairs, a ramp, being picked up. Or a car the lidar sees out of: what follows will tell (_sees_out).
            self._went_with = not room and (b[3] - a[3]) * self.v > 0
            return "Point-LIO saw the height change %+.2f m" % (b[3] - a[3])
        if not room:
            self.car_reach = max(reach)
        return room

    def _sees_out(self, t, sh):
        """Whether the push that shadow sh follows, turned down because
        Point-LIO's height went with it, was a lift starting all the same: a
        car the lidar sees out of.

        Picked up, or stood up, the device stops again and Point-LIO has seen
        all of it. On stairs, a ramp, an escalator or a platform with no
        walls Point-LIO sees all of it too, and is right. Here the speed the
        push left is still there with the wearer standing still, and
        Point-LIO has seen only part of the height: it is held by the car,
        which stands still around it, and pulled along by what goes by behind
        the glass, and its height is neither's. (The lidar seeing a room, or
        the device walked further than a car is wide, the shadow is no more.)
        """
        if t - self._t_rough < self.OUT_QUIET_S or sh["v"] * self._side(sh) < max(self.V_MIN, self.OUT_STEADY * sh["out"]):
            return False
        a, b = sh["pose"], self._pose_at(t)
        if a is None or b is None:
            return False
        seen = b[3] - a[3]
        if not self._glass_motion(t, seen, sh["h"]):
            return False
        # Look for actual shaft motion, not a constant offset from having
        # picked up the device. Early decisions can still see the push.
        # Later ones must see motion AFTER it. Allow for a brief LIO stall
        # behind glass (the last second alone missed a recorded ride).
        since = t-1.5 if t-sh["t1"] < .8 else max(sh["t1"], t-2.)
        prev = self._pose_at(since)
        if prev is None or (b[3]-prev[3])*self._side(sh) < .08:
            return False
        behind = (sh["h"] - seen) * self._side(sh)
        return behind > max(self.OUT_LAG_M, self.OUT_LAG * abs(sh["h"]))

    def _glass_motion(self, t, seen, height):
        # A large disagreement alone is NOT evidence for glass. In a small
        # room a pickup gave +0.42 m of LIO versus +13.17 m integrated.
        # Also require current scans: stale car geometry is not evidence.
        return (seen * height > 0 and abs(seen) >= self.OUT_MIN_SHARE * abs(height)
                and bool(self._scans) and 0 <= t-self._scans[-1][0] <= self.LIO_FRESH_S)

    @staticmethod
    def _side(sh):
        return 1.0 if sh["h"] > 0 else -1.0

    def _ride_known(self, t, sh):
        """The ride that shadow sh has followed since its first push is
        taken up as one seen to start (_sees_out)."""
        b = self._pose_at(t)
        self.seen, self.began, self.pushed = b[3] - sh["pose"][3], sh["t0"] - self.BOX_S / 2, sh["t1"]
        self.car_reach = max(r for ts, r in self._scans if ts >= sh["t0"] - self.BOX_S / 2)
        self._shadow = self._unmatched = None
        self.state = RIDE
        self._sign = self._side(sh)
        self._t0, self._t_ride, self._t_open = sh["t0"], t, t
        self.v = self._v_all = sh["v"]
        self.h = self._h_all = sh["h"]
        self._v_top = abs(self.v)
        self._xy = b[1:3]
        self._in_push = False
        self._t_fast, self._slowed = t, None
        return ("start", self._t0 - self.BOX_S / 2)

    def _rode_unseen(self, t, sh):
        """How far the ride went that shadow sh followed, now that the car has
        stopped; None if Point-LIO saw the height change with it. (A shadow
        does not live to see the lidar reach past a car, or a walk.)

        In a car the lidar sees out of, Point-LIO did see the height change,
        but not all of it (_sees_out), in a ride over before that showed: it
        was one if that much is still missing. self.seen is then what
        Point-LIO has in its height already."""
        dh = self._height(sh["v"], sh["h"], t - sh["t0"])
        a, b = sh["pose"], self._pose_at(t)
        if abs(dh) < self.MIN_DH or a is None or b is None:
            return None
        seen = b[3] - a[3]
        if "out" in sh:
            # Both pushes are in dh by now, so less will do than while the car was going.
            if (not self._glass_motion(t, seen, dh) or (dh - seen) * dh < 0
                    or abs(dh - seen) <= max(self.MIN_DH, self.OUT_LAG * abs(dh))):
                return None
        elif abs(seen) > max(0.2, 0.1 * abs(dh)):
            return None
        else:
            seen = 0.0   # what a car with walls let through is no height
        self.seen, self.began, self.pushed = seen, sh["t0"] - self.BOX_S / 2, sh.get("t1")
        return dh

    def _left_the_car(self, t):
        if t - self._t_ride > self.RIDE_MAX_S:
            return "no stop seen"
        p = self._poses[-1] if self._poses else None
        if p and p[0] > self._t_ride and math.dist(p[1:3], self._xy) > self.car_max_m:
            return "walked away"   # further than a car is wide
        # Checked at IMU rate. Only the last OPEN_SCANS post-start readings
        # matter, and one short reach in that suffix rules out an open space.
        limit = 1.5 * self.car_max_m
        late = []
        for ts, reach in reversed(self._scans):
            if ts > self._t_ride:
                if reach <= limit:
                    return None
                late.append(reach)
                if len(late) == self.OPEN_SCANS:
                    nearest = min(reversed(late))  # original arrival order
                    if nearest > limit:
                        return "lidar reaches %.1f m" % nearest
                    break
        return None

    def _stopped(self, t, slowed=None):
        """slowed: (speed, height, time) to take instead of those now."""
        v, h, t = slowed or (self._v_all, self._h_all, t)
        dh = self._height(v, h, t - self._t0)
        if abs(dh) < self.MIN_DH:
            return self._abort("only %.2f m" % dh)
        self.state = IDLE
        return ("stop", dh)

    def _height(self, v, h, seconds):
        """How far the car went, from speed v and height h added up over the ride.

        The car stands still again, so whatever speed is left over is
        error, and taken as having grown evenly from the start it put
        ½·v·T into the height. (Adding up only what is over the gate came
        out 0.4 m apart for the same two floors down and up.) One ride began
        while the device was still being turned about: 0.24 m/s left of 1.5,
        and 1.1 m of height with it.
        """
        return h - 0.5 * v * seconds

    def _abort(self, why):
        self.state = IDLE
        return ("abort", why)
