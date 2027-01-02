"""Local pose quality and optional weighting of the tunnel speed measurement.

Quality is not an estimate of accumulated position error. In particular,
seeing walls again does not undo drift down a corridor.
The same decision function runs on the device and on recorded snapshots.
"""

import math
from collections import deque
from statistics import median
from typing import NamedTuple

from sight import Sight, ViewGuard
from tunnel import LAG_S, Tunnel, WALLS


IMU_TIMEOUT_MS = 300
# q1 conflict mask: 0/1 keep the original meaning in old logs.
SPEED_CONFLICT = 1
HEIGHT_CONFLICT = 2
HEIGHT_DRIFT = 4


class OpenHeight:
    """Flag sustained shallow height changes on a long open walk.

    These could be real grades. Never turn them into a height measurement.
    A change of heading helps reject a single sloping road. The flag belongs
    to the map, not the LIO instance: a lift adds height to a suspect base.
    """

    def __init__(self):
        self.risk = False
        # A turn near the middle of a leg can shorten it enough to clear
        # the history. Try staggered starts, never pool overlapping legs.
        self.windows = [_OpenLegs() for _ in range(4)]
        self.break_walk()

    @property
    def samples(self):
        return self.windows[0].samples

    def break_walk(self):
        self.start = None
        for window in self.windows:
            window.clear()

    def observe(self, t, x, y, z, reach):
        if self.risk:
            return
        sample = (t, x, y, z, reach)
        if not all(map(math.isfinite, sample)):
            self.break_walk()
            return
        if self.samples and not 0 <= t - self.samples[-1][0] <= .6:
            self.break_walk()
        if self.start is None:
            self.start = t
        for i, window in enumerate(self.windows):
            if t - self.start < i * 2.5:
                break
            if window.add(sample):
                self.risk = True
                break


class _OpenLegs:
    """One independent sequence of ten-second open-walk observations."""

    def __init__(self):
        self.samples = deque(maxlen=128)
        self.legs = deque(maxlen=12)

    def clear(self):
        self.samples.clear()
        self.legs.clear()

    def add(self, sample):
        t = sample[0]
        if self.samples:
            dt = t - self.samples[-1][0]
            if dt < 0 or dt > .6:
                self.clear()
            elif dt < .09:
                return
        self.samples.append(sample)
        if t - self.samples[0][0] < 10:
            return
        rows = list(self.samples)
        # Smooth both ends over a stride, sharing the join between legs.
        self.samples = deque(rows[-5:], maxlen=128)
        dx, dy, dz = (median(r[i] for r in rows[-5:]) - median(r[i] for r in rows[:5])
                      for i in (1, 2, 3))
        distance = math.hypot(dx, dy)
        if (len(rows) < 40 or not 7 <= distance <= 22 or abs(dz) > .025 * distance
                or median(r[4] for r in rows) < 11):
            self.legs.clear()
            return
        self.legs.append((dx/distance, dy/distance, distance, dz))
        change = sum(r[3] for r in self.legs)
        if (abs(change) < .8 or sum(r[2] for r in self.legs) < 90
                or abs(change) < .8 * sum(abs(r[3]) for r in self.legs)):
            return
        falling_or_rising = [r for r in self.legs if r[3] * math.copysign(1., change) > .04]
        return (len(falling_or_rising) >= 5 and
                any(a[0]*b[0]+a[1]*b[1] < .5 for a in falling_or_rising for b in falling_or_rising))


class ImuClock:
    """One progress clock for quality, extrapolation and the smoke trace.

    An old packet is not a clock reset. Accept a new epoch only after a
    short, increasing sequence and no progress on the previous clock.
    """

    def __init__(self):
        self.stamp = self.progress = self.broken_at = None
        self.candidate, self.count = None, 0
        self.recovering = None

    def accept(self, t, now):
        if not math.isfinite(t):
            return None
        event = "ok"
        if self.stamp is not None:
            dt = t - self.stamp
            stale = now - self.progress >= IMU_TIMEOUT_MS / 1000
            if dt == 0:
                return None
            if dt < 0:
                if self.candidate == t:
                    return None
                if self.candidate is None or not 0 < t-self.candidate <= 0.2:
                    self.count = 0
                self.candidate = t
                self.count += 1
                if self.count < 3 or not stale:
                    return None
                event = "reset"
            elif stale or dt > 0.2:
                event = "gap"
        self.candidate, self.count = None, 0
        self.stamp, self.progress = t, now
        if event != "ok":
            self.broken_at, self.recovering = now, t
        elif self.recovering is not None and t-self.recovering >= 0.1:
            self.recovering = None
        return event

    def age(self, now):
        return age_ms(now, self.progress) if self.recovering is None else -1

    def continuous(self, now, since):
        return (0 <= self.age(now) < IMU_TIMEOUT_MS
                and (self.broken_at is None or self.broken_at <= since))


class Evidence(NamedTuple):
    # Wire order for ride log q1. Ages in ms, -1 for absent/invalid.
    sight: str
    phase: str
    imu_ms: int
    scan_ms: int
    pose_ms: int
    far: int
    geometry: str
    vertical: int
    tunnel: int
    paced: int          # actual Point-LIO feedback, not a step count or a request
    direction: int
    conflict: int = 0


class Decision(NamedTuple):
    level: str
    reason: str
    horizontal: str = "unknown"
    vertical: str = "unknown"
    heading: str = "unknown"


class PaceUpdate(NamedTuple):
    speed: float
    sigma: float
    reason: str


class WallPace:
    """A causal second opinion on walking speed, never a direction or a stop.

    Use texture shifts only, never the LIO velocity that steps have already
    influenced. Evidence spans at least one entire shift window before a
    moving wall estimate can contribute. Overlapping pairs aren't independent.
    """

    def __init__(self):
        self.wall = deque(maxlen=10)
        self.since = self.last = None

    def observe(self, t, weak, speed):
        if not weak or self.last is None or not 0 < t-self.last < 0.85:
            self.wall.clear()
            self.since = t
        self.last = t if weak else None
        if not weak or speed is None or not math.isfinite(speed) or speed < 0:
            return
        if self.wall and (t-self.wall[-1][0] > LAG_S or (speed < 0.15) != (self.wall[-1][1] < 0.15)):
            self.wall.clear()
        self.wall.append((t, speed))

    def measure(self, t, speed, sigma, gait, evidence):
        # Require an active, directed constraint, not agreement with the
        # resulting LIO velocity. The feedback conflict is display-only.
        e = evidence
        if (e.geometry != "weak" or not e.tunnel or not e.vertical or e.paced != 2
                or not e.direction or decide(e).reason not in ("axis", "conflict")):
            return PaceUpdate(speed, sigma, "guard")
        return self.propose(t, speed, sigma, gait)

    def propose(self, t, speed, sigma, gait):
        base = PaceUpdate(speed, sigma, "base")
        if (speed <= 0 or gait != "walk" or self.last is None or not 0 <= t-self.last < 0.8
                or t-self.since < 5 or not self.wall or not 0 <= t-self.wall[-1][0] < 0.8):
            return base
        recent = [(s, v) for s, v in self.wall if t-s <= 5]
        if len(recent) < 2:
            return base
        if (recent[-1][1] < 0.15 and recent[-1][0]-recent[-2][0] <= 0.8
                and speed > 0.7):
            # Possible marching, stop transition, or a false reflection.
            # Reduce gain only. Motion's existing confirmed stop takes priority.
            return PaceUpdate(speed, max(sigma, 0.45), "disputed")
        if len(recent) < 3 or recent[-1][0]-recent[0][0] < LAG_S:
            return base
        values = [v for _, v in recent]
        wall = median(values)
        spread = max(values)-min(values)
        if not 0.45 <= wall <= 1.85 or spread > 0.25 or abs(wall-speed) > 0.35:
            return base
        # Lower confidence for scattered or ageing matches. Keep the gait
        # dominant and never increase the gain above the original filter's.
        weight = 0.35 * (1-spread/0.35) * (1-(t-recent[-1][0])/1.0)
        correction = max(-0.10, min(0.10, weight*(wall-speed)))
        return PaceUpdate(speed+correction, math.hypot(sigma, wall-speed), "blend")


def horizontal(e):
    """Partial policy also testable on old logs without visibility or Z evidence."""
    if e.geometry == "unknown":
        return "unknown"
    if e.tunnel:
        if e.conflict & SPEED_CONFLICT:
            return "partial"
        # A speed limit alone (3) isn't a velocity measurement. Cadence
        # without direction doesn't locate the wearer either.
        if e.paced == 1:
            return "zero_speed"
        if e.paced == 2 and e.direction:
            return "steps"
        return "partial"
    return "lio" if e.geometry == "strong" and e.paced <= 0 else "partial"


def decide(e):
    """Choose usable sources separately; no synthetic accuracy or global yaw."""
    if e.sight == "blind":
        return Decision("lost", "blind")
    if e.sight == "finding":
        return Decision("recovering", "rejoin")
    if e.phase == "lost":
        return Decision("lost", "no_pose")
    if not 0 <= e.imu_ms < IMU_TIMEOUT_MS:
        return Decision("lost", "imu")
    if not 0 <= e.scan_ms < 600 or e.far < Sight.LOW:
        return Decision("lost", "lidar")
    if e.phase == "lift":
        return Decision("assisted", "lift", "held", "inertial", "gyro")
    if e.phase == "bridge":
        return Decision("recovering", "restart", "unknown", "unknown", "gyro")
    if not 0 <= e.pose_ms < 600:
        return Decision("lost", "no_pose")
    if e.phase == "align":
        return Decision("recovering", "align")
    if e.phase != "normal" or e.sight != "clear":
        return Decision("lost", "unknown")
    if e.geometry == "obstructed":
        return Decision("limited", "obstructed")
    if e.geometry == "settling":
        return Decision("recovering", "settling")
    if e.far < Sight.HIGH:
        return Decision("limited", "sparse")
    xy = horizontal(e)
    if e.tunnel and e.conflict & HEIGHT_CONFLICT:
        return Decision("limited", "height_conflict", xy, "unknown",
                        "unknown" if xy == "unknown" else "relative")
    if e.conflict & HEIGHT_DRIFT:
        return Decision("limited", "height_drift", xy, "unknown",
                        "unknown" if xy == "unknown" else "relative")
    if xy == "unknown":
        return Decision("limited", "geometry")
    z = "lio" if e.vertical else "unknown"
    if e.tunnel:
        if xy == "partial":
            return Decision("limited", "conflict" if e.conflict & SPEED_CONFLICT else "axis", "partial",
                            "weak" if e.vertical else z, "relative")
        return Decision("assisted" if e.vertical else "limited", "axis" if e.vertical else "height",
                        xy, "weak" if e.vertical else z, "relative")
    if xy != "lio":
        return Decision("limited", "geometry", "partial", z, "relative")
    if not e.vertical:
        return Decision("limited", "height", "lio", z, "relative")
    return Decision("tracking", "local", "lio", z, "relative")


class Fusion:
    """Short-lived observations for one LIO instance, accessed under MapFrame.lock."""

    def __init__(self):
        self.geom_t = self.paced_t = None
        self.good = 0
        self.geometry = "unknown"
        self.vertical = self.paced = self.direction = 0
        self.speeds = deque(maxlen=32)
        self.disagreement = 0
        self.walk = WallPace()
        self.view = ViewGuard()
        self.view_state = "clear"

    def visibility(self, t, far, distant, active):
        previous = self.view_state
        state = self.view.add(t, far, distant)
        self.view_state = state if active else "clear"
        if previous == "clear" and self.view_state != "clear":
            # Never reuse old wall speeds, geometry votes or the old
            # feedback window when a fresh scan comes through.
            self.walk = WallPace()
            self.speeds.clear()
            self.geom_t = self.paced_t = None
            self.good = self.disagreement = 0
        return state

    def surfaces(self, t, ratio, up_cells, wall_speed=None):
        # A new strong reading cannot immediately promote an old weak solution.
        if self.view_state != "clear":
            return
        if self.geom_t is None or not 0 < t - self.geom_t < 1.2:
            self.good = 0
            self.disagreement = 0
        self.geom_t = t
        self.vertical = int(up_cells >= WALLS)
        self.disagreement = self.disagreement + 1 if self._disagrees(t, wall_speed) else 0
        if ratio is None or not 0 <= ratio <= 1:
            self.geometry, self.good = "unknown", 0
            return
        self.good = self.good + 1 if ratio > Tunnel.OUT else 0
        self.geometry = "strong" if self.good >= 3 else "weak"

    def _disagrees(self, t, wall_speed):
        """Only demote. Compare a ~2 s texture shift against motion over the
        same window, not an instantaneous speed during a start or stop.
        No reliable texture or a change of pace mode: no vote either way.
        """
        if wall_speed is None or not math.isfinite(wall_speed) or wall_speed < 0:
            return False
        samples = [(s, v) for s, v in self.speeds if 0 <= t-s <= LAG_S]
        if len(samples) < 10 or samples[-1][0] - samples[0][0] < 0.75 * LAG_S:
            return False
        speed = sum(v for _, v in samples) / len(samples)
        return min(speed, wall_speed) < 0.15 and max(speed, wall_speed) > 0.7

    def feedback(self, t, applied, has_direction, speed=None):
        if self.view_state != "clear":
            return
        if (self.paced_t is None or not 0 < t-self.paced_t < 0.4 or self.paced != applied
                or applied not in (1, 2) or speed is None or not math.isfinite(speed)):
            self.speeds.clear()
            self.disagreement = 0
        if applied in (1, 2) and speed is not None and math.isfinite(speed):
            self.speeds.append((t, speed))
        self.paced_t = t
        self.paced = int(applied) if applied in (0, 1, 2, 3) else -1
        self.direction = int(has_direction)

    def sample(self, sight, phase, imu_ms, scan_ms, pose_ms, far, t, tunnel):
        # Geometry and Point-LIO feedback are stamped on the sensor clock.
        # Do not use the last corridor's assistance after a dropout.
        geom = self.geom_t is not None and t is not None and -0.2 <= t - self.geom_t < 1.2
        paced = self.paced_t is not None and t is not None and -0.2 <= t - self.paced_t < 0.6
        geometry = self.geometry if geom else "unknown"
        if self.view_state != "clear":
            geometry = self.view_state
        return Evidence(sight, phase, imu_ms, scan_ms, pose_ms, far if far is not None else -1,
                        geometry, self.vertical if geom else 0, int(tunnel),
                        self.paced if paced else -1, self.direction if paced else 0,
                        int(geom and paced and self.disagreement >= 2))


def age_ms(now, received, skew=0.0):
    """Check both monotonic receipt age and sensor time disagreement."""
    if received is None or not abs(skew) < 60 or not 0 <= now - received < 60:
        return -1
    return int(1000 * max(now - received, abs(skew)))


def quality_for_frame(said, frame, now):
    """The ROS topic is latched. Don't greet a reconnect with an old fix.

    Both clocks here are wall time on the same board, never a browser clock.
    Old producers have no quality field and keep the original protocol.
    """
    if not said or "quality" not in said:
        return None
    at = said.get("t")
    if not isinstance(at, (int, float)) or not -0.1 <= now - at < 3.5:
        return Decision("lost", "stale")._asdict()
    if not frame or said.get("frame") != frame:
        return Decision("lost", "no_pose")._asdict()
    q = said["quality"]
    if not isinstance(q, dict) or not all(isinstance(q.get(k), str) for k in Decision._fields):
        return Decision("lost", "unknown")._asdict()
    return q
