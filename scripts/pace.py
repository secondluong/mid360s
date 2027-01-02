"""What the wearer's steps say of his speed, for Point-LIO where the lidar does not.

In a tunnel nothing the lidar sees says how far along it the device is
(scripts/tunnel_hold.hpp, built into Point-LIO). The steps do, roughly: a
wearer who takes none stands where he stood, and one walking evenly goes a
stride each step. map_frame.py counts the steps (sight.Paces), asks here what
they say and sends it to Point-LIO ten times a second, with whether the
scans are a tunnel's (tunnel.py).

  Pace     from the moments steps were counted at: standing (no step for
           STILL_S), walking (steps one after another at a walk's rate: a
           stride each), or neither, when all that is said is the most a
           wearer on foot can make.
  Stride   learned from Point-LIO where geometry holds the pose, or from
           independent reflectivity matches in a tunnel. STRIDE_M until then.

What it is not: a wearer carried (a vehicle, a trolley) takes no steps and
goes; in a tunnel he is then held where he was. And a stride is a stride of
this walk, good to some 5 % while he walks as he did where it was learned
and to 10–15 % where it never was: nine recorded walks had medians of 0.52
(groping through smoke), 0.55, 0.60, 0.62, 0.66, 0.67, 0.68, 0.69 and 0.71 m,
each within ±6 % of its own median from one ten seconds to the next.
"""

import collections
import math

STRIDE_M = 0.70          # m a step until the lidar has shown the wearer's own: steady walking in the tunnel of 2026-12-21 was 0.69-0.71
STRIDE_RANGE_M = (0.45, 0.85)


def _median(v):
    s = sorted(v)
    return s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])


class Shake:
    """Standard deviation of acceleration magnitude over 0.5 s at 200 Hz."""

    N = 100

    def __init__(self):
        self.a = collections.deque()
        self.sum = self.sq = 0.0

    def add(self, a):
        self.a.append(a)
        self.sum += a
        self.sq += a * a
        if len(self.a) > self.N:
            old = self.a.popleft()
            self.sum -= old
            self.sq -= old * old

    @property
    def now(self):
        """Keep every IMU sample, but compute deviation only when read."""
        n = len(self.a)
        if not n:
            return 0.0
        variance = self.sq / n - (self.sum / n) ** 2
        return math.sqrt(variance) if variance > 0.0 else 0.0


class Pace:
    """Standing, walking or neither, from when the steps came.

    step(t) for each step counted; say(t, shake) gives (speed, sigma, most):
    the speed over the ground in m/s, or -1 when the steps do not say; how
    good it is; and the most it can be whatever he is doing.

    A walk is WALK_STEPS steps or more with no pause among them, at a
    walk's rate. The rate is taken over two steps at a time, the median of
    those: a wearer's left step and right are not alike with the device on
    one side of him (0.43 and 0.63 s, turn about, on the walk through the
    tunnel), and one step in forty is not counted.
    """

    STILL_S = 2.0            # no step for this long: standing
    STILL_SHAKE = 0.6        # m/s², map_frame's Shake: under it the device is at rest as well
    STILL_SIGMA = (0.1, 0.3)  # m/s: at rest, and handled where he stands
    PAUSE_S = 1.5            # no step for this long: what came before is another walk
    WALK_STEPS = 5           # steps before it is a walk
    KEPT_STEPS = 9           # steps the rate is taken over
    STEP_S = (0.4, 0.85)     # a walk: 1.2–2.5 steps a second
    LATE = 2.5               # no step for this many steps' time: no longer a walk
    WALK_SIGMA = 0.3         # m/s: a stride is not known better, and the device swings with him
    MOST = 3.0               # m/s on foot, carrying the kit
    MOST_STRIDE = 0.9        # m: and no more than steps this long, as many as there were
    MOST_OVER_S = 2.0        # in the last two seconds,
    MOST_SPARE = 0.3         # m/s, and this
    LOOSE_SIGMA = 0.5

    def __init__(self, stride=STRIDE_M):
        self.stride = stride
        self.at = collections.deque(maxlen=self.KEPT_STEPS)
        self.t0 = None
        self._median_period = None
        self.run_at = None

    def step(self, t, shake=0.0):
        if self.at and not 0.0 <= t - self.at[-1] <= self.PAUSE_S:
            self.at.clear()
            self.run_at = None
        self.at.append(t)
        self._median_period = None
        # A veto on blending only: missed steps can bring the median period back
        # into walking range. Impact alone is not a run.
        if len(self.at) >= 4 and t-self.at[-4] < 1.26 and shake > 2.4:
            self.run_at = t

    def possible_run(self, t):
        """High cadence and impact, not a speed measurement."""
        return self.run_at is not None and 0 <= t-self.run_at < 1.5

    def gait(self, t, shake, speed):
        """Describe the IMU given the current pace estimate.

        Test regularity over pairs of steps: the left and right intervals
        of a shoulder-mounted sensor need not be equal.
        """
        if self.possible_run(t):
            return "fast"
        if speed == 0:
            return "quiet" if shake < self.STILL_SHAKE else "handling"
        if speed < 0 or len(self.at) < 6:
            return "irregular"
        at = list(self.at)
        pairs = [(b-a)/2 for a, b in zip(at, at[2:])]
        period = _median(pairs)
        if (t-at[-1] > 1.5*period or abs(pairs[-1]-period) > 0.20*period
                or _median([abs(p-period) for p in pairs]) > 0.12*period):
            return "irregular"
        return "walk"

    def period(self, t):
        """Recent seconds per step, independent of any assumed stride."""
        if len(self.at) < self.WALK_STEPS:
            return None
        # Between steps only the median is fixed; recency changes at each query.
        if self._median_period is None:
            at = list(self.at)
            self._median_period = _median([b - a for a, b in zip(at, at[2:])]) / 2.0
        each = self._median_period
        if self.STEP_S[0] <= each <= self.STEP_S[1] and 0 <= t - self.at[-1] <= self.LATE * each:
            return each
        return None

    def say(self, t, shake):
        if self.t0 is None:
            self.t0 = t
        since = t - (self.at[-1] if self.at else self.t0)
        if since < 0.0:          # the clock went back: a new recording
            self.at.clear()
            self._median_period = None
            self.t0, since = t, 0.0
        if since > self.STILL_S:
            return 0.0, self.STILL_SIGMA[0 if shake < self.STILL_SHAKE else 1], self.MOST
        each = self.period(t)
        if each is not None:
            return self.stride / each, self.WALK_SIGMA, self.MOST
        lately = sum(1 for a in self.at if t - a <= self.MOST_OVER_S)
        return -1.0, self.LOOSE_SIGMA, min(self.MOST, self.MOST_STRIDE * lately / self.MOST_OVER_S + self.MOST_SPARE)


class GaitProfile:
    """Protect walking calibration, never infer a velocity from posture.

    Compare travel and local up in the *sensor's* axes, not the building's.
    The reference is the first sustained straight walk, not a known body
    heading. A rear-facing mounting or a turn with the wearer is fine.
    """

    VETO = {"fast", "vertical", "steps_no_travel", "reverse", "sideways", "oblique", "tilted"}

    def __init__(self):
        self.reference = None
        self.training = []
        self.pending = collections.deque(maxlen=64)
        self.start = self.last = self.confirmed = None
        self.state = "unknown"

    @staticmethod
    def _dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    @staticmethod
    def _unit(v):
        size = math.sqrt(sum(x*x for x in v))
        return tuple(x/size for x in v) if size > 1e-6 else None

    def observe(self, t, xyz, rotation, steps, shake, fast, trusted):
        """At accepted pose rate. Return a completed two-second observation
        or None. Loss of independent geometry invalidates the entire window.
        """
        if self.last is not None and (t <= self.last or t-self.last > 0.5):
            self.start = None
            self.training.clear()
            self.state = "unknown"
            if t <= self.last:
                self.reference = self.confirmed = None
        self.last = t
        if self.confirmed is not None and t-self.confirmed > 180:
            self.reference = self.confirmed = None
            self.state = "unknown"
        if not trusted:
            self.start = None
            self.training.clear()
            self.state = "unknown"
            return None
        if self.start is None:
            self.start = (t, xyz, rotation, steps)
            self.path, self.peak, self.fast = 0., 0., False
            self.prev = xyz
        self.path += math.hypot(xyz[0]-self.prev[0], xyz[1]-self.prev[1])
        self.prev = xyz
        self.peak, self.fast = max(shake, self.peak), self.fast or fast
        t0, origin, rot, n0 = self.start
        if t-t0 < 2:
            return None
        self.start = None
        dx, dy, dz = (a-b for a, b in zip(xyz, origin))
        d, n = math.hypot(dx, dy), steps-n0
        self.state = self._classify(t, dx, dy, dz, d, n, rot, rotation)
        if self.state != "learning":
            self.training.clear()
        return self.state, n, d, dz

    def train(self, stride, t, xyz, rotation, steps, shake, fast, trusted):
        """Delay delivery to Stride until the entire window is known.
        A late change of posture must also veto the beginning of that window.
        """
        if not trusted or self.last is None or not 0 < t-self.last <= 0.5:
            self.pending.clear()
            stride.w = None
        result = self.observe(t, xyz, rotation, steps, shake, fast, trusted)
        if trusted:
            self.pending.append((t, xyz[0], xyz[1], steps))
        if result is not None:
            if self.state in self.VETO:
                stride.w = None
            else:
                # Lack of a directional reference is not evidence against
                # walking. The original 10 s straightness/step gates remain.
                for row in self.pending:
                    stride.add(*row, True)
            self.pending.clear()
        return result

    def _classify(self, t, dx, dy, dz, d, n, first, last):
        if abs(dz) > 0.4:
            return "vertical"
        if d < 0.25 and self.path < 0.9:
            if n >= 3:
                return "steps_no_travel"
            return "quiet" if n == 0 and self.peak < Pace.STILL_SHAKE else "handling"
        if self.fast or n >= 6:
            return "fast"
        up = self._unit([a+b for a, b in zip(first[2], last[2])])
        if not up:
            return "unknown"
        if self.reference and self._dot(up, self.reference[1]) < math.cos(math.radians(35)):
            return "tilted"
        if d < 1.2 or d > 3.6 or not 3 <= n <= 5 or d < 0.85*self.path:
            return "irregular"
        if any(self._dot(a, b) < math.cos(math.radians(25)) for a, b in zip(first, last)):
            return "turn"
        # Rows of the body-to-map rotation express the map axes in the body.
        forward = self._unit([dx*(first[0][i]+last[0][i])+dy*(first[1][i]+last[1][i])
                              for i in range(3)])
        if not forward:
            return "unknown"
        if self.reference is None:
            if any(self._dot(f, forward) < 0.94 or self._dot(u, up) < 0.94 for f, u in self.training):
                self.training.clear()
            self.training.append((forward, up))
            if len(self.training) < 3:
                return "learning"
            self.reference = tuple(self._unit([sum(col) for col in zip(*vectors)])
                                   for vectors in zip(*self.training))
        agreement = self._dot(forward, self.reference[0])
        if agreement < -0.8:
            return "reverse"
        if abs(agreement) < 0.5:
            return "sideways"
        if agreement < 0.85:
            return "oblique"
        self.confirmed = t
        return "walk"


class Stride:
    """How long the wearer's steps are, by Point-LIO where the lidar holds it.

    add(t, x, y, steps, held) with each pose: the steps counted so far, and
    whether the pose is to be believed (not in a tunnel, not carried on
    without Point-LIO). Every WINDOW_S of walking straight and evenly gives
    one length, the way made good over the steps taken; .m is the median of
    the last KEPT of them, once there are FIRST.
    """

    WINDOW_S = 10.0
    STEPS = 14               # in a window: walking all of it
    STRAIGHT = 0.85          # made good, of the path
    KEPT = 9
    FIRST = 3

    def __init__(self):
        self.m = STRIDE_M
        self.found = collections.deque(maxlen=self.KEPT)
        self.w = None
        self.matches = collections.deque(maxlen=15)
        self.calibrated = False

    def match(self, t, speed, period):
        """Independent wall travel / cadence. Count each two-second
        interval at most once; a few false matches must not set a stride."""
        # The markers are a fallback for starting inside a tunnel. Do not
        # replace an already measured stride at every change of scenery.
        if self.calibrated or len(self.found) >= self.FIRST:
            return
        if self.matches and (t < self.matches[-1][0] or t - self.matches[-1][0] > 60):
            self.matches.clear()
        if speed is None or period is None or (self.matches and t - self.matches[-1][0] < 2.0):
            return
        each = speed * period
        if not STRIDE_RANGE_M[0] <= each <= STRIDE_RANGE_M[1]:
            return
        self.matches.append((t, each))
        # A few cm of natural variation between stretches must not change
        # the distance scale halfway through a walk. Allow for scatter too.
        if len(self.matches) == self.matches.maxlen:
            mid = _median([m for _, m in self.matches])
            mad = _median([abs(m - mid) for _, m in self.matches])
            if mad <= 0.05:
                self.calibrated = True
                if abs(self.m - mid) >= max(0.05, 2.5 * mad):
                    self.m = mid

    def add(self, t, x, y, steps, held):
        w = self.w
        if w is None or not held or not 0.0 <= t - w["t"] < 1.0:
            self.w = {"t0": t, "t": t, "x0": x, "y0": y, "x": x, "y": y, "n0": steps, "path": 0.0} if held else None
            return
        w["path"] += math.hypot(x - w["x"], y - w["y"])
        w["t"], w["x"], w["y"] = t, x, y
        if t - w["t0"] < self.WINDOW_S:
            return
        n, made = steps - w["n0"], math.hypot(x - w["x0"], y - w["y0"])
        self.w = None
        if n >= self.STEPS and made >= self.STRAIGHT * w["path"]:
            each = made / n
            if STRIDE_RANGE_M[0] <= each <= STRIDE_RANGE_M[1]:
                self.found.append(each)
                if len(self.found) >= self.FIRST:
                    self.m = _median(self.found)
                    self.matches.clear()
