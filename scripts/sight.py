#!/usr/bin/env python3
"""Whether the lidar sees anything, and where the device is once it does again.

In the smoke of a real fire the Mid-360 gets nothing back from beyond its own
blind half metre. Recorded on 2026-12-20, three stays of 88 s, 66 s and 508 s
through one door: a scan holds 20000 points, of which 7000–14000 came back from
0.5 m or further in clear air (never fewer than 1300 there, nor than 1800 in
70 minutes of six earlier walks, lifts lined with polished steel among them),
and in the smoke none — for the whole of the two later stays, and a few
hundred at 1–2 m for seconds at a time in the first. What is left is 350–700
points a scan at 0.1–0.3 m, all round the lidar: the smoke itself. The lidar's
own mark for rain, fog and dust (tag bits 2–3) was set on not one of them, so
there is nothing to sort: a scan sees, or it does not. It goes within a second,
walking through the door, and comes back as fast.

Point-LIO is fed none of those points (its blind is the same 0.5 m), says
nothing while there are none, and what it says once a few come back is not a
pose: that day it left at 11–58 m/s thirteen times and the map was never found
again. So map_frame.py goes by this instead: blind, the pose is held where it
was last seen from and Point-LIO is neither believed nor restarted; seeing
again, Point-LIO is started afresh and its map laid on the one drawn before,
wherever within reach that fits (find_wide).

What cannot be had from this lidar and its IMU is where in the smoke the wearer
is. Steps counted off the accelerometer and turned by the gyro came out 6.5 m,
10 m and 15 m from where the wearer did, after 31 m, 240 m and 31 m walked, and
the gyro's own bias changed by 0.3 °/s in the long stay (100° by its end).
Paces estimates path length, not a bound. The separate training trace in
map_frame.SmokePDR is not used to position the device or to fit the map.
"""

import math
from collections import deque
from statistics import median

import numpy as np

BLIND_M = 0.5          # Point-LIO's own blind (config/mid360.yaml): nearer than this it takes no point


DISTANT_M = 2.0


def range_counts(xyz, *, require_finite=False, count_distant=True):
    """Usable and distant returns. A near curtain can leave many 'usable'
    points while obscuring almost all of the surrounding structure.
    With require_finite, flag any nonfinite squared range for filtering.
    The second count is None when count_distant is disabled."""
    xyz = np.asarray(xyz, np.float32)
    r2 = np.einsum("ij,ij->i", xyz, xyz)
    mask = np.isfinite(r2)
    if not mask.all():
        if require_finite:
            return None
        r2 = r2[mask]
        mask = mask[:len(r2)]
    # The validity mask is no longer needed. Reuse it for each threshold.
    usable = np.count_nonzero(np.greater_equal(r2, BLIND_M**2, out=mask))
    if not count_distant:
        return int(usable), None
    distant = np.count_nonzero(np.greater_equal(r2, DISTANT_M**2, out=mask))
    return int(usable), int(distant)


def far_points(xyz):
    return range_counts(xyz, count_distant=False)[0]


class Sight:
    """Blind or seeing, by how many points of each scan came back from BLIND_M
    or further.

    Blind at fewer than LOW for LOW_SCANS scans running; seeing again at HIGH
    or more for HIGH_SCANS running. Between the two it stays what it was: the
    few hundred points that thin smoke lets through for a second are no view,
    and 1300 in clear air are one. On the recording above this says blind
    0.5–1.5 s after the door each time, and seeing 1 s after the way out, and
    nothing else in between; on the six earlier walks, never blind.

    A lidar covered over (a hand, a bag, laid face down) reads the same, and is
    as blind.
    """

    LOW = 300
    LOW_SCANS = 5
    HIGH = 1500
    HIGH_SCANS = 10
    GAP_S = 1.0        # scans this far apart are not a run of them

    def __init__(self):
        self.blind = False
        self.far = None      # of the last scan
        self.t = None        # its time
        self.since = None    # when it went blind, or came to see again
        self.good_t = None   # the last scan that saw (HIGH or more)
        self.n = 0           # scans running that say the other

    def add(self, t, far):
        """A scan at t with `far` points from BLIND_M on. Returns "blind" or
        "sees" when that changes, else None."""
        if not math.isfinite(t) or t == self.t:
            return None   # retransmission, not another observation
        if self.t is not None and not 0.0 < t - self.t < self.GAP_S:
            self.n = 0
        self.t, self.far = t, far
        if far >= self.HIGH:
            self.good_t = t
        if self.blind:
            self.n = self.n + 1 if far >= self.HIGH else 0
            if self.n >= self.HIGH_SCANS:
                self.blind, self.n, self.since = False, 0, t
                return "sees"
        else:
            self.n = self.n + 1 if far < self.LOW else 0
            if self.n >= self.LOW_SCANS:
                self.blind, self.n, self.since = True, 0, t
                return "blind"
        return None


class ViewGuard:
    """Loss and reacquisition of distant support, independent of Sight.

    A nearby wall, people and spray can all produce this pattern. Do not
    infer a cause, restart the lidar, or declare blindness from it.
    """

    def __init__(self):
        self.history = deque(maxlen=30)
        self.last = None
        self.bad = self.good = 0
        self.since = None
        self.state = "clear"

    def add(self, t, far, distant):
        if not math.isfinite(t) or t == self.last:
            return self.state
        if self.last is not None and not 0 < t-self.last < 0.6:
            if t < self.last:
                self.history.clear()
            self.state, self.bad, self.good = "settling", 0, 0
        self.last = t
        # Freeze the baseline during a collapse. A persistent near occluder
        # must not gradually become the reference for a good scan.
        previous = median(self.history) if len(self.history) >= 10 else 0
        collapse = previous >= 1000 and distant < min(previous*0.25, far*0.20)
        # A smaller room can provide enough new structure even if the
        # previous open-space baseline is no longer attainable.
        if distant >= 500 and distant >= 0.10*far:
            collapse = False
        if self.state != "clear" and distant < 100:
            collapse = True
        # Sparse open-air scans can consist almost entirely of distant
        # returns. Already marked 'sparse' by decide; no extra hold there.
        sparse = far < Sight.HIGH and (distant < 1000 or self.state != "clear")
        if sparse or collapse:
            self.bad += 1
            self.good = 0
            if self.bad >= 3 or far < Sight.LOW or self.state != "clear":
                self.state = "obstructed"
        else:
            self.bad = 0
            if not self.good:
                self.since = t
            self.good += 1
            if self.state != "clear":
                self.state = "settling"
                if self.good >= Sight.HIGH_SCANS and t-self.since >= 0.85:
                    self.state = "clear"
            if self.state == "clear":
                self.history.append(distant)
        return self.state


class Paces:
    """Steps, counted off the accelerometer, and how far they went.

    The length of the accelerometer's reading swings once a step. A fast
    average of it (0.08 s) less a slow one (1 s): a step is counted each time
    that comes up through +SWING having been under -SWING, not within
    APART_S of the last. A step's length goes by how hard it swung, as found
    against the lidar in the clear air of the recording above: 0.97 · (swing
    in g)^0.6 m, between 0.1 and 0.8 m — 0.68 m at a brisk walk, 0.25–0.4 m
    groping about.

    Good for how far was walked, not for where to (see the module).
    Against the lidar in the clear air of that day: 40 m for 37 m at a
    walk; 77 m for 62 m and 14 m for 8 m with much standing about and
    turning on the spot. It can also miss crawling or being carried. In the three
    stays it made 65, 78 and 594 steps, 28 m, 30 m and 237 m.
    """

    G = 9.81
    SWING = 0.04 * G
    APART_S = 0.3
    FAST_S = 0.08
    SLOW_S = 1.0

    def __init__(self):
        self.n = 0           # steps so far
        self.m = 0.0         # and metres
        self.t = None
        self.fast = self.slow = None
        self.armed = False
        self.last = -1e9
        self.hi = self.lo = 0.0

    def add(self, t, a):
        """The length of an accelerometer sample at t, m/s²."""
        dt = t - self.t if self.t is not None else 0.0
        self.t = t
        if self.fast is None or not 0.0 <= dt < 0.2:
            self.fast = self.slow = a     # the first, or samples lost
            self.armed, self.hi, self.lo = False, 0.0, 0.0
            return
        fast = dt / self.FAST_S
        slow = dt / self.SLOW_S
        self.fast += (1.0 if fast > 1.0 else fast) * (a - self.fast)
        self.slow += (1.0 if slow > 1.0 else slow) * (a - self.slow)
        s = self.fast - self.slow
        if s > self.hi:
            self.hi = s
        if s < self.lo:
            self.lo = s
        if s < -self.SWING:
            self.armed = True
        if self.armed and s > self.SWING and t - self.last > self.APART_S:
            self.n += 1
            self.m += min(0.8, max(0.1, 0.97 * ((self.hi - self.lo) / self.G) ** 0.6))
            self.armed, self.last, self.hi, self.lo = False, t, s, s


def _size(n):
    """The next size at or over n that the FFT is quick at (2^a 3^b 5^c)."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def find_wide(old_xy, new_xy, pivot, reach_m, view_m=16.0, cell=0.4, step_deg=3.0, most=4,
              apart_deg=10.0, apart_m=2.0):
    """Where wall points seen now could lie on the walls drawn before, looked
    for all the way round and as far as reach_m: [(share, yaw rad about pivot,
    dx, dy), …], best first, at most `most` of them and no two within
    apart_deg and apart_m of one another.

    old_xy (n, 2): the walls drawn before. new_xy (m, 2): those seen now,
    by a device at pivot (x, y), in the same frame but laid there by guess —
    the device may be reach_m from where it is taken to be, and facing any
    way. Of the new ones only those within view_m of the device are gone by.
    share: how much of what is seen now lands on what was drawn, 0–1, on a
    grid of `cell` m, which is coarse: a place found here is looked at again
    on a finer one (map_frame.find_floor) before it is believed.

    Both are laid on grids about pivot and correlated at every heading
    step_deg apart, every shift at once by the FFT. Before skipping empty
    rows and suppressing nearby peaks the full search on an A55 took
    4.3 s at a reach of 50 m (120 headings on a grid of 360 × 360), 1.6 s at
    30 m and 0.5 s at 10 m; numpy lets go of the interpreter meanwhile (a
    200 Hz callback beside it ran 6 ms late at worst).
    """
    pivot = np.asarray(pivot, np.float64)[:2]
    new = np.asarray(new_xy, np.float64) - pivot
    new = new[np.hypot(new[:, 0], new[:, 1]) < view_m]
    old = np.asarray(old_xy, np.float64) - pivot
    half = reach_m + view_m + cell
    old = old[(np.abs(old) < half).all(axis=1)]
    if not len(new) or not len(old) or most < 1:
        return []
    n = _size(int(math.ceil(2 * half / cell)) + 2)
    mid = n // 2
    # A rotated observation never leaves the view circle. Skip the empty
    # rows in the first FFT pass, padding to n in the second pass. Move
    # the reference origin by the same amount to preserve all shifts.
    band = min(mid, math.ceil(view_m / cell) + 1)

    def grid(xy, rows, origin):
        # Both inputs have already been clipped, with a spare cell.
        ij = np.floor(xy / cell).astype(np.intp)
        g = np.zeros((rows, n), np.float32)
        g[ij[:, 0] + origin, ij[:, 1] + mid] = 1
        return g

    a = grid(old, n, mid)
    # A cell either way counts half: a wall is on the edge between two as often as not.
    near = np.maximum.reduce([a, np.roll(a, 1, 0), np.roll(a, -1, 0), np.roll(a, 1, 1), np.roll(a, -1, 1)])
    fa = np.fft.rfft2(np.roll(a + near, band - mid, axis=0))  # integer weights 2 and 1
    m = int(reach_m / cell)
    idx = np.arange(-m, m + 1)
    shifts = idx * cell
    # No further than reach_m in all, not reach_m each way.
    within = np.hypot(shifts[:, None], shifts[None, :]) <= reach_m + cell
    radius = min(2 * m, math.ceil(apart_m / cell))
    d = np.arange(-radius, radius + 1)
    di, dj = np.nonzero(np.hypot(d[:, None], d[None, :]) * cell <= apart_m + 1e-9)
    di, dj = di - radius, dj - radius
    found = []
    for deg in np.arange(0.0, 360.0, step_deg):
        th = math.radians(deg)
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        b = grid(new @ rot.T, 2 * band, band)
        total = float(b.sum())
        fb = np.fft.rfft2(b, s=(n, n), axes=(0, 1))
        partial = np.fft.ifft(fa * np.conj(fb), axis=0)
        corr = np.take(np.fft.irfft(partial[idx], n=n), idx, axis=1)
        np.rint(corr, out=corr)  # restore exact votes before comparing tied locations
        corr[~within] = 0.0
        # Suppress neighbours *before* spending the next candidate slot.
        # Otherwise one broad peak can hide a second wing at the same yaw.
        for _ in range(most):
            i, j = divmod(int(corr.argmax()), len(idx))
            if corr[i, j] <= 0:
                break
            found.append((float(corr[i, j]) / (2 * total), th, float(shifts[i]), float(shifts[j])))
            ii, jj = i + di, j + dj
            ok = (ii >= 0) & (ii < len(idx)) & (jj >= 0) & (jj < len(idx))
            corr[ii[ok], jj[ok]] = 0
    found.sort(reverse=True)
    out = []
    for f in found:
        if all(abs((f[1] - o[1] + math.pi) % (2 * math.pi) - math.pi) > math.radians(apart_deg)
               or math.hypot(f[2] - o[2], f[3] - o[3]) > apart_m + 1e-9 for o in out):
            out.append(f)
            if len(out) >= most:
                break
    return out
