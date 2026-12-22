"""Relative height evidence during a blind walk, for training review only.

An IMU cannot observe a floor number. Even a good-looking displacement can
be a posture change or motion of the sensor on the harness. No matching of
up and down events, endpoint constraints or building-specific floor height.
"""
from collections import deque
import math
from statistics import median, pstdev

import numpy as np


class StairEvidence:
    """Find short, step-supported vertical excursions, without integrating
    height for the whole stay. Input: sensor seconds, upward acceleration
    including gravity in m/s², and whether Paces saw a step at that sample.

    Resample the velocity integral at 20 Hz. For each interval subtract the
    straight line between its endpoint velocities. This removes the unknown
    starting velocity and a constant acceleration bias. It also removes a
    real constant climb if both ends are on stairs; overlapping intervals
    are essential. Different window lengths are checks, not extra flights.
    """

    HZ = 20
    SPANS = range(8, 21)
    # One second of time shifts plus half the longest smoothing window.
    PAD = 44

    def __init__(self, t):
        self.start = self.t = t
        self.v = 0.0
        self.samples = deque([0.0], maxlen=2*self.PAD + max(self.SPANS)*self.HZ + 1)
        self.index = 0
        self.steps = deque()
        self.shock = -math.inf
        self.pending = []
        self.last_end = -math.inf
        self.events = []
        self.lost = False

    def add(self, t, up, step):
        if self.lost:
            return
        dt = t - self.t
        if not 0 <= dt <= 0.05 or not math.isfinite(up):
            self.lost = True
            self.pending.clear()
            return
        elapsed = t - self.start
        if step and (not self.steps or elapsed > self.steps[-1]):
            self.steps.append(elapsed)
        if abs(up - 9.81) > 19.62:
            self.shock = elapsed
        self.v += (up - 9.81)*dt
        self.t = t
        if elapsed*self.HZ < self.index + 1:
            return
        self.index += 1
        self.samples.append(self.v - (up - 9.81)*(elapsed - self.index/self.HZ))
        if self.index % 5 == 0:
            self._check()

    def _check(self):
        end = (self.index - self.PAD)/self.HZ
        while self.steps and self.steps[0] < end - max(self.SPANS):
            self.steps.popleft()
        earliest = max(self.PAD/self.HZ, self.last_end, self.shock)
        if len(self.steps) >= min(self.SPANS) and end - earliest >= min(self.SPANS):
            self._windows(end)
        # Wait for nearby windows to compete before publishing a single event.
        if self.pending and end - self.pending[0][1] >= 6:
            self.flush()

    def _windows(self, end):
        # Two centered moving averages of velocity (1.6 and 2.4 seconds).
        # Their common time axis ends 1.2 s behind the newest sample.
        v = np.asarray(self.samples)
        c = np.cumsum(np.r_[0., v])
        # 33 and 49 samples respectively; trim the shorter filter by 8 at each end.
        sm = np.stack(((c[41:-8] - c[8:-41])/33, (c[49:] - c[:-49])/49), axis=1)
        integral = (np.cumsum(sm, axis=0) - 0.5*sm)/self.HZ
        right = np.arange(len(sm)-41, len(sm), 5)

        def displacement(i, j, seconds):
            return integral[j] - integral[i] - (sm[i]+sm[j])*(0.5*seconds)

        for span in self.SPANS:
            begin = end - span
            if begin < self.PAD/self.HZ or begin < self.last_end or begin < self.shock:
                continue
            steps = [s for s in self.steps if begin < s <= end]
            if not 1.1 <= len(steps)/span <= 2.5:
                continue
            # Check the edges too: a long rest followed by a burst of
            # steps can mimic a descent immediately before a real climb.
            if steps[0]-begin > 1.8 or end-steps[-1] > 1.8:
                continue
            left = right - span*self.HZ
            values = displacement(left, right, span).ravel()
            dz = float(np.median(values))
            if not 1.6 <= abs(dz) <= 4.8:
                continue
            sign = 1 if dz > 0 else -1
            low, high = float(min(values*sign)), float(max(values*sign))
            if low < max(1.1, 0.5*abs(dz)) or high - low > 2.6:
                continue
            gaps = [b-a for a, b in zip(steps, steps[1:])]
            variation = pstdev(gaps)*len(gaps)/(steps[-1]-steps[0])
            if max(gaps) > 1.8 or variation > 0.45:
                continue
            # Reject e.g. stoop/recover, or a false opposite excursion
            # from a window spanning just one end of a real staircase.
            i, j = left[4], right[4]
            mid = (i+j)//2
            halves = [float(np.mean(displacement(a, b, span/2)))*sign for a, b in ((i, mid), (mid, j))]
            if min(halves) < 0.15:
                # A single straight flight need not slow at the midpoint.
                # Removing that real velocity separately from each half
                # erases the climb. Require a smooth, single signed pulse
                # relative to the whole interval instead.
                u = np.linspace(0, 1, j-i+1)
                speed = sm[i:j+1].mean(axis=1)
                speed -= speed[0] + u*(speed[-1]-speed[0])
                model = dz/span * (1-np.cos(2*math.pi*u))
                if np.linalg.norm(speed-model) > 0.20*np.linalg.norm(model):
                    continue
            self.pending.append((begin, end, dz, low, high, len(steps), variation))

    def flush(self):
        """Finish the current cluster (also at exit). Require different
        window lengths, not just repeated hits of the same length."""
        candidates, self.pending = self.pending, []
        if not candidates or self.lost:
            return
        best = max(candidates, key=lambda a: a[3])
        begin, end, dz, _, _, steps, variation = best
        if any(c[2]*dz < 0 for c in candidates):
            return
        nearby = [c for c in candidates if abs(c[0]-begin) <= 4 and abs(c[1]-end) <= 4]
        spans = {round(c[1]-c[0]) for c in nearby}
        # Irregular steps need support beyond immediately adjacent lengths.
        if len(spans) < 2 or len(nearby) < 3 or (variation > 0.25 and max(spans)-min(spans) < 2):
            return
        self.last_end = end
        # Shorter windows can be missing half a flight. Use them to
        # corroborate direction, not to dilute the full displacement.
        peers = [c[2] for c in nearby if round(c[1]-c[0]) == round(end-begin)]
        self.events.append(dict(start=round(begin, 2), end=round(end, 2), dz=round(median(peers), 2),
                                low=round(min(c[3] for c in nearby), 2),
                                high=round(max(c[4] for c in nearby), 2), steps=steps))
