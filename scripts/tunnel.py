"""Whether the lidar is in a tunnel: held across it, and not along.

A lidar's scan holds the pose against each surface it sees, the way that
surface faces. In rooms and corridors with doors, corners and ends in view
they face all ways. In a tunnel they face across it and up and down, none
along it: Point-LIO's pose is free to slide that way, and on the walk
recorded in one (2026-12-21) it did, by tens of metres (map_frame.py,
on_scan; scripts/tunnel_hold.hpp for what is done about it).

  faces   the points of a scan, levelled, in cells of CELL m: the way each
          cell's points lie flat to.
  held    those ways summed level as n·nᵀ: how much the scan holds the pose
          along the way it holds it least, against the way it holds it most.
  Tunnel  the median of that over the last scans looked at: a tunnel under
          IN, out of it over OUT.

Not by what Point-LIO makes of its own matches: the planes it fits to five
neighbours in its map face every way on a rough wall, and summed the same
way came to 0.7–0.8 in that tunnel, as well held as a room.

Measured, every fifth scan (two a second): in the tunnel 0.03 at the median
and under 0.05 in four scans of five, 0.11–0.2 where it widens at its far
end; on two recorded walks through buildings (2026-12-16, 2026-12-20) 0.49
and 0.64 at the median and under 0.05 in one scan of thirty. By the median
of five, IN and OUT as below: in a tunnel for 91 % of the tunnel walk (it
was 90 % with 0.05 and 0.10, and the pose slid where the tunnel bends and
is 12 m wide, at 0.06–0.08), and for 2.9 % and 2.6 % of the two in
buildings, six and eleven stretches of a few seconds, down corridors whose
ends are out of sight. There the steps' word does no harm: laid on a
filter the lidar does hold, it is outweighed.
"""

import collections
import math
from statistics import median

import numpy as np

CELL = 1.0        # m
LEAST = 5         # points in a cell for its surface to count
FLAT_M = 0.05     # they lie within this of a plane,
WIDE_M = 0.1      # and are spread at least this much across it
WALLS = 4.0       # cells' worth of surface facing the best-held way: under this a scan says nothing
NEAR_M = 0.5      # nearer than this is the wearer


def faces(xyz, cell=CELL, least=LEAST):
    """Which way the surfaces in a scan face: (n, 3) unit normals, one for
    each cell of `cell` m whose points, `least` or more, lie flat."""
    if not len(xyz):
        return np.zeros((0, 3))
    ijk = np.floor(xyz / cell).astype(np.int64) + (1 << 20)
    key = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ok = cnt >= least
    if not ok.any():
        return np.zeros((0, 3))
    m = len(cnt)
    x = xyz.astype(np.float64)
    mean = np.stack([np.bincount(inv, x[:, c], m) for c in range(3)], 1) / cnt[:, None]
    d = x - mean[inv]
    cov = np.empty((m, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            cov[:, a, b] = cov[:, b, a] = np.bincount(inv, d[:, a] * d[:, b], m) / cnt
    w, v = np.linalg.eigh(cov[ok])
    flat = (w[:, 0] < FLAT_M ** 2) & (w[:, 1] > 4 * w[:, 0]) & (w[:, 1] > (WIDE_M * cell) ** 2)
    return v[flat, :, 0]


def held(normals):
    """(ratio, axis): how well the surfaces facing `normals` hold the pose
    level along the way they hold it least, against the way they hold it
    most, 0–1; and that way, rad. (None, 0.0) where too little is seen to say."""
    if not len(normals):
        return None, 0.0
    h = normals[:, :2].T @ normals[:, :2]
    w, v = np.linalg.eigh(h)
    if w[1] < WALLS:
        return None, 0.0
    return max(0.0, float(w[0] / w[1])), math.atan2(v[1, 0], v[0, 0])


def scan_faces(xyz, rot):
    """Normals in Point-LIO's frame, without the wearer."""
    far = xyz[np.einsum("ij,ij->i", xyz, xyz) > NEAR_M ** 2]
    return faces(far @ np.asarray(rot).T)


def scan_held(xyz, rot):
    return held(scan_faces(xyz, rot))


class Tunnel:
    """In a tunnel or not, by the scans looked at lately.

    add(ratio) with held()'s ratio for each, None where it said nothing;
    .inside after. .median is the last SCANS' median, 1.0 until there are
    that many; .sure whether every one of them said something.
    """

    IN = 0.08
    OUT = 0.15
    SCANS = 5

    def __init__(self):
        self.inside = False
        self.median = 1.0
        self.sure = False
        self.last = collections.deque(maxlen=self.SCANS)

    def add(self, ratio):
        self.last.append(ratio)
        if len(self.last) == self.SCANS:
            self.median = sorted(1.0 if r is None else r for r in self.last)[self.SCANS // 2]   # nothing seen is no tunnel
            self.sure = None not in self.last
            if self.median < self.IN:
                self.inside = True
            elif self.median > self.OUT:
                self.inside = False
        return self.inside


class HeightCheck:
    """Report a local height inconsistency, never a translation or a floor.

    Repeated passes can run in either direction. The projected separation
    retains grade, step height and sideways slope. Neither raw Z nor the
    assumption that a route is closed is a reference altitude.
    """

    def __init__(self):
        self.votes = collections.deque(maxlen=3)
        self.conflict = False
        self.observation = None

    def observe(self, t, xyz, up, height, ref, delta, confirmed):
        # Same raw frame, >=30 s apart, already selected by ReturnHeight.
        # Opposite sidewalks can be further apart, but only allow that
        # with an already validated sequence of reverse matches.
        radius, vertical = (6, 0.7) if confirmed else (3, 0.4)
        dz = float(delta @ ref[4:7])
        here = float(delta @ up)
        if not (np.linalg.norm(delta) <= radius and abs(dz) <= vertical and abs(here) <= vertical
                and up @ ref[4:7] >= math.cos(math.radians(2))):
            return
        error = float(height - ref[7] - (dz + here)/2)
        self.observation = (float(t-ref[0]), dz, here, error)
        votes = self.votes
        if votes and (not 0 < t-votes[-1][0] <= 2.5 or abs(ref[0]-votes[-1][1]) > 5):
            votes.clear()
        # Copy only the few coordinates needed, not a view of all history.
        votes.append((t, ref[0], tuple(xyz), tuple(ref[1:4]), error))
        if len(votes) < 3:
            return
        a, b, c = votes
        d, old = np.subtract(c[2], a[2]), np.subtract(c[3], a[3])
        length, prior = np.linalg.norm(d), np.linalg.norm(old)
        if ((c[1]-b[1])*(b[1]-a[1]) <= 0 or min(length, prior) < 2
                or d @ old < 0.85*length*prior):
            return   # stationary, repeated reference or crossing passages
        errors = [v[4] for v in votes]
        if min(errors) >= 0.6 or max(errors) <= -0.6:
            self.conflict = True
        elif max(map(abs, errors)) <= 0.25:
            self.conflict = False


class ReturnHeight:
    """Limit differential levelling drift on a sustained reverse traversal.

    Only compare points of the SAME Point-LIO instance. Its raw map may
    curl through many degrees, but nearby points share the same local up.
    Project the separation onto that up, rather than imposing a flat floor
    or assuming the two sides of the tunnel are at the same height.
    """
    def __init__(self):
        self.track = collections.deque(maxlen=1800)  # ~30 min at 1 Hz
        self.matches = collections.deque(maxlen=6)
        self.since = None
        self.last = None
        self.rate = 0.0
        # One-shot evidence for the offline graph. Never fed back to LIO.
        self.keyframe = False
        self.link = None
        self.check = HeightCheck()

    def add(self, t, point, up, height):
        """Return a small vertical translation for the entire map transform."""
        self.keyframe = False
        self.link = None
        self.check.observation = None
        dt = t-self.last if self.last is not None else 0.0
        self.last = t
        if not 0 < dt < 0.5:
            self.matches.clear()
            self.check.votes.clear()
            if dt <= 0 or dt > 10:
                self.check = HeightCheck()
            self.rate = 0.0
            self.since = t
            # The far end can widen briefly, interrupting tunnel mode.
            # Beyond a minute only keep a turn near where we lost it.
            if dt <= 0 or dt > 90 or (dt > 60 and math.dist(point, self.track[-1][1:4]) > 15):
                self.track.clear()
        if not self.track or t-self.track[-1][0] >= 1.0:
            self.keyframe = True
            xyz = np.asarray(point)
            self.rate = self._rate(t, xyz, np.asarray(up), height)
            self.track.append((t, *point, *up, height))
        return self.rate * dt if 0 < dt < 0.5 else 0.0

    def _rate(self, t, xyz, up, height):
        if not self.track or t-self.since < 4 or t-self.track[0][0] < 35:
            return 0.0
        history = np.asarray(self.track)
        past = history[(history[:, 0] < t-30) & (history[:, 0] >= t-1800)]
        if len(past) < 5:
            return 0.0
        delta = xyz-past[:, 1:4]
        dist2 = np.einsum('ij,ij->i', delta, delta)
        j = int(dist2.argmin())
        if dist2[j] > 6**2:
            return 0.0
        rate = self._reverse(t, xyz, up, height, past[j-3:j+1], delta[j]) if j >= 3 else 0.0
        self.check.observe(t, xyz, up, height, past[j], delta[j], self.link is not None)
        return rate

    def _reverse(self, t, xyz, up, height, window, delta):
        ref = window[-1]
        a, b = ref[1:4]-window[0, 1:4], xyz-self.track[-3][1:4]
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        if (ref[0]-window[0, 0] > 4.5 or t-self.track[-3][0] > 4.5 or
                min(la, lb) < 2 or a @ b > -0.94*la*lb):
            return 0.0
        # Reject stacked passages, different local verticals and approaches
        # to a dead end (closest point is along rather than across the way).
        dz = delta @ ref[4:7]
        error = ref[7] + dz - height
        if (abs(dz) > 0.7 or abs(error) > 3.5 or abs(delta @ a) > 1.5*la
                or up @ ref[4:7] < math.cos(math.radians(2.0))):
            return 0.0
        hits = self.matches
        if hits and (t-hits[-1][0] > 2.5 or not -5 <= ref[0]-hits[-1][1] <= 0.1):
            hits.clear()
        hits.append((t, ref[0], error))
        if len(hits) < 5 or hits[0][1]-ref[0] < 3:
            return 0.0
        errors = [h[2] for h in hits]
        if max(errors)-min(errors) > 0.55:
            return 0.0
        # Keep even a small residual: discarding agreements would bias
        # the graph towards the largest corrections. dz is NOT zero when
        # the return sidewalk or the longitudinal grade is different.
        self.link = (ref[0], float(dz))
        return self._correction(errors)

    @staticmethod
    def _correction(errors):
        """Follow repeatable bias, not the wearer's vertical oscillation.
        Ignore a small offset when its sign is lost in local scatter."""
        residual = median(errors)
        scatter = median([abs(e-residual) for e in errors])
        if abs(residual) < max(0.10, 2*scatter):
            return 0.0
        return max(-0.04, min(0.04, residual/10))


# Along an otherwise featureless tube, paint, joints and reflectors can
# distinguish one stretch from the next. Never use Point-LIO's translation
# to find them: it already includes the very steps we are checking.
BIN_M = 0.10
SEARCH = 40                    # ±4 m in two seconds
LAG_S = 2.0


def _profiles(xyz, r, axis):
    """Unroll the tunnel into strips, indexed by distance down its axis.

    Separate very bright returns from ordinary wall texture. In the latter
    subtract the local mean (angle of incidence). Keep a second copy
    without the patch abreast of the scanner: a bright spot follows it.
    """
    across = np.cross([0., 0., 1.], axis)
    across /= np.linalg.norm(across)
    along, y, z = (xyz @ np.stack((axis, across, np.cross(axis, across))).T).T
    radius2 = y*y + z*z
    wall = (radius2 > 1.5**2) & (radius2 < 12**2)
    angle = (np.arctan2(z, y) + np.pi) / (2 * np.pi)

    def cells(mask, strips, half, weights=None):
        i = (angle[mask] * strips).astype(int) % strips
        j = np.floor(along[mask] / BIN_M).astype(int) + half
        return np.bincount(i * (2 * half) + j, weights, minlength=strips * 2 * half).reshape(strips, -1)

    bright = cells(wall & (np.abs(along) < 24) & (r > 165), 8, 240).clip(0, 5)
    marks = 2 * bright + np.roll(bright, 1, 1) + np.roll(bright, -1, 1)
    # Do not let the same bright marks also count as independent wall
    # evidence. Even one reflector otherwise suffices on a uniform wall.
    use = wall & (np.abs(along) < 14) & (r <= 130)
    count = cells(use, 16, 140)
    total = cells(use, 16, 140, r[use])

    def local(a):
        sums = np.pad(a, ((0, 0), (7, 6))).cumsum(axis=1)
        return sums[:, 13:] - sums[:, :-13]

    mean = local(total) / np.maximum(1, local(count))
    contrast = ((total - count * mean) / np.maximum(2, count)).clip(-24, 24)
    distant = contrast.copy()
    distant[:, 120:160] = 0
    return marks.astype(float), distant, contrast


def _peak(old, new):
    """Shift magnitude, peak strength and margin over the next plausible shift."""
    x = old[:, SEARCH:-SEARCH]
    energy = (x*x).sum()
    if energy < 1:
        return None
    dot = sum(np.correlate(a, b, 'valid') for a, b in zip(new, x))
    sums = np.r_[0., (new*new).sum(axis=0).cumsum()]
    n = x.shape[1]
    scores = dot / np.sqrt(energy * (sums[n:] - sums[:-n]).clip(min=0) + 1e-6)
    peak = int(scores.argmax())
    other = scores[np.abs(np.arange(len(scores)) - peak) > 4]
    if peak in (0, len(scores)-1):
        return None
    return abs(peak - SEARCH) * BIN_M, scores[peak], scores[peak] - other.max()


def _shift(old, new, threshold, gap):
    """A weak/repeated pattern is unknown, NOT evidence for zero travel."""
    peak = _peak(old, new)
    return peak[0] if peak and peak[1] >= threshold and peak[2] >= gap else None


class Motion:
    """Two-second scan pairs, sampled twice a second. No signed direction
    inferred from a single reflector, which could itself be moving."""

    def __init__(self):
        self.scans = collections.deque(maxlen=6)
        self.stationary = collections.deque(maxlen=5)
        self.trial = StopTrial()
        self.trial_still = None

    def _release(self):
        self.stationary.clear()
        self.trial = StopTrial()

    def add(self, t, xyz, r, normals, record=False):
        """Return (in place, measured axial speed or None) for this scan."""
        self.trial_still = None
        if self.scans and not 0 < t - self.scans[-1][0] < 0.85:
            self.scans.clear()
            self._release()
        eig, vectors = np.linalg.eigh(normals.T @ normals)
        u = vectors[:, 0]
        if eig[1] < WALLS or eig[0] > 0.2 * eig[1] or abs(u[2]) > 0.7:
            self.scans.clear()
            self._release()
            return False, None
        while self.scans and t - self.scans[0][0] > LAG_S + 0.25:
            self.scans.popleft()
        self.scans.append((t, xyz, r, u))
        before, points, reflectivity, v = self.scans[0]
        dt = t - before
        if dt < LAG_S - 0.25 or abs(u @ v) < 0.97:
            self._release()
            return False, None
        axis = u + v if u @ v > 0 else u - v
        axis /= np.linalg.norm(axis)
        a, x, full_x = _profiles(points, reflectivity, axis)
        b, y, full_y = _profiles(xyz, r, axis)
        marks = _shift(a, b, 0.60, 0.25) if min(a.sum(), b.sum()) >= 20 else None
        off = _peak(x, y)
        texture = off[0] if off and off[1] >= 0.25 and off[2] >= 0.12 else None
        if record or (texture is None and (marks is None or marks <= 0.2)):
            xf, yf = x[:, SEARCH:-SEARCH], y[:, SEARCH:-SEARCH]
            agreement = (xf * yf).sum() / math.sqrt((xf*xf).sum() * (yf*yf).sum() + 1e-6)
            wall = _peak(full_x, full_y) if record or agreement > 0.08 else None
            if (texture is None and (marks is None or marks <= 0.2) and agreement > 0.08
                    and wall and wall[0] <= 0.2 and wall[1] >= 0.32 and wall[2] >= 0.15):
                texture = wall[0]
            if record:
                self.trial_still = self.trial.vote(t, marks, texture, off, wall, agreement)
        if marks is not None and texture is not None and abs(marks - texture) > 0.4:
            self.stationary.clear()
            return False, None
        # Only the established detector drives the velocity filter.
        dist = marks if marks is not None else texture
        if dist is not None and dist > 0.4:
            self.stationary.clear()
        if texture is not None and texture <= 0.2 and (marks is None or marks <= 0.2):
            self.stationary.append(t)
        still = len(self.stationary) >= 3 and t - self.stationary[-3] <= 2.1 and t - self.stationary[-1] < 0.8
        return still, dist / dt if dist is not None else None


class StopTrial:
    """Diagnostic only: compare wall peaks on exactly the same scan pairs.

    The December 22 replay was sensitive to which scan in five was used.
    Do not use these votes to suppress movement or calibrate a stride.
    """
    def __init__(self):
        self.stationary = collections.deque(maxlen=6)
        self.confirmed = self.travel = self.last = None

    def vote(self, t, marks, texture, off, wall, agreement):
        if self.last is not None and not 0 < t-self.last < 0.85:
            self.stationary.clear()
            self.confirmed = self.travel = None
        self.last = t
        if any(v is not None and v > 0.2 for v in (marks, texture)):
            self.stationary.clear()
            self.confirmed = None
            self.travel = t
            return False
        # A specular spot follows a moving scanner. A real stop needs
        # distinct off-centre peaks too. Allow one bin of bobbing: a
        # displaced peak may have little correlation at exactly zero.
        supporting = wall is not None and wall[0] <= 0.2 and wall[1] >= 0.21 and wall[2] >= 0.10
        both = bool(supporting and off and off[0] <= BIN_M and off[1] >= 0.18 and off[2] >= 0.08)
        if texture is not None or both or (supporting and agreement > 0.08):
            self.stationary.append((t, both, texture is not None, both and agreement > 0.08))
            recent = [v for v in self.stationary if t-v[0] <= 2.6]
            distinct = sum(v[1] for v in recent)
            strong = sum(v[2] for v in recent)
            # After recent travel require a full set of strong matches.
            # Never let peaks all displaced from zero establish a stop.
            moving = self.travel is not None and t-self.travel < 6.0
            if (len(recent) >= 3 and distinct >= 2 and any(v[3] for v in recent)
                    and strong >= (3 if moving else 1)):
                self.confirmed = t
        # Bridge one poor match. Once released, a weak peak alone must
        # not bring back an old stop.
        if self.confirmed is not None and (t-self.confirmed > 4.0 or t-self.stationary[-1][0] >= 0.8):
            self.stationary.clear()
            self.confirmed = None
        return self.confirmed is not None
