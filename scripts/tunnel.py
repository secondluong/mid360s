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


def _shift(old, new, threshold, gap):
    """Magnitude of a unique shift in metres. A weak/repeated pattern is
    unknown, NOT evidence for zero travel."""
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
    if peak in (0, len(scores)-1) or scores[peak] < threshold or scores[peak] - other.max() < gap:
        return None
    return abs(peak - SEARCH) * BIN_M


class Motion:
    """Two-second scan pairs, sampled twice a second. No signed direction
    inferred from a single reflector, which could itself be moving."""

    def __init__(self):
        self.scans = collections.deque(maxlen=6)
        self.stationary = collections.deque(maxlen=5)

    def add(self, t, xyz, r, normals):
        """Return (in place, measured axial speed or None) for this scan."""
        if self.scans and not 0 < t - self.scans[-1][0] < 0.85:
            self.scans.clear()
            self.stationary.clear()
        eig, vectors = np.linalg.eigh(normals.T @ normals)
        u = vectors[:, 0]
        if eig[1] < WALLS or eig[0] > 0.2 * eig[1] or abs(u[2]) > 0.7:
            self.scans.clear()
            self.stationary.clear()
            return False, None
        while self.scans and t - self.scans[0][0] > LAG_S + 0.25:
            self.scans.popleft()
        self.scans.append((t, xyz, r, u))
        before, points, reflectivity, v = self.scans[0]
        dt = t - before
        if dt < LAG_S - 0.25 or abs(u @ v) < 0.97:
            self.stationary.clear()
            return False, None
        axis = u + v if u @ v > 0 else u - v
        axis /= np.linalg.norm(axis)
        a, x, full_x = _profiles(points, reflectivity, axis)
        b, y, full_y = _profiles(xyz, r, axis)
        marks = _shift(a, b, 0.60, 0.25) if min(a.sum(), b.sum()) >= 20 else None
        texture = _shift(x, y, 0.25, 0.12)
        if texture is None and (marks is None or marks <= 0.2):
            # A strong whole-wall match can confirm a stop only when
            # off-centre texture independently supports zero shift.
            xf, yf = x[:, SEARCH:-SEARCH], y[:, SEARCH:-SEARCH]
            agreement = (xf * yf).sum() / math.sqrt((xf*xf).sum() * (yf*yf).sum() + 1e-6)
            if agreement > 0.08:
                near = _shift(full_x, full_y, 0.32, 0.15)
                if near is not None and near <= 0.2:
                    texture = near
        if marks is not None and texture is not None and abs(marks - texture) > 0.4:
            self.stationary.clear()
            return False, None
        # A reflector alone can be on the wearer or a vehicle. Require
        # persistent wall agreement to veto steps, release on movement.
        dist = marks if marks is not None else texture
        if dist is not None and dist > 0.4:
            self.stationary.clear()
        if texture is not None and texture <= 0.2 and (marks is None or marks <= 0.2):
            self.stationary.append(t)
        still = len(self.stationary) >= 3 and t - self.stationary[-3] <= 2.1 and t - self.stationary[-1] < 0.8
        return still, dist / dt if dist is not None else None
