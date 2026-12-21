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


def scan_held(xyz, rot):
    """held() of a scan's points (n, 3) in the lidar's frame, `rot` (3×3)
    turning that frame level."""
    far = xyz[np.einsum("ij,ij->i", xyz, xyz) > NEAR_M ** 2]
    return held(faces(far @ np.asarray(rot).T))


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
