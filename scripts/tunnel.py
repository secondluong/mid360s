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


def _cell_groups(xyz, cell):
    """Point-to-cell indices and counts, in the same x/y/z order as sorted keys."""
    axes = xyz.T if cell == 1.0 else xyz.T / cell
    # Cast after flooring (not truncating negative coordinates), without
    # materializing another full scan of floating-point coordinates.
    i, j, k = np.floor(axes, out=np.empty(axes.shape, dtype=np.int64), casting="unsafe")
    x0, y0, z0 = int(i.min()), int(j.min()), int(k.min())
    # Use Python ints for the volume check: a single distant return must
    # not overflow the product or turn a sparse scan into a huge array.
    nx = int(i.max()) - x0 + 1
    ny = int(j.max()) - y0 + 1
    nz = int(k.max()) - z0 + 1
    volume = nx * ny * nz
    if volume > np.iinfo(np.int64).max:
        # Even a linear index would wrap. Sort the triples themselves.
        _, inv, cnt = np.unique(np.column_stack((i, j, k)), axis=0,
                                return_inverse=True, return_counts=True)
        return inv, cnt

    # Large halls often span 50–100k cells. Bound both the absolute
    # table size and the work per return; isolated outliers still sort.
    if volume <= min(131072, 12 * len(xyz)):
        # Shift the linear key once. With ny*nz <= 2**17 and each axis
        # spanning at most 2**17 cells, this bound keeps even the
        # unshifted products in int64. Rebase extreme scans first.
        if max(abs(x0), abs(y0), abs(z0)) <= 1 << 40:
            origin = (x0 * ny + y0) * nz + z0
        else:
            i -= x0
            j -= y0
            k -= z0
            origin = 0
        # Own the final key so all three integer rows can be released.
        i *= ny
        i += j
        key = i * nz
        key += k
        key -= origin
        del i, j, k, axes
        # Only occupied cells need counts. Number them in key order;
        # the volume cap keeps every label well within int32.
        used = np.zeros(volume, dtype=bool)
        used[key] = True
        occupied = np.flatnonzero(used)
        del used
        labels = np.empty(volume, dtype=np.int32)
        labels[occupied] = np.arange(len(occupied), dtype=np.int32)
        # Every key was marked above, so no uninitialised slot is read.
        del occupied
        inv = labels[key]
        del labels, key
        inv = inv.astype(np.intp, copy=False)
        return inv, np.bincount(inv)

    # Wide outdoor scans: keep memory proportional to the point count.
    key = ((i - x0) * ny + (j - y0)) * nz + (k - z0)
    del i, j, k, axes
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return inv, cnt


def _plane_candidates(cov, cell):
    """Reject only cells that cannot pass the two eigenvalue cutoffs."""
    # A plane has w0 < flat <= wide < w1 <= w2. At either cutoff t,
    # det(C - tI) = (w0-t)(w1-t)(w2-t) must therefore be negative.
    flat = FLAT_M ** 2
    span = (WIDE_M * cell) ** 2 - flat
    a, b, c = (cov[:, i, i] - flat for i in range(3))
    xy, xz, yz = cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 2]
    minor = b*c - yz*yz
    xy2, xz2 = xy*xy, xz*xz
    det_flat = a*minor + 2*xy*xz*yz - c*xy2 - b*xz2
    # Shift the same determinant by span, reusing its principal minors.
    minors = minor + a*(b+c) - xy2 - xz2
    det_wide = det_flat - span*(minors - span*(a+b+c-span))
    # Each covariance entry scales as cell². Leave borderline cells
    # to the original solver, including both strict threshold tests.
    margin = 1e-10 * cell**6
    return ~((det_flat > margin) | (det_wide > margin))


def faces(xyz, cell=CELL, least=LEAST):
    """Which way the surfaces in a scan face: (n, 3) unit normals, one for
    each cell of `cell` m whose points, `least` or more, lie flat."""
    return _faces(xyz, cell, least, overwrite_input=False)


def _faces(xyz, cell, least, *, overwrite_input):
    if not len(xyz):
        return np.zeros((0, 3))
    inv, cnt = _cell_groups(xyz, cell)
    eligible = np.flatnonzero(cnt >= least)
    if not eligible.size:
        return np.zeros((0, 3))
    m = len(cnt)
    # Convert once for the three means and six covariance entries.
    # Divide the private sums directly to preserve rounding at the cutoffs.
    cnt = cnt.astype(np.float64, copy=False)
    # Keep each coordinate contiguous for bincount. Centre each axis
    # separately, preserving the order of the original measurements.
    d = []
    for x in np.ascontiguousarray(xyz.T, dtype=np.float64):
        mean = np.bincount(inv, x, m)
        mean /= cnt
        # x can alias xyz. Only the private rotated scan is disposable.
        if overwrite_input:
            x -= mean[inv]
            d.append(x)
        else:
            d.append(x - mean[inv])
    # Keep the original cell labels for accumulation, but only build
    # covariance matrices for cells with enough returns to fit a plane.
    sizes = cnt[eligible]
    cov = np.empty((len(eligible), 3, 3))
    for a in range(3):
        for b in range(a + 1, 3):
            values = np.bincount(inv, d[a] * d[b], m)[eligible]
            values /= sizes
            cov[:, a, b] = cov[:, b, a] = values
            del values
        # All cross terms using this private centered axis are now complete.
        np.square(d[a], out=d[a])
        values = np.bincount(inv, d[a], m)[eligible]
        values /= sizes
        cov[:, a, a] = values
        del values
    del d, inv, cnt, eligible, sizes, mean, x
    # Small batches cost less to solve directly. Keep unusual grid
    # scales on the original path, especially where the cutoffs reverse.
    if len(cov) >= 48 and 0.5 <= cell <= 2.0 and FLAT_M <= WIDE_M * cell:
        cov = cov[_plane_candidates(cov, cell)]
    w, v = np.linalg.eigh(cov)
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


def _level_scan(xyz, rot):
    """Filter and rotate before allocating the surface grid."""
    keep = np.flatnonzero(np.einsum("ij,ij->i", xyz, xyz) > NEAR_M ** 2)
    # Gather one axis at a time in the product dtype. A float64 rotation
    # then needs no extra cast of the whole filtered float32 scan.
    matrix = np.asarray(rot)
    points = np.empty((3, len(keep)), dtype=np.result_type(matrix, xyz))
    x, y, z = xyz.T
    points[0] = x[keep]
    points[1] = y[keep]
    points[2] = z[keep]
    del keep  # Release the indices before allocating the rotated coordinates.
    return (matrix @ points).T


def scan_faces(xyz, rot):
    """Normals in Point-LIO's frame, without the wearer."""
    return _faces(_level_scan(xyz, rot), CELL, LEAST, overwrite_input=True)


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


def _vertical_pair(delta, old_up, up, limit):
    """Compare the same separation along both visits' local verticals."""
    before, here = float(delta @ old_up), float(delta @ up)
    if (abs(before) <= limit and abs(here) <= limit
            and up @ old_up >= math.cos(math.radians(2.0))):
        return before, here


_HeightVote = collections.namedtuple("_HeightVote", "time ref xyz old state run")


class HeightCheck:
    """Report a local height inconsistency, never a translation or a floor.

    Repeated passes can run in either direction. The projected separation
    retains grade, step height and sideways slope. Neither raw Z nor the
    assumption that a route is closed is a reference altitude.
    """

    def __init__(self):
        self.votes = collections.deque(maxlen=5)
        self.conflict = False
        self.observation = None

    def observe(self, t, xyz, up, height, ref, delta, confirmed):
        # Same raw frame, >=30 s apart, already selected by ReturnHeight.
        # Opposite sidewalks can be further apart, but only allow that
        # with an already validated sequence of reverse matches.
        radius, vertical = (6, 0.7) if confirmed else (3, 0.4)
        pair = _vertical_pair(delta, ref[4:7], up, vertical)
        if pair is None or np.linalg.norm(delta) > radius:
            return
        dz, here = pair
        error = float(height - ref[7] - (dz + here)/2)
        self.observation = (float(t-ref[0]), dz, here, error)
        votes = self.votes
        if abs(error) <= 0.25:
            state = 0
        elif abs(error) >= 0.6:
            state = 1 if error > 0 else -1
        else:
            votes.clear()
            return
        if votes and (state != votes[-1].state or ref[8] != votes[-1].run
                      or not 0 < t-votes[-1].time <= 2.5 or abs(ref[0]-votes[-1].ref) > 5):
            votes.clear()
        # Copy only the few coordinates needed, not a view of all history.
        votes.append(_HeightVote(t, ref[0], tuple(xyz), tuple(ref[1:4]), state, ref[8]))
        if len(votes) < 3 or bool(state) == self.conflict:
            return
        # A slow walk needs more than two intervals to span 2 m. Every
        # observation must agree, but repeated references count only once.
        for n in range(3, len(votes)+1):
            window = list(votes)[-n:]
            if t-window[0].time > 4.5:
                break
            if self._consistent_path(window):
                self.conflict = bool(state)
                break

    @staticmethod
    def _consistent_path(window):
        times = [v.ref for v in window]
        if len(set(times)) < 3:
            return False
        if times != sorted(times, reverse=times[-1] < times[0]):
            return False
        a, c = window[0], window[-1]
        d, old = np.subtract(c.xyz, a.xyz), np.subtract(c.old, a.old)
        length, prior = np.linalg.norm(d), np.linalg.norm(old)
        if min(length, prior) < 2 or d @ old < 0.85*length*prior:
            return False
        if len(window) > 3:
            steps = np.diff([v.xyz for v in window], axis=0)
            if np.any(steps @ old < 0.25*prior):
                return False
        return True


class _HeightTrack:
    """Mirrored ring: the last 30 minutes are always one time-ordered view."""

    maxlen = 1800  # 1 Hz

    def __init__(self, width=9):
        # t, xyz, local up, published height, continuous-run start
        self._data = np.empty((2*self.maxlen, width), dtype=np.float64)
        self._count = 0

    def __len__(self):
        return min(self._count, self.maxlen)

    def __getitem__(self, index):
        return self.rows[index]

    @property
    def rows(self):
        start = (self._count-len(self)) % self.maxlen
        return self._data[start:start+len(self)]

    def append(self, row):
        i = self._count % self.maxlen
        self._data[i] = self._data[i+self.maxlen] = row
        self._count += 1

    def clear(self):
        self._count = 0


class OpenRevisit:
    """Diagnostic only: compare open-space revisits in one raw LIO frame.

    A similar ceiling on another floor is not a height reference. Both
    visits must be close in raw 3D and agree on local up. Never return a
    translation or use these observations to decide floor identity.
    """

    def __init__(self):
        self.track = _HeightTrack(width=10)  # last column: horizontal path length
        self.clear()

    def clear(self):
        self.track.clear()
        self.check = HeightCheck()
        self.last = None
        self.distance = 0.

    def add(self, t, point, up, height, eligible):
        """Feed continuous poses, marking only open, vertically held views eligible.

        Clear on a lift, a lost pose or a frame change. Return a fresh log
        observation (age, two projected rises, discrepancy, warning) or None.
        """
        if (not all(map(math.isfinite, (t, *point, *up, height)))
                or not math.isclose(math.hypot(*up), 1., abs_tol=1e-5)):
            self.clear()
            return
        if self.last is not None:
            stamp, previous, z = self.last
            if not 0 < t-stamp < .4 or abs(height-z) > .55 or math.dist(point, previous) > 2:
                self.clear()
            else:
                self.distance += math.hypot(point[0]-previous[0], point[1]-previous[1])
        if self.last is None:
            self.start = self.due = t
        self.last = t, tuple(point), height
        if t < self.due:
            return
        self.due += 1.
        if not eligible:
            self.check.votes.clear()
            return

        rows = self.track.rows
        lo = rows[:, 0].searchsorted(t-1800)
        hi = rows[:, 0].searchsorted(t-30, side="right")
        past = rows[lo:hi]
        check = self.check
        check.observation = None
        if len(past) and self.distance >= 40:
            delta = np.asarray(point) - past[:, 1:4]
            dist2 = np.einsum("ij,ij->i", delta, delta)
            j = int(dist2.argmin())
            # Don't substitute a more distant point when the closest one
            # lacks travel. HeightCheck applies the 3 m, 0.4 m and 2° limits.
            if self.distance - past[j, 9] >= 40:
                check.observe(t, point, np.asarray(up), height, past[j], delta[j], False)
        self.track.append((t, *point, *up, height, self.start, self.distance))
        if check.observation is None:
            check.votes.clear()
            return
        return (*check.observation, int(check.conflict))


class ReturnHeight:
    """Limit differential levelling drift on a sustained reverse traversal.

    Only compare points of the SAME Point-LIO instance. Its raw map may
    curl through many degrees, but nearby points share the same local up.
    Project the separation onto that up, rather than imposing a flat floor
    or assuming the two sides of the tunnel are at the same height.
    """
    def __init__(self):
        self.track = _HeightTrack()
        self.matches = collections.deque(maxlen=6)
        self.last_progress = None
        self.since = None
        self.last = None
        self.rate = 0.0
        self._key_error = 0.0
        self._start_plane = None
        self._guard = None
        # One-shot evidence for the offline graph. Never fed back to LIO.
        self.keyframe = False
        self.link = None
        self.check = HeightCheck()

    def _break_matches(self):
        self.matches.clear()
        self.last_progress = None
        self._guard = None

    def add(self, t, point, up, height):
        """Return a small vertical translation for the entire map transform."""
        self.keyframe = False
        self.link = None
        self.check.observation = None
        valid = (math.isfinite(t) and math.isfinite(height)
                 and len(point) == 3 and all(map(math.isfinite, point))
                 and len(up) == 3 and math.isclose(math.hypot(*up), 1., abs_tol=1e-5))
        dt = t-self.last if valid and self.last is not None else 0.0
        if self.since is None or not 0 < dt < 0.5:
            self._break_matches()
            self.check.votes.clear()
            self.rate = 0.0
            if not valid:
                # Break continuity even for an invalid non-keyframe. Keep
                # the last valid timestamp for clock reset and gap checks.
                self.since = None
                return 0.0
            if dt <= 0 or dt > 10:
                self.check = HeightCheck()
            self.since = t
            # The far end can widen briefly, interrupting tunnel mode.
            # Beyond a minute only keep a turn near where we lost it.
            if dt <= 0 or dt > 90 or (dt > 60 and math.dist(point, self.track[-1][1:4]) > 15):
                self.track.clear()
        self.last = t
        if self._keyframe_due(t, dt):
            self.keyframe = True
            self._start_plane = None
            self._guard = None
            xyz = np.asarray(point)
            self.rate = self._rate(t, xyz, np.asarray(up), height)
            if self.check.observation is None:
                # A rejected keyframe breaks the sequence, but is not
                # evidence that an existing height conflict has cleared.
                self.check.votes.clear()
            # A short sensor gap can be invisible in the 1 Hz keyframes.
            # Remember the continuous run to which each observation belongs.
            self.track.append((t, *point, *up, height, self.since))
        elif self._guard is not None and not self._still_compatible(t, point, up, height):
            self._break_matches()
            self.check.votes.clear()
            self.rate = 0.0
        elif self.rate:
            if self._start_plane is not None:
                axis, limit = self._start_plane
                if point @ axis < limit:
                    self.rate = 0.0
                    return 0.0
            # A pose between keyframes can brake, never start a correction.
            # Subtract actual vertical travel (grade, steps, gait) before
            # deciding how much of the matched error is still present.
            key = self.track[-1]
            rise = (point-key[1:4]) @ ((key[4:7]+up)*0.5)
            remaining = self._key_error + rise - (height-key[7])
            if remaining*self.rate <= 0 or key[4:7] @ up < math.cos(math.radians(2.0)):
                self.rate = 0.0
            elif abs(remaining) < abs(self.rate*dt):
                self.rate = 0.0
                return remaining
        return self.rate * dt if 0 < dt < 0.5 else 0.0

    def _still_compatible(self, t, point, up, height):
        """Intermediate poses may veto an association, never create one."""
        ref, axis = self._guard
        if (point-self.track[-1][1:4]) @ axis >= 0.25:
            return False
        delta = point-ref[1:4]
        if (t-ref[0] <= 1800 and delta @ delta <= 6**2
                and self._height_pair(ref, delta, up, height) is not None):
            return True
        # A valid walk along a grade or near the radius limit can leave
        # the last reference. Only then pay for another nearest search.
        past = self._past(t, self.track.rows)
        if not len(past):
            return False
        offsets = point-past[:, 1:4]
        j = int(np.einsum('ij,ij->i', offsets, offsets).argmin())
        delta = offsets[j]
        return (past[j, 8] == ref[8] and delta @ delta <= 6**2
                and self._height_pair(past[j], delta, up, height) is not None)

    @staticmethod
    def _height_pair(ref, delta, up, height):
        pair = _vertical_pair(delta, ref[4:7], np.asarray(up), 0.7)
        if pair is None:
            return None
        dz = (pair[0] + pair[1]) / 2
        error = ref[7] + dz - height
        if abs(error) <= 3.5:
            return dz, error

    def _keyframe_due(self, t, dt):
        if not self.track:
            return True
        elapsed = t-self.track[-1][0]
        if elapsed >= 1.0:
            return True
        # At low pose rates, rounding four successive intervals up to
        # whole samples can exceed the 4.5 s motion window. Take this
        # real sample slightly early only if the next would be too late.
        if elapsed < 0.9 or len(self.track) < 4:
            return False
        start = self.track[-4][0]
        return start >= self.since and 4.5-dt < t-start <= 4.5

    @staticmethod
    def _past(t, history):
        # A clock reset clears the ring, so timestamps are strictly ordered.
        lo, hi = history[:, 0].searchsorted((t-1800, t-30))
        return history[lo:hi]

    def _rate(self, t, xyz, up, height):
        if not self.track or t-self.since < 3 or t-self.track[0][0] < 35:
            return 0.0
        history = self.track.rows
        early = t-self.since < 4
        if early:
            # Only seed a new pass from three complete, uninterrupted
            # intervals. A short dropout must still wait the full four seconds.
            if len(history) < 4 or history[-3, 0] != self.since or history[-4, 0] >= t-30:
                return 0.0
        past = self._past(t, history)
        if len(past) < 5:
            return 0.0
        delta = xyz-past[:, 1:4]
        dist2 = np.einsum('ij,ij->i', delta, delta)
        j = int(dist2.argmin())
        if dist2[j] > 6**2:
            self._break_matches()
            return 0.0
        rate = self._reverse(t, xyz, up, height, past, j, history, delta[j])
        if not early:  # preserve the independent height warning's observation window
            self.check.observe(t, xyz, up, height, past[j], delta[j], self.link is not None)
        return rate

    @staticmethod
    def _direction(t, xyz, since, prior):
        """Unit direction over at least 2 m, plus steps to check on a slow pass."""
        for n in (3, 4):
            if len(prior) < n or prior[-n, 0] < since or t-prior[-n, 0] > 4.5:
                return None
            v = xyz - prior[-n, 1:4]
            length = np.linalg.norm(v)
            if length >= 2:
                steps = None
                if n == 4:
                    steps = np.diff(np.vstack((prior[-n:, 1:4], xyz)), axis=0)
                return v / length, steps
        return None

    @staticmethod
    def _departure(past):
        """Direction leaving a historical reference within one recorded run."""
        for n in (3, 4):
            if len(past) <= n or past[n, 8] != past[0, 8] or past[n, 0]-past[0, 0] > 4.5:
                return None
            v = past[n, 1:4] - past[0, 1:4]
            length = np.linalg.norm(v)
            if length >= 2:
                # Even a three-step departure must progress on every step.
                return v / length, np.diff(past[:n+1, 1:4], axis=0)
        return None

    @staticmethod
    def _smooth_bend(past, j, intervals, steps):
        # Check the join too: a straight departure after a sharp turn
        # must not be mistaken for a gradual change of direction.
        approach = np.diff(past[j-intervals:j+1, 1:4], axis=0)
        edges = np.vstack((approach, steps))
        lengths = np.linalg.norm(edges, axis=1)
        if np.any(lengths < 0.25):
            return False
        unit = edges / lengths[:, None]
        return np.all(np.einsum('ij,ij->i', unit[:-1], unit[1:]) >= 0.94)

    @classmethod
    def _bend_direction(cls, past, j, intervals):
        departure = cls._departure(past[j:])
        if departure is not None and cls._smooth_bend(past, j, intervals, departure[1]):
            return departure
        # A fast outbound pass can cover a second bend in three seconds.
        # Only shorten the comparison if BOTH sides of this reference
        # provide a continuous, smooth 2 m baseline in two intervals.
        if intervals != 3 or j+2 >= len(past) or past[j+2, 8] != past[j, 8]:
            return None
        before = past[j, 1:4] - past[j-2, 1:4]
        after = past[j+2, 1:4] - past[j, 1:4]
        length = np.linalg.norm(after)
        if length < 2 or np.linalg.norm(before) < 2:
            return None
        steps = np.diff(past[j:j+3, 1:4], axis=0)
        if not cls._smooth_bend(past, j, 2, steps):
            return None
        return after / length, steps

    def _reverse(self, t, xyz, up, height, past, j, history, delta):
        ref = past[j]
        # Hard contradictions invalidate old votes even when the direction
        # cannot be estimated (e.g. stepping onto another level at a turn).
        pair = self._height_pair(ref, delta, up, height)
        if pair is None:
            self._break_matches()
            return 0.0
        dz, error = pair
        hits = self.matches
        if hits and ref[8] != hits[-1][3]:
            self._break_matches()
        outbound = self._direction(ref[0], ref[1:4], ref[8], past[:j])
        at_start = outbound is None and j <= 3
        if at_start:
            # Complete an existing reverse sequence only. Never infer a
            # return just because the wearer came close to the origin.
            if len(self.matches) < 2 or past[0, 8] != past[0, 0]:
                return 0.0
            outbound = self._departure(past)
        if outbound is None:
            return 0.0
        a, out_steps = outbound
        step = history[-1, 1:4] - xyz
        if hits and step @ a <= -0.25:
            # A definite move back towards the far end, not just a pause.
            self._break_matches()
            return 0.0
        inbound = self._direction(t, xyz, self.since, history)
        if inbound is None:
            return 0.0
        b, in_steps = inbound
        bend = not at_start and -0.94 < a @ b <= -0.7
        if bend:
            # On a bend, the two trailing chords lie on opposite sides
            # of the reference. Compare the same stretch on both passes.
            departure = self._bend_direction(past, j, 3 if out_steps is None else 4)
            if departure is None:
                return 0.0
            a, out_steps = departure
        if in_steps is None and (bend or t-self.since < 4):
            in_steps = np.diff(np.vstack((history[-3:, 1:4], xyz)), axis=0)
        if at_start:
            # The boundary is vertical in the departure's local frame.
            # Projecting along the 3-D grade shifts it between sidewalks.
            vertical = past[0, 4:7]
            axis = a - vertical * ((a @ vertical) / (vertical @ vertical))
            length = np.linalg.norm(axis)
            if length < 1e-6:
                return 0.0
            axis /= length
            limit = past[0, 1:4] @ axis - 1e-9  # roundoff at the boundary
            if xyz @ axis < limit or step @ a < 0.25:
                return 0.0
            self._start_plane = (axis, limit)
        # Either visit can be the slow one. An extended baseline must
        # advance against the other pass on every keyframe interval.
        if (a @ b > -0.94
                or (out_steps is not None and np.any(out_steps @ b > -0.25))
                or (in_steps is not None and np.any(in_steps @ a > -0.25))):
            return 0.0
        # The nearest point must be across the way, not along a dead end.
        if abs(delta @ a) > 1.5:
            return 0.0
        repeat = False
        if hits:
            last, previous, bias, _ = hits[-1]
            age, gap = t-last, previous-ref[0]
            repeat = gap == 0
            # Fast outbound / slow return can leave 3–4 s between votes.
            # Bridge only to the adjacent reference, with a valid moving
            # match at every intervening keyframe. Never renew the vote.
            progress = step @ a
            moving = (self.last_progress == history[-1, 0] and progress >= 0.25
                      and abs(error-bias) <= 0.55)
            timeout = 4.5 if moving and gap <= 1.5 else 2.5
            if not -0.1 <= gap <= 5 or age > timeout:
                self._break_matches()
                if repeat:
                    return 0.0
        # Copy before the next ring append can overwrite the oldest row.
        self._guard = (ref.copy(), a)
        if repeat:
            if moving:
                self.last_progress = t
            # Waiting for a new vote does not extend the correction.
            if self.rate * error <= 0 or age > 1.5 or progress < 0.5:
                return 0.0
        else:
            hits.append((t, ref[0], error, ref[8]))
            self.last_progress = t
        if len(hits) < 5 or hits[0][1]-ref[0] < 3:
            return 0.0
        errors = [h[2] for h in hits]
        if repeat:
            errors[-1] = error
        if max(errors)-min(errors) > 0.55:
            # One bad height need not block all six votes. Only remove
            # an interior spike after independent matches on both sides.
            # A repeat, a new level or a burst must still wait.
            if repeat or len(errors) != 6:
                return 0.0
            for i in (3, 2):
                clean = errors[:i] + errors[i+1:]
                if (max(clean)-min(clean) <= 0.25
                        and all(abs(errors[i]-v) > 0.55 for v in clean)):
                    del hits[i]
                    errors = clean
                    break
            else:
                return 0.0
        self._key_error = error
        rate = self._correction(errors, self.rate)
        if repeat:
            # No second graph link, acceleration or reversal on a repeat.
            return math.copysign(min(abs(rate), abs(self.rate)), rate) if rate * self.rate > 0 else 0.0
        # Keep even a small residual: discarding agreements would bias
        # the graph towards the largest corrections. dz is NOT zero when
        # the return sidewalk or the longitudinal grade is different.
        self.link = (ref[0], float(dz))
        return rate

    @staticmethod
    def _correction(errors, active=0.0):
        """Follow repeatable bias, not the wearer's vertical oscillation.
        Ignore a small offset when its sign is lost in local scatter."""
        residual = median(errors)
        scatter = median([abs(e-residual) for e in errors])
        if abs(residual) < max(0.05, 2*scatter):
            return 0.0
        # The median can lag an abrupt recovery by several keyframes.
        # The latest match may veto or limit a correction, never initiate
        # one. Allow for 1 s between keyframes plus up to 0.5 s of input dt.
        latest = errors[-1]
        if residual * latest <= 0:
            return 0.0
        speed = min(0.04, abs(residual)/10, abs(latest)/1.5)
        if abs(residual) < 0.10:
            # Keep the 10 cm start threshold. Only an ongoing correction
            # with six consistent, diminishing residuals may taper to 5 cm.
            if (len(errors) != 6 or not all(active*e > 0 for e in errors)
                    or not abs(latest) < abs(residual) < abs(errors[0])):
                return 0.0
            speed = min(speed, abs(active))
        return math.copysign(speed, residual)


# Along an otherwise featureless tube, paint, joints and reflectors can
# distinguish one stretch from the next. Never use Point-LIO's translation
# to find them: it already includes the very steps we are checking.
BIN_M = 0.10
SEARCH = 40                    # ±4 m in two seconds
SIDE = 20                      # ignore ±2 m abreast of the scanner
LAG_S = 2.0
STILL_M = 0.20                 # maximum displacement for a stop vote


def _scan_basis(axis):
    """Build one common coordinate frame for the two scans being matched."""
    across = np.cross([0., 0., 1.], axis)
    across /= np.linalg.norm(across)
    return np.stack((axis, across, np.cross(axis, across)))


def _project_scan(xyz, r, basis):
    """Keep each projected coordinate contiguous for filtering and binning."""
    along, y, z = basis @ xyz.T
    radius2 = y*y + z*z
    wall = (radius2 > 1.5**2) & (radius2 < 12**2)
    distance = np.abs(along)

    def coordinates(points, strips, half):
        # The two reflectivity bands are disjoint. Only project returns
        # that contribute to a profile, in their original scan order.
        angle = (np.arctan2(z[points], y[points]) + np.pi) / (2 * np.pi)
        j = np.floor(along[points] / BIN_M).astype(int) + half
        return angle * strips, j

    bright_points = np.flatnonzero(wall & (distance < 24) & (r > 165))
    if not bright_points.size:
        marks = np.zeros((8, 480))
    else:
        bins, column = coordinates(bright_points, 8, 240)
        ids = (bins.astype(int) % 8)*480 + column
        bright = np.bincount(ids, minlength=8*480).reshape(8, 480).clip(0, 5)
        marks = (2 * bright + np.roll(bright, 1, 1) + np.roll(bright, -1, 1)).astype(float)
    # Do not let the same bright marks also count as independent wall
    # evidence. Even one reflector otherwise suffices on a uniform wall.
    use = np.flatnonzero(wall & (distance < 14) & (r <= 130))
    bins, column = coordinates(use, 16, 140)
    return marks, (bins, column, r[use])


def _texture(projection, *, half_strip=False):
    """Bin the projected returns, subtract local means and mask glare."""
    bins, column, weights = projection
    if not column.size:
        return np.zeros((16, 280)), np.zeros((16, 280))

    # Empty end columns contribute neither counts nor weight to any
    # window. Skip the bounds scan on dense inputs and only re-bin if
    # at least a quarter of the axial grid can be omitted.
    left, width = 0, 280
    if column.size < 16*280:
        lo, hi = int(column.min()), int(column.max())
        if hi-lo < 210:
            left, width = lo, hi-lo+1
            column = column - left

    # Keep fractional angles intact so a retry can move strip boundaries
    # without repeating the rotation, filtering and angular projection.
    if half_strip:
        bins = bins + .5
    ids = (bins.astype(int) % 16)*width + column
    count = np.bincount(ids, minlength=16*width).reshape(16, width)
    total = np.bincount(ids, weights, minlength=16*width).reshape(16, width)

    def local(a):
        # Prefix sums for the centred 13-bin window. Clip at both
        # scan ends without padding and summing a second full grid.
        sums = np.empty((a.shape[0], a.shape[1]+13), dtype=a.dtype)
        sums[:, :7] = 0
        np.cumsum(a, axis=1, out=sums[:, 7:-6])
        sums[:, -6:] = sums[:, -7:-6]
        return sums[:, 13:] - sums[:, :-13]

    mean = local(total) / np.maximum(1, local(count))
    contrast = ((total - count * mean) / np.maximum(2, count)).clip(-24, 24)
    if width < 280:
        full = np.zeros((16, 280))
        full[:, left:left+width] = contrast
        contrast = full
    distant = contrast.copy()
    distant[:, 140-SIDE:140+SIDE] = 0
    return distant, contrast


def _peak(old, new, shared=False):
    """Signed shift along the scan pair's axis, peak strength and margin."""
    x = old[:, SEARCH:-SEARCH]
    energy = (x*x).sum()
    if energy < 1:
        return None
    # Only overlapping strips contribute to the dot product. Keep all
    # strips in both norms so unmatched texture still lowers the score.
    rows = np.flatnonzero(x.any(axis=1) & new.any(axis=1))
    if not rows.size:
        return None
    dot = sum(np.correlate(new[i], x[i], 'valid') for i in rows)

    def energy_prefix(profile):
        columns = (profile*profile).sum(axis=0)
        prefix = np.empty(columns.size+1, dtype=columns.dtype)
        prefix[0] = 0
        columns.cumsum(out=prefix[1:])
        return prefix

    sums = energy_prefix(new)
    n = x.shape[1]
    other_energy = sums[n:] - sums[:-n]
    if shared:
        # Both distant profiles already have a zeroed central strip, so
        # the dot product excludes both blind regions. For each shift,
        # exclude the same regions from the two norms as well.
        old_sums = energy_prefix(x)
        shift = np.arange(-SEARCH, SEARCH+1)
        i = n//2 - shift
        j = new.shape[1]//2 + shift
        energy = energy - (old_sums[i+SIDE] - old_sums[i-SIDE])
        other_energy -= sums[j+SIDE] - sums[j-SIDE]
        scores = np.zeros_like(dot)
        valid = (energy >= 1) & (other_energy >= 1)
        scores[valid] = dot[valid] / np.sqrt(energy[valid]*other_energy[valid] + 1e-6)
    else:
        scores = dot / np.sqrt(energy * other_energy.clip(min=0) + 1e-6)
    peak = int(scores.argmax())
    if peak in (0, len(scores)-1):
        return None
    best = scores[peak]
    scores[max(0, peak-4):peak+5] = -np.inf
    return (peak - SEARCH) * BIN_M, best, best - scores.max()


def _shift(old, new, threshold, gap):
    """A weak/repeated pattern is unknown, NOT evidence for zero travel."""
    peak = _peak(old, new)
    return peak[0] if peak and peak[1] >= threshold and peak[2] >= gap else None


def _spread_support(old, new, shift):
    """A single patch can correlate perfectly even with just two returns."""
    start = SEARCH + round(shift / BIN_M)
    x = old[:, SEARCH:-SEARCH]
    support = np.maximum(x * new[:, start:start+x.shape[1]], 0.)
    total = support.sum()
    if total <= 0:
        return False
    # Require 10% of the positive match outside one local contrast window
    # along the tunnel OR outside three neighbouring angular strips. Only
    # the angular coordinate wraps around the scanner.
    sums = np.r_[0., support.sum(axis=0).cumsum()]
    if (sums[13:] - sums[:-13]).max() <= .9 * total:
        return True
    strips = support.sum(axis=1)
    return (strips + np.roll(strips, 1) + np.roll(strips, -1)).max() <= .9 * total


def _travel_conflict(off, wall):
    return (wall is not None and abs(wall[0]) > STILL_M and abs(wall[0]-off[0]) > 0.4 + 1e-9
            and wall[1] >= .32 and wall[2] >= .15 and wall[1] > off[1])


def _supported_travel(off, wall, x, y, full_x, full_y):
    """Bobbing can move unrelated patches into the same angular strip."""
    # A single patch needs the same peak quality as an isolated marker.
    if (off[1] >= .60 and off[2] >= .25) or _spread_support(x, y, off[0]):
        return True
    # The full profile contains the distant patch too. Agreement alone
    # isn't another vote: require a strong peak or wider support there.
    if (not wall or abs(wall[0]) <= STILL_M or abs(wall[0]-off[0]) > BIN_M + 1e-9
            or wall[1] < .32 or wall[2] < .15):
        return False
    return (wall[1] >= .60 and wall[2] >= .25) or _spread_support(full_x, full_y, wall[0])


def _confirm_travel(shift, first, second):
    """Move angular boundaries, never the proposed axial displacement."""
    x, full_x = _texture(first, half_strip=True)
    y, full_y = _texture(second, half_strip=True)
    off = _peak(x, y)
    if not off or off[0] != shift or off[1] < .25 or off[2] < .12:
        return False
    wall = _peak(full_x, full_y)
    return not _travel_conflict(off, wall) and _supported_travel(off, wall, x, y, full_x, full_y)


def _wall_moved(wall, full_x, full_y):
    """Only a clear, distributed displacement can cancel a held stop."""
    return (wall is not None and abs(wall[0]) > STILL_M
            and wall[1] >= .32 and wall[2] >= .15
            and _spread_support(full_x, full_y, wall[0]))


class Motion:
    """Two-second scan pairs, sampled twice a second. No signed direction
    inferred from a single reflector, which could itself be moving."""

    def __init__(self):
        self.scans = collections.deque(maxlen=6)
        self.stationary = collections.deque(maxlen=5)
        self._shifted_stops = 0
        self.trial = StopTrial()
        self.trial_still = None

    def _release(self):
        self.stationary.clear()
        self._shifted_stops = 0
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
        # Matching endpoints can hide a turn and return between them.
        # Keep the longest suffix with mutually compatible tunnel axes.
        # Eigenvector sign is arbitrary; a sign flip is not a turn.
        turn = next((s[0] for s in reversed(self.scans) if abs(u @ s[3]) < 0.97), None)
        if turn is not None:
            while self.scans and self.scans[0][0] <= turn:
                self.scans.popleft()
            self._release()
        self.scans.append((t, xyz, r, u))
        before, points, reflectivity, v = self.scans[0]
        dt = t - before
        if dt < LAG_S - 0.25:
            self._release()
            return False, None
        # Reset before any conflict or missing match can return early.
        # Consecutive scans are <0.85 s apart, so three fit within 2.1 s.
        previous_shifted = self._shifted_stops
        self._shifted_stops = 0
        axis = u + v if u @ v > 0 else u - v
        axis /= np.linalg.norm(axis)
        basis = _scan_basis(axis)
        a, first = _project_scan(points, reflectivity, basis)
        x, full_x = _texture(first)
        b, second = _project_scan(xyz, r, basis)
        y, full_y = _texture(second)
        marks = _shift(a, b, 0.60, 0.25) if min(a.sum(), b.sum()) >= 20 else None
        off = _peak(x, y)
        texture = off[0] if off and off[1] >= 0.25 and off[2] >= 0.12 else None
        can_stop = marks is None or abs(marks) <= STILL_M
        check_travel = marks is None and texture is not None and abs(texture) > STILL_M
        check_stop = marks is None and texture is not None and abs(texture) <= STILL_M
        wall = _peak(full_x, full_y) if record or check_travel or check_stop else None
        if record or texture is None:
            xf, yf = x[:, SEARCH:-SEARCH], y[:, SEARCH:-SEARCH]
            agreement = (xf * yf).sum() / math.sqrt((xf*xf).sum() * (yf*yf).sum() + 1e-6)
            if not record and (marks is not None or agreement > 0.08 or self.stationary or off is not None):
                wall = _peak(full_x, full_y)
            if texture is None and wall and wall[1] >= 0.32 and wall[2] >= 0.15:
                if abs(wall[0]) <= STILL_M:
                    # A specular spot can follow the scanner.
                    if can_stop and agreement > 0.08:
                        texture = wall[0]
                elif marks is not None:
                    # A moving peak here can only cross-check a reflector.
                    # The reflector still supplies the speed if they agree.
                    texture = wall[0]
                elif off is not None:
                    # Retry only an inconclusive distant match. The full
                    # wall cannot supply speed or create a stop on its own.
                    common = _peak(x, y, shared=True)
                    if (common and common[0] == wall[0] and common[1] >= 0.25
                            and common[2] >= 0.12 and _spread_support(x, y, common[0])):
                        texture = common[0]
            if record:
                self.trial_still = self.trial.vote(t, marks, texture, off, wall, agreement)
        # The axis can flip between pairs, but both profiles use the same
        # axis within a pair. Opposite shifts must not agree by magnitude.
        # Nor should a stationary reflector overrule a moving wall.
        if (marks is not None and texture is not None
                and (abs(marks - texture) > 0.4 + 1e-9 or can_stop != (abs(texture) <= STILL_M))):
            self.stationary.clear()
            return False, None
        # A distant patch can match an unrelated patch after the original
        # enters the side strip. A stronger, incompatible moving peak on
        # the full wall can veto it, never replace it. A stationary glare
        # near the scanner cannot veto travel.
        if check_travel and _travel_conflict(off, wall):
            self.stationary.clear()
            return False, None
        if (check_travel and not _supported_travel(off, wall, x, y, full_x, full_y)
                and not _confirm_travel(texture, first, second)):
            # Uncertain travel cannot calibrate a stride or sustain a stop.
            self.stationary.clear()
            return False, None
        # Check only stop candidates, after the independent motion veto.
        # The full-wall fallback also needs distributed off-centre evidence.
        recheck_stop = False
        if texture is not None and abs(texture) <= STILL_M:
            if not _spread_support(x, y, texture):
                recheck_stop = (check_stop and wall is not None and wall[0] == texture
                                and wall[1] >= .32 and wall[2] >= .15)
                texture = None
                if self.stationary and marks is not None and not record:
                    wall = _peak(full_x, full_y)
            elif (check_stop and wall and wall[1] > off[1]
                  and _wall_moved(wall, full_x, full_y)):
                # Different patches can line up at rest as they cross the
                # excluded strip. A moving foreground alone is not enough:
                # the common distant region must prefer that same shift.
                common = _peak(x, y, shared=True)
                if (common and common[0] == wall[0] and common[1] > off[1]
                        and common[2] >= .12):
                    self.stationary.clear()
                    return False, None
        # A missing wall vote may bridge a stop, but a clear displacement
        # across several parts of the full wall contradicts that stop.
        # Never use this veto as a speed measurement.
        if self.stationary and texture is None and _wall_moved(wall, full_x, full_y):
            self.stationary.clear()
            return False, None
        # Only the established detector drives the velocity filter.
        dist = marks if marks is not None else texture
        if dist is not None and abs(dist) > STILL_M:
            self.stationary.clear()
        elif texture is not None:
            self.stationary.append(t)
        elif self.stationary and t - self.stationary[-1] >= 0.8:
            # Bridge a brief loss of texture, but once released require
            # three fresh wall votes. A fixed reflector cannot renew them.
            self.stationary.clear()
        still = len(self.stationary) >= 3 and t - self.stationary[-3] <= 2.1
        if dist is None and (still or recheck_stop):
            p, old = _texture(first, half_strip=True)
            q, new = _texture(second, half_strip=True)
            shifted = _peak(old, new)
            if still and _wall_moved(shifted, old, new):
                self.stationary.clear()
                return False, None
            # A strip boundary can hide a second patch. Require both
            # shifted profiles to show distributed support at exactly
            # the original shift. Never feed this into speed or hold it
            # through a dropout, even for one scan.
            if (recheck_stop and shifted and shifted[0] == off[0]
                    and shifted[1] >= .32 and shifted[2] >= .15
                    and _shift(p, q, .25, .12) == off[0]
                    and _spread_support(p, q, off[0]) and _spread_support(old, new, off[0])):
                self._shifted_stops = min(3, previous_shifted + 1)
                still = still or self._shifted_stops == 3
        return still, abs(dist) / dt if dist is not None else None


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
        if any(v is not None and abs(v) > STILL_M for v in (marks, texture)):
            self.stationary.clear()
            self.confirmed = None
            self.travel = t
            return False
        # A specular spot follows a moving scanner. A real stop needs
        # distinct off-centre peaks too. Allow one bin of bobbing: a
        # displaced peak may have little correlation at exactly zero.
        supporting = wall is not None and abs(wall[0]) <= STILL_M and wall[1] >= 0.21 and wall[2] >= 0.10
        both = bool(supporting and off and abs(off[0]) <= BIN_M and off[1] >= 0.18 and off[2] >= 0.08)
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
