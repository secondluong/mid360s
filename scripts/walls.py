#!/usr/bin/env python3
"""Walls, as straight pieces, out of the points of the map.

On a big floor the cloud is hard to read: a wall is a band of dots among the
dots of everything else. What is drawn instead is the wall itself, a slab
from the floor to the ceiling along each straight piece found here. It is
found on the device, where every scan is at hand; what goes to MyView is a
few numbers a wall (wall_map.py publishes them, the relay passes them on).

How a wall is told from the rest: it stands, and it stays. A cell of plan
(CELL) is wall once points have been seen in it and right next to it over a
metre of height around the device (TALL of the BIN-high steps between LOW
and HIGH), each in several scans (SEEN): a ceiling or a table top is one
step high. With the ceiling seen over it, that metre has to be the one under
the ceiling: what stops short of it, with the ceiling going on above, stands
in the room (a cupboard, a shelf, a door's head) and is no wall (_stands;
REACH turns this off). And it is wall no longer once the lidar has seen through it to
something behind, more often than a wall would let it (_through): whoever
walks ahead of the device is a column of points too, a whole line of them
where a team went, but what is behind them shows once they have gone on. A
door that was shut and is open goes the same way.

A doorway is not a gap in the wall: the wall goes on over it. Where
something hangs in a cell from higher than a body is tall (_hung), with
nothing of its own under it, and the lidar has seen through under it
(_under), the cell is a wall's head and not wall (_stand). A stretch of
those in line with a wall is given out as a doorway, with the height its
head hangs down to (_doorways), and drawn as the wall from there up: a
frame to walk through. A gap with nothing over it stays a gap, and is where
the wall was not seen, or does end.

A window is a hole with wall under it as well. What is low in a cell, from
SILL over the floor to as high as a body is, is kept in steps like what
hangs (_hung, low). Where that comes no higher than LEDGE, with nothing over
it for GLASS steps (_ledge), has been there SILL_SEEN scans, and the lidar
has seen through over it (_through), the cell is a sill (_stand). A stretch
of those in line with a wall, the sill level along it and wall at both its
ends, is given out as a window with the heights of its sill and of its head
(_doorways); with no head hanging it is open to the top. On an outside
wall, high or repeated headers can also identify windows (_facade).
What somebody walked through is a doorway whatever was seen in it
(_walked). It takes a
sill seen from some metres off, as the lidar looks little downward, and
something seen through the window: one with only the sky behind it stays
a gap, and one with a curtain drawn is wall.

The cells that are wall are then joined into straight pieces (segments), a
tile of plan at a time, so that what changed can be sent again by itself:
"these are now the walls of this tile". A wall is one piece: its two faces,
seen from the two rooms it parts, and what stands against it are rows of
cells beside each other, and of pieces that run beside each other one is
kept (one_wall).

Where the device was carried there is no wall. A door that shuts behind
whoever goes through it (to a stairwell, of a lift) is wall every time it is
seen: the wall is drawn with a doorway where the path went through it
(_passed), WALKED wide and HEAD high, as nobody saw how wide or how high.

A floor is a height the device is carried at. The band of heights goes with
the device, so a floor is its walls whatever height the map gives it. What
it is drawn on is what has a ceiling over it (_roofed): squares of PLATE
that had PLATE_POINTS points overhead in one scan, PLATE_SEEN times, a
tile's given out as strips (strips) for a slab to be laid under the walls.
Points overhead with points under them are a wall on its way up, and no
ceiling: a wall with the sky over it has no floor along it.
A few points of ceiling, far off or through a door, lay no floor: the
squares they make, a few together with none about them, are left out
(whole).

And it is laid only where two walls are (two_walls, _faced): a square has to
have two of the walls given out facing it from different sides, each within
BETWEEN — the two walls of a corridor, the two of a corner. Under an eave
along a house, under a canopy or a tree there is a ceiling of a kind and one
wall or none: outdoors, and no floor of this map. The walls themselves are
given out by the ceiling seen by them as before (_roofless), with or without
floor drawn there.

A wall with no floor by it is usually not given out (_roofless): it was seen far
off, through a door or a window or out in the open, with no ceiling seen
there, and stands by itself away from everything that is drawn. Floor
within a square of it along OWN of its length (or half of it) keeps it.
Long continuous runs of tall wall cells need neither a roof nor a path.
In high halls, a walk along a well observed wall with no other wall
in between also counts (_hall_wall). So does the device having come
within WENT_BY of it (_went_by): a wall
somebody walked along outdoors is a wall. Its doorways and windows go with
it.

Stairs and lifts are drawn by neither. A height the device only held on
its way (a landing; where it stood on a flight) is no floor until it has
gone AWAY from where it came onto it, and nothing of it is given out. Where
it went on the stairs, off every floor, and where it stood in a lift's car
(_between), no wall is given out and no floor, on the floor it left and on
the one it came to (_hollow): the path is all there is of them.

No ROS, so it can be tested anywhere (test_walls.py).
"""

import math
import time

import numpy as np

CELL = 0.1          # m, a cell of plan
TILE_CELLS = 80
TILE = CELL * TILE_CELLS   # m, what is fitted and sent at a time
MARGIN = 20         # cells of the tiles next door fitted along: a wall is one line across the border, and as long there as it is

LOW, HIGH, BIN = -0.5, 1.5, 0.25   # m about the device: the heights a wall is looked for in, and their steps
TALL = 4            # of those steps with points in them: a metre that stands
SEEN = 3            # scans each of them had points in
PASS = 0.03         # m from where a cell's points lie that a ray went by, to have gone through them
BEYOND = 0.5        # m further that it has to have reached
GONE = 2            # times seen through that are let pass, and one more for every GONE_PER scans with points
GONE_PER = 4
THROUGH_EVERY = 2   # scans, of which one is looked at for what it saw through
LATELY = 20         # scans back a cell had points where a body would go, for the wall seen over it to keep it from being seen through there
NEAR, FAR = 0.6, 20.0   # m from the device: nearer is who carries it, further is too thin and too bent

GAP = 0.35          # m without wall cells along a line: an opening, the wall ends there
LEAST = 1.0         # m, a shorter piece is not drawn
OFF = 0.07          # m from the line a cell still belongs to it
CLEAR = 0.12        # m about a piece found in which no other is looked for
SAME = 0.05         # m a tile's pieces may have moved and not be given out again
FEW = 5             # cells on a line, below which there is nothing to find
AGAIN = 400         # points on a tile's wall cells after which it is first fitted again (then twice that, …)
MISSES = 12         # rows of cells in turn that were no wall, after which the looking stops
FILL = 0.85         # of a piece's length that has to be wall (filled)
RIDGE = 2.0         # times as many cells on a piece's line as in the strip as wide next to it on the
                    # emptier side: a wall is a line of cells with at most something standing against it (or
                    # its other face) on one side, what stands about in a room is a heap of them
LONG = 3.0          # m: a piece this long is a wall whichever way it runs
FULL_WALL = 1.5     # m of height and length for a well observed wall off the floor's main axes
WAYS = 18           # the ways a wall may run, 5° each from 0 to 90°: a wall across another runs the same way
KNOWN = 4.0         # m of rows of cells one way on a floor for its walls to run that way,
MOST = 1.5          # and so many times that another way for them to run that way instead
STILL = 0.03        # m a floor's heights may be out by before they are given anew
CROSS = 0.3         # m from the ends of both: nearer, two pieces meet (a corner, a T); further, they cross
HOLD = 0.7          # of FILL that keeps a piece once given out: walls that come and go are worse than either
BESIDE = 0.45       # m: two pieces this near, running the same way, are one wall (its two faces, or what stands against it)
TURN = 12.0         # degrees between two pieces that still run the same way
KEEPS = 1.25        # times as long as a piece given out another has to be to take its place

LEAVE = 1.2         # m of height from a floor at which the device is no longer on it
STEADY_S = 1.5      # s the height has to hold for the device to be on a floor
STEADY_M = 0.25
CARRIED = 1.3       # m above the floor the device is carried at: where the slabs are stood, as nothing sees the floor
TOP_STEP, TOP_FROM, TOP_TO = 0.05, 0.5, 6.0   # the ceiling: heights above the device, counted in steps
TOP_NEAR = 3.0      # m around the device the ceiling is read in
TOP_LEAST = 200     # points before it is believed

OPEN = 1.6          # m above the floor, as far as that is known (the device is carried at about CARRIED, and
                    # the map's heights run out by a hand or two): a doorway's head hangs no lower
TALLEST = 2.9       # m above it a doorway's head is at most. Higher up it is a beam, or the ceiling's coffers
HEAD_BIN = 0.1      # m, the steps of height a head is read in, from OPEN up,
HEADS = 16          # so many of them (to 3.2 m above the floor)
HANG = 3            # of them one on another, each seen in SEEN scans (one of them may be missing): something
                    # that hangs there (the wall over a door), where the flat of a ceiling is one of them or two
UNDER = 3           # scans that saw through under it
DOOR = 0.5          # m of wall with only its head there: a doorway. Less is a chink
DOOR_MAX = 2.6      # m: a wider lintel alone could be a beam across a hall
SINGLE = 1.3        # m: wider openings need more wall on each side than a single door
THICK = 0.25        # m from a wall's line (one face of it) its head may lie: as thick as a wall is
FRAME_OVERLAP = 0.6  # fraction of the wider frame shared by two estimates of a passage
LOWER = 1.0         # steps (HEAD_BIN) a doorway's head hangs lower than the ceiling to either side of it
ASIDE = (0.3, 0.4, 0.5, 0.6, 0.8)   # m from the wall's line the ceiling is looked for at, either side

WALKED = 0.9        # m of a wall, about where the device was carried through it, that is a doorway: a door's width
HEAD = 2.1          # m above the floor the head of such a doorway is taken to be: a door's height
STRIDE = 0.1        # m the device has moved for its path to go on
RUN = 4.0           # m/s: faster, it is not the device that moved but the map that was laid elsewhere (a lift's
                    # arrival on a floor mapped before): no path between the two
PAUSE = 1.0         # s without a pose, after which the path begins anew

PLATES = 16         # squares of floor along a tile's side
PLATE = TILE / PLATES   # m, 0.5
ROOF = 2.2          # m above the floor: what is seen higher (and no higher than TOP_TO above the device) is the
                    # ceiling. Lower are the heads of doors and what stands about in a room
PLATE_POINTS = 3    # points of ceiling over a square in one scan, for that scan to have seen a ceiling there,
PLATE_SEEN = 3      # and so many such scans: floor. Fewer is the thin edge of what the lidar reaches
STEM = 0.2          # m, a column of plan: points overhead with points lower in it (in the same scan) are a wall going up
SPECK = 8           # squares of floor that touch (2 m2): fewer by themselves are not given out
NEWS = 8            # squares of floor more in a tile, for it to be given out for that alone,
NEWS_SCANS = 50     # or so many scans since the first of them
BETWEEN = 10.0      # m from a square of floor to a wall that faces it, for that wall to be one of its two
PAST = 0.5          # m beyond a wall's end that a square is still faced by it: walls stop a little short of a corner
APART = 60.0        # degrees between the ways to two walls, for them to be two. Less, and they are on one side
                    # of the square: pieces of one wall, or a wall behind another

AWAY = 5.0          # m from where the device came onto a height it held, for that to be a floor: a landing is smaller
CLIMB = 0.3         # m of height off a floor it then left: from there on the device was on the stairs
STAIRS = 1.0        # m about its path there: the flight, and the walls it runs between
LIFT_S = 2.0        # s without a scan, and the height another by LEAVE after them: a lift
CAR = 2.0           # m about where the device stood in it: the car
STUB = 0.3          # m of a wall left by a flight or a car, or less: not given out

WENT_BY = 2.0       # m the device has come to a wall with no floor by it, for that wall to be given out
OWN = 1.0           # m of a piece with floor by it (or half of it, if that is less): the whole piece is given out
ALONG = 2.0         # m walked alongside a long, well observed wall in a high hall
HALL_REACH = 10.0   # m, limit for such a wall even with a good view of it

SILL = 0.5          # m above the floor: from there up to OPEN, what is low in a cell is read, in steps of HEAD_BIN
LOWS = int(round((OPEN - SILL) / HEAD_BIN))   # (so many of them)
LEDGE = 1.3         # m above the floor a sill comes up to at most: what is higher, a body does not look out over
GLASS = 5           # steps (HEAD_BIN) with nothing in them over what is low, and seen through there: a sill, with its window over it
SILL_SEEN = 20      # scans that had points on it. A sill is there all the while; who stands in a door is not
LEVEL = 1           # steps a sill's top may be higher or lower than it is along the window: a sill is level
WINDOW = 0.6        # fraction of the opening's length supported by a level sill or lintel
JAMB = 0.6          # m to the wall at a window's edge: rays may miss the very ends of a wide sill
ASSUMED_SILL = 0.9  # m above the floor, only for inferred facade windows
HIGH_HEAD = 2.5     # m: an unusually high head for a door

STEPS = int(round((HIGH - LOW) / BIN))
ABOVE = 1 << STEPS  # with the steps' bits: points were seen in the cell higher than HIGH
REACH = True        # with the ceiling seen over it, a wall has to reach up to it (WallMap(reach=...))
DOORWAYS = True     # doorways are looked for (WallMap(doorways=...)); without, they are gaps
WINDOWS = True      # windows are told from doorways (WallMap(windows=...)); without, they are doorways or gaps
FLOORED = True      # filter isolated walls without a floor, a visit or continuous tall returns
WALLED = True       # floor is laid only where two walls are about it (WallMap(walled=...))


def _stands(bits):
    """How many steps stand one on another under the highest thing seen in
    a cell (bits: its steps, and ABOVE). What reaches up to the ceiling is
    a wall; with the ceiling seen above it and nothing between, it is
    something standing in the room."""
    n, i = 0, STEPS - 1
    if not bits & ABOVE:
        while i >= 0 and not bits >> i & 1:
            i -= 1
    # One missing interior band can be occlusion. Require two observed
    # bands on each side, never bridge up to the ceiling or count the hole.
    skipped = False
    while i >= 0:
        if bits >> i & 1:
            n += 1
        elif not skipped and n >= 2 and i >= 2 and (bits >> (i - 2)) & 3 == 3:
            skipped = True
        else:
            break
        i -= 1
    return n


_STANDS = np.array([_stands(i) for i in range(2 * ABOVE)], dtype=np.uint8)
_COUNT = np.array([bin(i & (ABOVE - 1)).count("1") for i in range(2 * ABOVE)], dtype=np.uint8)   # the steps with points, wherever
_LOWEST = np.array([0] + [(i & -i).bit_length() - 1 for i in range(1, 1 << HEADS)], dtype=np.uint8)   # the lowest bit set
_HIGHEST = np.array([0] + [i.bit_length() - 1 for i in range(1, 1 << LOWS)], dtype=np.uint8)            # the highest


def _level(up):
    """The middle of the lowest run of bits of up, in steps: where a ceiling
    is, which is a step or two thick for the noise in it."""
    low = (up & -up).bit_length() - 1
    run = ((up >> low) + 1 & ~(up >> low)).bit_length() - 1      # so many bits set from there up
    return low + 0.5 * (run - 1)


_LEVEL = np.array([0.0] + [_level(i) for i in range(1, 1 << HEADS)], dtype=np.float32)
NONE = 255          # as a cell's head: it has none
_TH = np.radians(np.arange(180.0))
_COS, _SIN = np.cos(_TH), np.sin(_TH)
_RHO = 0.05         # m, the step lines are told apart by


def hanging(up):
    """Of a cell's steps of height with points in them (up: a bit each, the
    lowest first; an array of them), the steps that HANG and more go up
    from one on another, a step between two others counting too: where
    something hangs down to (the lowest bit set), if anything does."""
    up = up | ((up << 1) & (up >> 1))
    run = up.copy()
    for k in range(1, HANG):
        run &= up >> k
    return run


def filled(t, lo, hi):
    """How much of the stretch lo..hi the cells at t along it fill, 0 to 1:
    between two cells no more than a cell and a half counts as wall."""
    d = np.diff(np.r_[lo, np.sort(t), hi])
    return float(np.minimum(d, 1.5 * CELL).sum()) / max(hi - lo, 1e-9)


def _opening_step(t, values, lo, hi, *, lintel=False):
    """A level sill or lintel, measured by length along the opening.
    Two rows on opposite faces of a lintel must not outvote one sill."""
    valid = values != NONE
    if valid.sum() < 3:
        return None
    step = float(np.median(values[valid]))
    if lintel and np.ptp(values[valid]) > 2 * LEVEL:
        # Two faces can return a lower lintel and a higher beam at the
        # same positions. A median between them is not a real height.
        # Require the lower band on both sides, not two half-width steps.
        for level in np.unique(values[valid]):
            match = valid & (np.abs(values - float(level)) <= LEVEL)
            band = t[match]
            quarter = .25 * (hi - lo)
            if (len(band) >= 4 and band.min() <= lo + quarter and band.max() >= hi - quarter
                    and filled(band, lo, hi) >= WINDOW):
                return float(np.median(values[match]))
    same_height = t[np.abs(values - step) <= LEVEL]
    if len(same_height) >= 3 and filled(same_height, lo, hi) >= WINDOW:
        return step
    return None


def _backed(along, across, full, lo, hi):
    """A line fitted to a projecting lintel can miss the solid face just
    behind it. Require one continuous row on the same side, not two jambs
    or a mix of returns from opposite faces."""
    inside = (full != 0) & (along > lo) & (along < hi) & (np.abs(across) < THICK)
    if np.count_nonzero(inside) < FEW:
        return False
    along, across = along[inside], across[inside]
    for side in (across > 0, across < 0):
        row = np.sort(along[side])
        if len(row) >= FEW:
            gaps = np.diff(np.r_[lo, row, hi])
            if gaps.max() <= GAP and np.minimum(gaps, 1.5 * CELL).sum() >= FILL * (hi - lo):
                return True
    return False


def _walked_specks(t, wall, head, a, d, steps):
    """A lone return between two halves of a walked lintel is not a jamb.
    Ignore only that point in the opening fit, never a row of wall cells."""
    body = np.flatnonzero(wall)
    gaps = np.diff(t[body])
    for j in np.flatnonzero((gaps[:-1] > GAP) & (gaps[1:] > GAP)) + 1:
        left, k, right = body[j-1:j+2]
        lo, hi = t[left], t[right]
        if hi - lo > DOOR_MAX or not len(crossings(np.r_[a + d * lo, a + d * hi], steps)):
            continue
        sides = head[left+1:k], head[k+1:right]
        if all(np.count_nonzero(side != NONE) >= 3 for side in sides):
            values = head[left+1:right]
            if _opening_step(t[left+1:right], values, lo, hi, lintel=True) is not None:
                wall[k] = False


def _long_wall(s, tall):
    """Measure a continuous row of full-height cells, not the fitted line
    (which can include lintels). Count the neighbouring fit margin only
    beyond a tile edge. Never extend the actual output segment."""
    length = math.dist(s[:2], s[2:])
    if length < CELL or len(tall) < FEW:
        return False
    edge = (np.abs(s - np.round(s / TILE) * TILE) <= .01).reshape(2, 2).any(axis=1)
    if length + CELL < LONG and not edge.any():
        return False
    d = (s[2:] - s[:2]) / length
    rel = tall - s[:2]
    t = np.sort((rel @ d)[np.abs(rel @ [-d[1], d[0]]) < OFF])
    if not edge[0]:
        t = t[t >= 0]
    if not edge[1]:
        t = t[t <= length]
    for row in np.split(t, np.flatnonzero(np.diff(t) > GAP) + 1):
        if len(row) < FEW or row[0] > GAP or row[-1] < length - GAP:
            continue
        lo, hi = min(0., row[0]), max(length, row[-1])
        if hi - lo + CELL >= LONG and filled(row, lo, hi) >= FILL:
            return True
    return False


def _line(q):
    """The line through points q (n, 2): (a point on it, its direction)."""
    c = q.mean(axis=0)
    d = q - c
    sxx, syy, sxy = (d[:, 0] ** 2).sum(), (d[:, 1] ** 2).sum(), (d[:, 0] * d[:, 1]).sum()
    a = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    return c, np.array([math.cos(a), math.sin(a)])


def way(seg):
    """Which of the WAYS the piece seg runs."""
    return int(math.degrees(math.atan2(seg[3] - seg[1], seg[2] - seg[0])) % 90.0 / (90.0 / WAYS)) % WAYS


def segments(xy, gap=GAP, least=LEAST, ways=None, seen=None, solid=None, full=None):
    """The straight pieces the points xy (n, 2) lie along: (m, 4) of x1, y1, x2, y2.

    The longest line first (a Hough vote), each fitted to its own points and
    cut where the points leave a gap; what a piece took is not looked at
    again, so one wall is one piece however wide its band of points.

    ways (WAYS of bool): the ways the walls here are known to run. A piece
    shorter than LONG normally has to run one of them: the rows there
    are through a heap of things run any way, walls run the way the
    building does (or across it).
    seen (WAYS of float) is added to: the metres of row found each way,
    taken or not.
    solid (n of bool): which of the points are wall from the floor up; the
    others are a wall's head over a doorway, and go on the wall's line
    with it. A row of those alone is not a wall.
    full: repeated, tall columns with body-height returns. A short wall
    in a differently oriented wing needs that support along its length.
    """
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    out = []
    n = len(xy)
    if n < FEW:
        return np.zeros((0, 4))
    mid = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    p = xy - mid
    span = float(np.abs(p).max()) * 1.4143 + 4 * _RHO
    nr = int(2 * span / _RHO) + 3
    rho = p[:, 0:1] * _COS + p[:, 1:2] * _SIN            # (n, 180)
    vote = np.floor((rho + span) / _RHO).astype(np.int64) + np.arange(180) * nr
    acc = np.bincount(vote.ravel(), minlength=180 * nr).astype(np.int32).reshape(180, nr)
    wide = acc[:, :-2] + acc[:, 1:-1] + acc[:, 2:]       # a line may fall across two steps
    alive = np.ones(n, dtype=bool)
    missed = 0
    while missed < MISSES:                               # the most votes first: after so many rows that
        # were no wall, what is left is clutter
        k = int(wide.argmax())
        th, r = divmod(k, nr - 2)
        if wide[th, r] < FEW:
            break
        on = alive & (np.abs(rho[:, th] - ((r + 1.5) * _RHO - span)) < OFF + _RHO)
        took = np.zeros(n, dtype=bool)
        if on.sum() >= FEW:
            c, d = _line(p[on])
            rel = p - c
            along, across = rel @ d, rel @ np.array([-d[1], d[0]])
            on = alive & (np.abs(across) < OFF)
            idx = np.flatnonzero(on)
            idx = idx[np.argsort(along[idx])]
            cut = np.flatnonzero(np.diff(along[idx]) > gap) + 1
            for run in np.split(idx, cut):
                if len(run) < FEW:
                    continue
                c2, d2 = _line(p[run])
                if d2 @ d < 0:
                    d2 = -d2
                t = (p[run] - c2) @ d2
                length = float(t.max() - t.min())
                if length < least or filled(t, t.min(), t.max()) < FILL:
                    continue                             # too short, or more gaps than wall
                rel2 = p - c2
                a2, x2 = rel2 @ d2, rel2 @ np.array([-d2[1], d2[0]])
                beside = (np.abs(x2) >= OFF) & (np.abs(x2) < 3 * OFF) & (a2 >= t.min()) & (a2 <= t.max())
                if len(run) < RIDGE * min((beside & (x2 > 0)).sum(), (beside & (x2 < 0)).sum()):
                    continue                             # a row through a heap
                if solid is not None and solid[run].sum() < FEW:
                    continue                             # something hanging, with no wall under any of it
                if seen is not None:
                    seen[way(np.r_[0.0, 0.0, d2])] += length
                # Into a corner: the wall it meets there took the last of its points.
                ends = a2[~alive & (np.abs(x2) < OFF) & (a2 > t.min() - CLEAR - CELL) & (a2 < t.max() + CLEAR + CELL)]
                lo, hi = min(t.min(), ends.min(initial=np.inf)), max(t.max(), ends.max(initial=-np.inf))
                took |= alive & (np.abs(x2) < CLEAR) & (a2 > lo - CLEAR) & (a2 < hi + CLEAR)
                if length < LONG and ways is not None and not ways[way(np.r_[0.0, 0.0, d2])]:
                    if full is None or length < FULL_WALL or filled(t[full[run]], t.min(), t.max()) < FILL:
                        continue
                out.append(np.r_[c2 + lo * d2 + mid, c2 + hi * d2 + mid])
        if took.any():
            missed = 0
            alive &= ~took
            less = np.bincount(vote[took].ravel(), minlength=180 * nr).astype(np.int32).reshape(180, nr)
            acc -= less
            wide -= less[:, :-2] + less[:, 1:-1] + less[:, 2:]
        else:
            # Points in a row that are no wall: this line is not looked along again.
            missed += 1
            for a in range(th - 2, th + 3):
                acc[a % 180, max(0, r - 2):r + 5] = 0
                wide[a % 180] = acc[a % 180, :-2] + acc[a % 180, 1:-1] + acc[a % 180, 2:]
    return np.array(out).reshape(-1, 4)


def held(seg, xy):
    """Whether the cells at xy still make the piece seg, by the lesser measure
    that keeps a piece (HOLD)."""
    a, b = np.asarray(seg[:2], dtype=np.float64), np.asarray(seg[2:], dtype=np.float64)
    length = float(np.hypot(*(b - a)))
    if length < CELL or not len(xy):
        return False
    d = (b - a) / length
    rel = xy - a
    along, across = rel @ d, rel @ np.array([-d[1], d[0]])
    within = (along > -CELL) & (along < length + CELL)
    on = within & (np.abs(across) < OFF)
    if not on.any() or filled(along[on], 0.0, length) < HOLD * FILL:
        return False
    beside = within & (np.abs(across) >= OFF) & (np.abs(across) < 3 * OFF)
    return on.sum() >= HOLD * RIDGE * min((beside & (across > 0)).sum(), (beside & (across < 0)).sum())


def covers(seg, other):
    """Whether the piece `other` runs where the piece seg does (its middle and
    both its ends lie along `other`)."""
    a, b = np.asarray(other[:2], dtype=np.float64), np.asarray(other[2:], dtype=np.float64)
    length = float(np.hypot(*(b - a)))
    if length < CELL:
        return False
    d = (b - a) / length
    ends = np.asarray(seg, dtype=np.float64).reshape(2, 2)
    rel = np.vstack([ends, ends.mean(axis=0)]) - a
    along, across = rel @ d, rel @ np.array([-d[1], d[0]])
    return bool((np.abs(across) < CLEAR + OFF).all() and -CLEAR < along[2] < length + CLEAR)


def uncrossed(segs, first=0, least=None):
    """The pieces segs (m, 4) with none going through another: walls meet,
    they do not cross. Of two that do, the one among the first `first` stays
    whole, else the longer, and the other is cut where it goes through it; a
    part shorter than a piece may be is dropped (as are the rows found
    through a heap of things, which cross each other)."""
    least = LEAST if least is None else least
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    todo = [segs[i] for i in np.lexsort((-length, np.arange(len(segs)) >= first))]
    out = []
    while todo:
        s = todo.pop(0)
        a, r = s[:2], s[2:] - s[:2]
        length = float(np.hypot(*r))
        for o in out:
            c, q = o[:2], o[2:] - o[:2]
            den = r[0] * q[1] - r[1] * q[0]
            if abs(den) < 1e-9:
                continue
            t = ((c[0] - a[0]) * q[1] - (c[1] - a[1]) * q[0]) / den * length
            u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den * float(np.hypot(*q))
            if CROSS < t < length - CROSS and CROSS < u < float(np.hypot(*q)) - CROSS:
                x = a + r * (t / length)
                todo = [p for p in (np.r_[a, x], np.r_[x, s[2:]]) if np.hypot(*(p[2:] - p[:2])) >= least] + todo
                break
        else:
            out.append(s)
    return np.array(out).reshape(-1, 4)


def one_wall(segs, first=0, least=None):
    """The pieces segs (m, 4) with none running beside another: a wall is
    one piece, though it has two faces (seen from the two rooms it parts)
    and things stand against it. Of two that run the same way (TURN) within
    BESIDE of each other, the longer stays, one of the first `first` (given
    out before) counting KEEPS times its length. The other keeps what
    reaches past it, if that is a piece by itself; a shorter end is dropped,
    or, where it lies along the one that stays (the same row of cells,
    found in two parts), that one is drawn as far."""
    least = LEAST if least is None else least
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    if len(segs) < 2:
        return segs
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    todo = [segs[i] for i in np.argsort(-length * np.where(np.arange(len(segs)) < first, KEEPS, 1.0), kind="stable")]
    cos = math.cos(math.radians(TURN))
    out = []
    while todo:
        s = todo.pop(0)
        a, b = s[:2], s[2:]
        ls = float(np.hypot(*(b - a)))
        for k, o in enumerate(out if ls > CELL else ()):
            c, e = o[:2], o[2:]
            lo = float(np.hypot(*(e - c)))
            d = (e - c) / lo
            if abs(float((b - a) @ d)) < cos * ls:
                continue
            # s along o: where its ends fall, and the part of it that runs beside o
            t0, t1 = float((a - c) @ d), float((b - c) @ d)
            near, far = max(-CLEAR, min(t0, t1)), min(lo + CLEAR, max(t0, t1))
            if far - near < 2 * CELL:
                continue              # past its end, or only just beside it
            u0, u1 = sorted(((near - t0) / (t1 - t0), (far - t0) / (t1 - t0)))
            n = np.array([-d[1], d[0]])
            if max(abs(float((a + (b - a) * u - c) @ n)) for u in (u0, u1)) >= BESIDE:
                continue
            rest = []
            for v0, v1 in ((0.0, u0), (u1, 1.0)):
                if (v1 - v0) * ls >= least:
                    rest.append(np.r_[a + (b - a) * v0, a + (b - a) * v1])
                elif (v1 - v0) * ls > CELL and abs(float((a + (b - a) * (v0 if v0 == 0.0 else v1) - c) @ n)) < CLEAR + OFF:
                    # the same wall goes on that far: the piece that stays is drawn to there
                    t = t0 + (t1 - t0) * (v0 if v0 == 0.0 else v1)
                    c, e = (c + d * min(t, 0.0), c + d * max(t, lo))
                    out[k] = o = np.r_[c, e]
                    lo = float(np.hypot(*(e - c)))
            todo = rest + todo
            break
        else:
            out.append(s)
    return np.array(out).reshape(-1, 4)


def same(a, b, by):
    """Whether the rows a are the rows b to within `by` (a number, or one for each column)."""
    return a.shape == b.shape and (not len(a) or bool((np.abs(a - b) <= by).all()))


def clip(seg, x0, y0, x1, y1):
    """The part of the piece seg (x1, y1, x2, y2) inside the box, or None."""
    ax, ay, bx, by = seg
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t1 - t0 <= 0:
        return None
    return (ax + t0 * dx, ay + t0 * dy, ax + t1 * dx, ay + t1 * dy)


def crossings(seg, steps, *, indexed=False):
    """Where the steps (k, 4: from x, y to x, y) of a path go through the
    piece seg: metres along it, optionally paired with the step indices."""
    a = np.asarray(seg[:2], dtype=np.float64)
    r = np.asarray(seg[2:4], dtype=np.float64) - a
    steps = np.asarray(steps, dtype=np.float64).reshape(-1, 4)
    p, q = steps[:, :2], steps[:, 2:] - steps[:, :2]
    den = q[:, 0] * r[1] - q[:, 1] * r[0]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    w = a - p
    on_step = (w[:, 0] * r[1] - w[:, 1] * r[0]) / den        # 0 to 1 along the step
    on_seg = (w[:, 0] * q[:, 1] - w[:, 1] * q[:, 0]) / den   # 0 to 1 along the piece
    hit = ok & (on_step >= 0.0) & (on_step <= 1.0) & (on_seg >= 0.0) & (on_seg <= 1.0)
    distances = on_seg[hit] * float(np.hypot(*r))
    return (np.flatnonzero(hit), distances) if indexed else distances


def _frame_projection(frame, other, overlap):
    """Project a nearby parallel frame onto the first, in metres. Allow
    one wall thickness plus the fitting tolerance, not a second wall."""
    a = frame[:2]
    r = frame[2:4] - a
    length = math.hypot(*r)
    width = math.dist(other[:2], other[2:4])
    if min(length, width) < DOOR:
        return None
    d = r / length
    delta = other[:4].reshape(2, 2) - a
    u = delta @ d
    if (abs(u[1] - u[0]) < math.cos(math.radians(TURN)) * width
            or np.max(np.abs(delta @ [-d[1], d[0]])) > THICK + OFF
            or min(length, max(u)) - max(0., min(u)) < overlap * max(length, width)):
        return None
    return u


def _single_passages(doors, steps, assumed_head):
    """Both faces of a thick partition can vote for the same walked
    opening, even when the two wall pieces stop on opposite sides of it.
    Keep the wider frame, without extending it or joining adjacent doors."""
    if len(doors) < 2 or steps is None or not len(steps):
        return doors
    # Only compare frames at the assumed height. Keep different measured
    # heights and short pieces clipped at a tile boundary.
    lengths = np.hypot(doors[:, 2] - doors[:, 0], doors[:, 3] - doors[:, 1])
    candidates = np.flatnonzero((lengths >= DOOR) & (np.abs(doors[:, 4] - assumed_head) < 0.01))
    if len(candidates) < 2:
        return doors
    keep = np.ones(len(doors), dtype=bool)
    steps = np.asarray(steps)
    walked = {i: crossings(doors[i], steps, indexed=True) for i in candidates}
    order = sorted((i for i in candidates if len(walked[i][0])), key=lambda i: -lengths[i])
    if len(order) < 2:
        return doors
    # The path in a tile can stop and resume on a later visit.
    breaks = np.r_[0, np.cumsum(np.any(steps[1:, :2] != steps[:-1, 2:], axis=1))]
    max_steps = math.ceil(math.hypot(THICK + OFF, THICK) / STRIDE) + 1
    for at, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[at + 1:]:
            if not keep[j]:
                continue
            u = _frame_projection(doors[i], doors[j], FRAME_OVERLAP)
            if u is None:
                continue
            # Every crossing of the shorter frame must also be accounted
            # for by the wider frame, on the same pass through the wall.
            ii, x = walked[i]
            jj, y = walked[j]
            hits = u[0] + y * (u[1] - u[0]) / lengths[j]
            if all(np.any((np.abs(ii - k) <= max_steps) & (breaks[ii] == breaks[k])
                          & (np.abs(x - hit) <= THICK)) for k, hit in zip(jj, hits)):
                keep[j] = False
    return doors[keep]


def strips(cells, x0, y0):
    """The squares of floor of a tile (cells: PLATES by PLATES of bool, [i, j]
    the square i along x and j along y from the corner x0, y0) as strips:
    (k, 5) of x1, y1, x2, y2 along the middle of each and its width. They
    lie side by side and none on another; a square the four next to it are
    floor is taken for floor too (a column, a gap between two rays)."""
    c = np.asarray(cells, dtype=bool).reshape(PLATES, PLATES)
    pad = np.pad(c, 1, mode="constant")
    c = c | (pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
    out, going = [], {}                                   # going: (j from, to) → the row it began in
    for i in range(PLATES + 1):
        runs = set()
        if i < PLATES:
            edge = np.flatnonzero(np.diff(np.r_[0, c[i].astype(np.int8), 0]))
            runs = set(zip(edge[::2].tolist(), edge[1::2].tolist()))
        for run in sorted(set(going) - runs):
            i0, (j0, j1) = going.pop(run), run
            if i - i0 >= j1 - j0:                             # the longer way is the strip's
                y = y0 + 0.5 * (j0 + j1) * PLATE
                out.append((x0 + i0 * PLATE, y, x0 + i * PLATE, y, (j1 - j0) * PLATE))
            else:
                x = x0 + 0.5 * (i0 + i) * PLATE
                out.append((x, y0 + j0 * PLATE, x, y0 + j1 * PLATE, (i - i0) * PLATE))
        for run in runs:
            going.setdefault(run, i)
    return np.round(np.array(sorted(out)).reshape(-1, 5), 2)


def squares(xy, side):
    """The squares of plan, side m each, that the points xy lie in: which
    (n, 2, counted from the map's origin), and a number for each that no
    other square has."""
    p = np.floor(np.asarray(xy) / side).astype(np.int64)
    return p, (p[:, 0] << 32) + (p[:, 1] & 0xFFFFFFFF)


def whole(cells, a, b, least=SPECK):
    """The squares [a:b, a:b] of cells (bool, [i, j]) without those that are
    fewer than `least` together: together are squares that touch, at a
    side or at a corner, anywhere in cells."""
    n, m = cells.shape
    left = cells.tolist()
    out = np.zeros((b - a, b - a), dtype=bool)
    for i in range(a, b):
        for j in range(a, b):
            if not left[i][j]:
                continue
            left[i][j] = False
            clump, at = [(i, j)], 0
            while at < len(clump):
                p, q = clump[at]
                at += 1
                for u in range(max(p - 1, 0), min(p + 2, n)):
                    row = left[u]
                    for v in range(max(q - 1, 0), min(q + 2, m)):
                        if row[v]:
                            row[v] = False
                            clump.append((u, v))
            if len(clump) >= least:
                for p, q in clump:
                    if a <= p < b and a <= q < b:
                        out[p - a, q - a] = True
    return out


def two_walls(at, segs, reach=BETWEEN, past=PAST, apart=APART):
    """Which of the points at (n, 2) have two walls about them: (n,) of bool.
    A piece of segs (k, 4) faces a point that lies level with it (or no more
    than `past` beyond an end of it) and within `reach` of its line. Two
    that face it from ways `apart` degrees from each other or more are two
    walls: those of a corridor, of a corner. Pieces of one wall, or a wall
    with another behind it, are on one side of the point and count once."""
    at = np.asarray(at, dtype=np.float64).reshape(-1, 2)
    segs = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
    r = segs[:, 2:] - segs[:, :2]
    length = np.hypot(r[:, 0], r[:, 1])
    segs, r, length = segs[length > 1e-6], r[length > 1e-6], length[length > 1e-6]
    if not len(at) or not len(segs):
        return np.zeros(len(at), dtype=bool)
    d = r / length[:, None]
    wx, wy = at[:, None, 0] - segs[None, :, 0], at[:, None, 1] - segs[None, :, 1]
    along = wx * d[:, 0] + wy * d[:, 1]
    off = wx * d[:, 1] - wy * d[:, 0]                      # to the right of the piece, as it runs
    faces = (along >= -past) & (along <= length + past) & (np.abs(off) <= reach)
    # The way from the point to the wall: across the piece, towards it.
    to = np.arctan2(-d[:, 0], d[:, 1])[None, :] + np.where(off > 0.0, math.pi, 0.0)
    # From one of them, how far round the others are: all within less than `apart`, and there is one side only.
    one = to[np.arange(len(at)), faces.argmax(axis=1)]
    round_ = np.where(faces, (to - one[:, None] + math.pi) % (2.0 * math.pi) - math.pi, 0.0)
    return round_.max(axis=1) - round_.min(axis=1) >= math.radians(apart) - 1e-9


class Ground:
    """The floor of a tile: which of its squares have a ceiling over them."""
    __slots__ = ("seen", "cells", "strips", "grown", "since", "held")

    def __init__(self):
        self.seen = np.zeros(PLATES * PLATES, dtype=np.uint8)   # scans that saw a ceiling over each, up to PLATE_SEEN
        self.cells = np.zeros(PLATES * PLATES, dtype=bool)      # floor
        self.strips = np.zeros((0, 5))                          # as given out (strips)
        self.grown = 0                                          # squares more since then,
        self.since = 0                                          # the first of them in this scan
        self.held = False                                       # some of its squares were too few together to give out


class Tile:
    __slots__ = ("seen", "bits", "sx", "sy", "n", "scans", "mark", "gone", "dead", "wall", "segs", "metres", "hits", "again",
                 "up1", "up2", "up", "hang", "hangs", "under", "head", "walls", "doors", "low", "bare", "hall",
                 "lo1", "lo2", "lo", "lows", "ledge", "ledges", "over", "sill", "wins")

    def __init__(self):
        k = TILE_CELLS * TILE_CELLS
        self.seen = np.zeros((k, STEPS + 1), dtype=np.uint8)   # scans each step of height had points in, up to SEEN; the last: higher than HIGH
        self.bits = np.zeros(k, dtype=np.uint16)   # the steps that had them SEEN times, a bit each (and ABOVE)
        self.scans = np.zeros(k, dtype=np.uint16)  # scans the cell had points in
        self.mark = np.zeros(k, dtype=np.uint32)   # the last of them,
        self.low = np.zeros(k, dtype=np.uint32)    # and the last that had them where a body would go (lower than OPEN)
        self.gone = np.zeros(k, dtype=np.uint16)   # scans it was seen through
        self.dead = np.zeros(k, dtype=bool)        # more often than a wall would be
        self.sx = np.zeros(k)                      # the points' sum, from the tile's corner
        self.sy = np.zeros(k)
        self.n = np.zeros(k, dtype=np.uint32)
        self.wall = np.zeros(k, dtype=bool)        # it stands (_stand): a wall
        self.up1 = np.zeros(k, dtype=np.uint16)    # the steps of height from OPEN up that had points in one scan, a bit each,
        self.up2 = np.zeros(k, dtype=np.uint16)    # in two,
        self.up = np.zeros(k, dtype=np.uint16)     # and in SEEN
        self.hang = np.zeros(k, dtype=bool)        # HANG of those one on another, and not from the lowest up
        self.hangs = False                         # any of its cells has
        self.under = np.zeros(k, dtype=np.uint8)   # scans that saw through under that
        self.head = np.full(k, NONE, dtype=np.uint8)   # the step a doorway's head hangs down to there (_stand), or NONE
        self.lo1 = np.zeros(k, dtype=np.uint16)    # the steps of height from SILL up to OPEN that had points in one scan,
        self.lo2 = np.zeros(k, dtype=np.uint16)    # in two,
        self.lo = np.zeros(k, dtype=np.uint16)     # and in SEEN
        self.lows = np.zeros(k, dtype=np.uint8)    # scans that had points in any of them, up to SILL_SEEN
        self.ledge = np.full(k, NONE, dtype=np.uint8)  # the step what is low there comes up to, with GLASS steps of nothing over it, or NONE
        self.ledges = False                        # any of its cells has
        self.over = np.zeros(k, dtype=np.uint8)    # scans that saw through over that
        self.sill = np.full(k, NONE, dtype=np.uint8)   # the step a window's sill comes up to there (_stand), or NONE
        self.segs = np.zeros((0, 4))               # the lines its walls were last found to lie along,
        self.walls = np.zeros((0, 4))              # and what was given out: where they stand from the floor up,
        self.doors = np.zeros((0, 5))              # the doorways in them (x1, y1, x2, y2, the height of the head),
        self.wins = np.zeros((0, 6))               # and the windows (x1, y1, x2, y2, the heights of the sill and of the head)
        self.bare = False                          # some of what was found is not given out: no floor by it (_roofless)
        self.hall = False                          # long roofless wall: check for intervening walls when nearby lines change
        self.metres = np.zeros(WAYS)               # the rows of cells found at the last fit, by the way they run
        self.hits = 0                              # scans' worth of points on its wall cells
        self.again = AGAIN                         # at how many it is fitted again, the cells by then better known


class Level:
    """A floor: a height the device is carried at, and the walls seen from it."""

    def __init__(self, ident, z, real=True):
        self.id = ident
        self.real = real         # a floor, and not a height held on the stairs: the device went AWAY on it
        self.came = None         # where the device came onto it, (x, y), while that is not known
        self.void = {}           # (tx, ty) → (PLATES, PLATES) of bool: the squares that are stairs, or a lift's car
        self.z = z               # the device's height in the map while on it, m
        self.z_first = z
        self.sample_z = z        # local, steady reference for measuring sills and heads
        self.draw_z = z          # common reference for all openings drawn on the floor
        self.tiles = {}          # (tx, ty) → Tile
        self.ground = {}         # (tx, ty) → Ground: the floor there (under a ceiling), walls or none
        self.laid = set()        # tiles with more floor than was given out
        self.path = {}           # (tx, ty) → [(x1, y1, x2, y2)]: the steps of the device's path that begin or end there
        self.stale = set()       # tiles to fit again
        self.dress = set()       # tiles whose lines are as they were, but what is given out of them may not be (_dress)
        self.been = {}           # (tx, ty) → (PLATES, PLATES) of bool: the squares the device has come within WENT_BY of
        self.anchors = {}        # walls independently visible before joining across a roofless tile
        self.faced = {}          # (tx, ty) → (PLATES, PLATES) of bool: the squares with two walls about them (_faced),
        self.reface = set()      # and the tiles where that is to be worked out again: a wall within reach is another
        self.known = set()       # tiles in which more is known of what hangs: which cells stand is worked out again
        self.tops = np.zeros(int((TOP_TO - TOP_FROM) / TOP_STEP), dtype=np.int64)
        self.said = None         # what about() last gave
        self.best = None         # which of the WAYS its walls run (run()), once known,
        self.ways = np.zeros(WAYS, dtype=bool)     # and that with the one either side of it

    def top(self):
        """The ceiling above the device, m, or None if too little of it was seen."""
        if self.tops.sum() < TOP_LEAST:
            return None
        return TOP_FROM + (int(self.tops.argmax()) + 0.5) * TOP_STEP

    def run(self):
        """Works out which way the walls of the floor run (ways) from the rows
        of cells found in its tiles; whether that is no longer what it was.
        It is one way, and across it: the way most metres of row run, once
        there are KNOWN of them, and another only when it has MOST times
        as many."""
        metres = np.zeros(WAYS)
        for tile in self.tiles.values():
            metres += tile.metres
        metres = metres + 0.5 * (np.roll(metres, 1) + np.roll(metres, -1))    # 5° either side counts half
        best = int(metres.argmax())
        if metres[best] < KNOWN or (self.best is not None and metres[best] < MOST * metres[self.best]):
            best = self.best
        if best == self.best:
            return False
        self.best = best
        self.ways = np.zeros(WAYS, dtype=bool)
        self.ways[[(best - 1) % WAYS, best, (best + 1) % WAYS]] = True
        return True

    def about(self, carried=CARRIED):
        """The floor as the messages give it. The heights stay as they were last
        given until one is out by more than STILL: a centimetre this way and
        that is not news, and every slab of the floor would be stood again."""
        top = self.top()
        now = {"id": self.id, "z": self.z, "z0": self.z - carried,
               "z1": self.z + (top if top is not None else HIGH), "ceiling": top is not None}
        was = self.said
        if (was is None or was["ceiling"] != now["ceiling"]
                or any(abs(now[k] - was[k]) > STILL for k in ("z", "z0", "z1"))):
            for k in ("z", "z0", "z1"):
                now[k] = round(now[k], 2) + 0.0          # no -0.0
            self.said = now
        return dict(self.said)


class WallMap:
    def __init__(self, carried=CARRIED, far=FAR, reach=None, doorways=None, windows=None, floored=None,
                 walled=None, between=None):
        self.carried = carried
        self.far = far
        self.reach = REACH if reach is None else reach
        self.doorways = DOORWAYS if doorways is None else doorways
        self.windows = self.doorways and (WINDOWS if windows is None else windows)   # an opening is looked for as a doorway is
        self.floored = FLOORED if floored is None else floored
        self.walled = WALLED if walled is None else walled
        self.between = BETWEEN if between is None else between   # m to each of the two walls
        self.open = OPEN - carried      # m above the device: a doorway's head hangs no lower
        self.bodies = min(STEPS, max(0, int((self.open - LOW) / BIN + 1e-6)))   # the steps of height a body is in,
        self.body = (1 << self.bodies) - 1                                       # a bit each
        self.tallest = int(round((TALLEST - OPEN) / HEAD_BIN))   # the steps below that
        self.roof = ROOF - carried      # m above the device: the ceiling is no lower
        self.levels = []
        self.on = None           # the Level the device is on
        self.heights = []        # (t, z) of the last seconds
        self.at = None           # where the device was last, (x, y)
        self.scan = 0            # scans so far
        self.scanned = None      # when the last scan was
        self.trail = []          # (t, x, y, z) of the device at the scans of the last seconds
        self.trip = None         # the stairs the device is on, since it left a floor (_between)
        self.rode = None         # (x, y) where a lift took it from, until the floor it let it out on is known
        self.went = None         # where the squares it has come by were last marked: (the floor, x, y)
        self.pose = None         # the last pose walk() was given: (the floor it was on, t, x, y)
        self.trod = None         # where the path has come to on that floor, (x, y)

    # — floors —

    def _level(self, t, z):
        h = self.heights
        if h and t < h[-1][0]:
            del h[:]
        h.append((t, z))
        while h[-1][0] - h[0][0] > STEADY_S + 1.0:
            h.pop(0)
        zs = [v for _, v in h]
        steady = h[-1][0] - h[0][0] >= STEADY_S and max(zs) - min(zs) < STEADY_M
        on = self.on
        if on is not None and abs(z - on.z) < LEAVE:
            if steady and len(h) > 1:
                # A floor is not flat to the centimetre, and the map bends a little.
                on.z += (z - on.z) * min(1.0, (h[-1][0] - h[-2][0]) / 20.0)
                # Keep small hand movements out of the height bins. Once the
                # level has drifted, measure locally, not against the entrance.
                local = sum(zs) / len(zs)
                if on.sample_z != on.z_first or abs(local - on.z_first) > STEADY_M:
                    on.sample_z = local
            return on
        self.on = None
        if not steady:
            return None          # on the stairs
        for lv in sorted(self.levels, key=lambda lv: abs(z - lv.z)):
            if abs(z - lv.z) < LEAVE:
                self.on = lv
                if abs(z - lv.sample_z) > STEADY_M:
                    lv.sample_z = z
                break
        else:
            self.on = Level(len(self.levels), z, real=not self.levels)   # where it starts, the device is on a floor
            self.levels.append(self.on)
        return self.on

    # — the device's path —

    def walk(self, t, x, y, z=None):
        """The device is at x, y (and height z) at time t, on the floor the
        last scan found it on: its path there goes on, a step for every
        STRIDE. Where a step goes through a wall given out, the tile is
        fitted again (_passed).

        That floor is only as good as the scan is new. A lift's car is not
        scanned, and what is seen on leaving it is held back until the map is
        laid on the floor arrived at (map_frame.py), the poses going on
        meanwhile where the map is not yet: with no scan this last second,
        or the height not that floor's, the device is on no floor here."""
        lv, was = self.on, self.pose
        if lv is not None and (self.scanned is None or abs(t - self.scanned) > PAUSE
                               or (z is not None and abs(z - lv.z) >= LEAVE)):
            lv = None
        self.pose = (lv, t, x, y)
        if lv is None or was is None or was[0] is not lv:
            self.trod = None
            return
        dt, moved = t - was[1], math.hypot(x - was[2], y - was[3])
        if dt <= 0 or dt > PAUSE or moved > RUN * dt + STRIDE:
            self.trod = None                  # not walked: the map was laid elsewhere, or the poses stopped
            return
        if self.trod is None:
            self.trod = (was[2], was[3])
        ax, ay = self.trod
        if math.hypot(x - ax, y - ay) < STRIDE:
            return
        self.trod = (x, y)
        step = (ax, ay, x, y)
        for key in {(int(ax // TILE), int(ay // TILE)), (int(x // TILE), int(y // TILE))}:
            lv.path.setdefault(key, []).append(step)
            tile = lv.tiles.get(key)
            if tile is not None and any(len(crossings(s, [step])) for s in tile.walls):
                lv.stale.add(key)
            elif tile is not None and any(len(crossings(w[:4], [step])) for w in tile.wins):
                lv.dress.add(key)
            elif tile is not None and self.doorways:
                # A path can cross just beyond a fitted end, in a gap with
                # no lintel returns at all.
                for s in tile.segs:
                    r = s[2:] - s[:2]
                    extent = r * (DOOR_MAX / max(CELL, math.hypot(*r)))
                    if len(crossings(np.r_[s[:2] - extent, s[2:] + extent], [step])):
                        lv.dress.add(key)
                        break

    def _passed(self, lv, key, stand, doors):
        """The walls of a tile (stand, doors: as _doorways gives them) with a
        doorway wherever the device's path goes through one: WALKED wide
        about where it did, as far as the piece goes, and HEAD high. What
        is left of the wall to either side is drawn however short."""
        steps = lv.path.get(key)
        if not steps or not len(stand):
            return stand, doors
        steps = np.array(steps)
        head = lv.draw_z - self.carried + HEAD
        out, more = [], []
        for s in stand:
            a, r = s[:2], s[2:] - s[:2]
            length = float(np.hypot(*r))
            at = np.sort(crossings(s, steps)) if length > CELL else ()
            if not len(at):
                out.append(s)
                continue
            d = r / length
            spans = []
            for u in at:
                lo, hi = max(0.0, u - 0.5 * WALKED), min(length, u + 0.5 * WALKED)
                if spans and lo <= spans[-1][1] + CELL:
                    spans[-1][1] = hi
                else:
                    spans.append([lo, hi])
            end = 0.0
            for lo, hi in spans:
                if lo - end > CELL:
                    out.append(np.r_[a + d * end, a + d * lo])
                else:
                    lo = end                              # too little wall for one: the doorway from there
                if length - hi <= CELL:
                    hi = length
                more.append(np.r_[a + d * lo, a + d * hi, head])
                end = hi
            if length - end > CELL:
                out.append(np.r_[a + d * end, s[2:]])
        if not more:
            return stand, doors
        return (np.round(np.array(out).reshape(-1, 4), 2),
                np.round(np.vstack([np.asarray(doors).reshape(-1, 5), np.array(more)]), 2))

    def _walked(self, lv, key, doors, wins):
        """The doorways of a tile and its windows (as _doorways gives them):
        a window the device's path goes through is none. It is a doorway,
        HEAD high, whatever was seen low in it."""
        steps = lv.path.get(key)
        if not steps or not len(wins):
            return doors, wins
        through = np.array([len(crossings(w[:4], steps)) > 0 for w in wins], dtype=bool)
        if not through.any():
            return doors, wins
        more = np.c_[wins[through, :4], np.full(int(through.sum()), lv.draw_z - self.carried + HEAD)]
        return np.round(np.vstack([np.asarray(doors).reshape(-1, 5), more]), 2), wins[~through]

    # — stairs and lifts —

    def _between(self, t, x, y, z, was, lv):
        """The device at this scan (on the floor lv, or on none; on was at the
        scan before): whether it is between floors, and what of the floors
        is stairs or a lift for that.

        Off a floor with the scans coming all the while, it is on the stairs
        (trip) until it is on a floor again, the heights it holds on the way
        being landings: floors only once it has gone AWAY on one. Where it
        went meanwhile is stairs on the floor it left, on the one it comes
        to, and on those landings should they turn out floors. That is where
        its height went on changing: the steps before the first of a flight
        and after the last are at the floor's height (CLIMB), and are floor.

        With no scans for LIFT_S and its height another after, it rode a
        lift: the car is where the last scan found it, on the floor it was
        on. On the floor it comes to, if that is a new one, the car is there
        as well: a new floor's map begins where the old one's was left
        (map_frame.py), and nothing is seen until the device is 8 s out of
        the car, so where the scans begin again is not it. A floor mapped
        before has its map laid back on it there, by how much is not known
        here: the car is where the device once rode from, or not marked.
        Either way a lift stops at floors, and this is one."""
        trip = self.trip
        last = self.trail[-1] if self.trail else None
        if last is not None and t - last[0] > LIFT_S:
            # On the stairs it is Point-LIO that was away, and the stairs go on.
            if abs(z - last[3]) >= LEAVE and (was is not None or trip is None):
                if was is not None:
                    self._hollow([was], self._about(last[1], last[2], CAR))
                self.rode, self.trip, trip, was = (last[1], last[2]), None, None, None
            del self.trail[:]
        if lv is None:
            if trip is None and was is not None:
                trip = self.trip = {"of": [was], "cells": set(), "open": [], "wait": []}
                for _, px, py, pz in reversed(self.trail):
                    if abs(pz - was.z) < CLIMB:
                        break
                    trip["open"].insert(0, (px, py, pz))
            elif trip is not None and was is not None:
                self._stairs(trip, trip["wait"])          # off a landing: what it walked of it
                trip["wait"] = []
            if trip is not None:
                self._stairs(trip, [p for p in trip["open"] if abs(p[2] - z) >= CLIMB])
                trip["open"] = [p for p in trip["open"] if abs(p[2] - z) < CLIMB] + [(x, y, z)]
        elif trip is not None:
            if lv is not was:
                self._stairs(trip, [p for p in trip["open"] if abs(p[2] - lv.z) >= CLIMB])
                trip["wait"] = [p for p in trip["open"] if abs(p[2] - lv.z) < CLIMB]
                trip["open"] = []
                if lv not in trip["of"]:
                    trip["of"].append(lv)
                    self._hollow([lv], trip["cells"])
            if lv.real:
                self.trip = None                          # on a floor: what it walked of it is floor
            else:
                trip["wait"].append((x, y, z))
        self.trail.append((t, x, y, z))
        while t - self.trail[0][0] > 20.0:
            self.trail.pop(0)
        if lv is None:
            return
        if self.rode is not None:
            if not lv.real and lv.came is None:
                self._hollow([lv], self._about(self.rode[0], self.rode[1], CAR))
            self.rode, lv.real = None, True
        if lv.real:
            return
        if lv is not was or lv.came is None:
            lv.came = (x, y)
        elif math.hypot(x - lv.came[0], y - lv.came[1]) >= AWAY:
            lv.real, self.trip = True, None               # its tiles wait in stale and laid: given out from now on

    @staticmethod
    def _about(x, y, r):
        """The squares of plan whose middle is within r of x, y: {(i, j)}."""
        n = int(r / PLATE) + 1
        ci, cj = int(math.floor(x / PLATE)), int(math.floor(y / PLATE))
        return {(i, j) for i in range(ci - n, ci + n + 1) for j in range(cj - n, cj + n + 1)
                if math.hypot((i + 0.5) * PLATE - x, (j + 0.5) * PLATE - y) <= r}

    def _stairs(self, trip, points):
        """The device went by these points on the stairs: STAIRS about them
        is stairs on the floors of the trip."""
        more = set()
        for p in points:
            more |= self._about(p[0], p[1], STAIRS)
        more -= trip["cells"]
        if more:
            trip["cells"] |= more
            self._hollow(trip["of"], more)

    def _hollow(self, levels, cells):
        """These squares of plan are stairs, or a lift's car, on these floors:
        no wall is given out in them and no floor. The tiles that this is
        news for are fitted and laid again."""
        for lv in levels:
            news = set()
            for i, j in cells:
                key = (i // PLATES, j // PLATES)
                hole = lv.void.get(key)
                if hole is None:
                    hole = lv.void[key] = np.zeros((PLATES, PLATES), dtype=bool)
                if not hole[i % PLATES, j % PLATES]:
                    hole[i % PLATES, j % PLATES] = True
                    news.add(key)
            for key in news:
                if key in lv.tiles:
                    lv.stale.add(key)
                g = lv.ground.get(key)
                if g is not None:
                    self._more(lv, key, g, NEWS)

    def _hole(self, lv, key):
        """The squares of a tile that are stairs or a lift's car on this
        floor: (PLATES, PLATES) of bool, or None."""
        return lv.void.get(key)

    def _hollowed(self, lv, key, stand, doors, wins):
        """The walls of a tile, its doorways and its windows (as _passed and
        _walked give them) without what of them is on the stairs or in a
        lift's shaft; what is left of a piece is given out if it is longer
        than STUB."""
        hole = self._hole(lv, key)
        if hole is None or not (len(stand) or len(doors) or len(wins)):
            return stand, doors, wins
        corner = np.array([key[0] * TILE, key[1] * TILE])

        def left(s):
            a, r = np.asarray(s[:2], dtype=np.float64), np.asarray(s[2:4], dtype=np.float64) - s[:2]
            length = float(np.hypot(*r))
            n = max(1, int(math.ceil(length / CELL)))
            at = np.clip(np.floor((a + ((np.arange(n) + 0.5) / n)[:, None] * r - corner) / PLATE).astype(np.int64), 0, PLATES - 1)
            out = ~hole[at[:, 0], at[:, 1]]
            if out.all():
                return [s]
            edge = np.flatnonzero(np.diff(np.r_[False, out, False].astype(np.int8)))
            return [np.r_[a + r * (i / n), a + r * (j / n), s[4:]] for i, j in zip(edge[::2], edge[1::2]) if (j - i) * length / n > STUB]

        stand = [p for s in stand for p in left(s)]
        doors = [p for d in doors for p in left(d)]
        wins = [p for w in wins for p in left(w)]
        return (np.round(np.array(stand).reshape(-1, 4), 2), np.round(np.array(doors).reshape(-1, 5), 2),
                np.round(np.array(wins).reshape(-1, 6), 2))

    # — walls with no floor by them —

    def _went_by(self, lv, x, y):
        """The device is at x, y on this floor: the squares within WENT_BY of
        it are ones it has come by. A wall there is given out with no floor
        by it (_roofless)."""
        if not self.floored:
            return
        if self.went is not None and self.went[0] is lv and math.hypot(x - self.went[1], y - self.went[2]) < PLATE:
            return
        self.went = (lv, x, y)
        # A long wall may become visible after walking along it, even if
        # neither the wall nor the ceiling has received any new points.
        reach = HALL_REACH
        for tx in range(math.floor((x - reach) / TILE), math.floor((x + reach) / TILE) + 1):
            for ty in range(math.floor((y - reach) / TILE), math.floor((y + reach) / TILE) + 1):
                tile = lv.tiles.get((tx, ty))
                if tile is not None and tile.hall and tile.bare:
                    lv.dress.add((tx, ty))
        tiles = {}
        for i, j in self._about(x, y, WENT_BY):
            tiles.setdefault((i // PLATES, j // PLATES), []).append((i % PLATES, j % PLATES))
        for key, at in tiles.items():
            been = lv.been.get(key)
            if been is None:
                been = lv.been[key] = np.zeros((PLATES, PLATES), dtype=bool)
            i, j = np.array(at).T
            if not been[i, j].all():
                been[i, j] = True
                tile = lv.tiles.get(key)
                if tile is not None and tile.bare:
                    lv.dress.add(key)

    def _floor_by(self, lv, key):
        """The squares of a tile that have a ceiling over them (and are not
        too few together: whole), or have such a square next to them, or
        that the device has come by: (PLATES, PLATES) of bool. Whether floor
        is laid there (_faced) is another matter: that goes by the walls."""
        n = PLATES
        about = np.zeros((3 * n, 3 * n), dtype=bool)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                near = (key[0] + a, key[1] + b)
                g = lv.ground.get(near)
                if g is not None:
                    there, hole = g.cells.reshape(n, n), self._hole(lv, near)
                    about[(a + 1) * n:(a + 2) * n, (b + 1) * n:(b + 2) * n] = there if hole is None else there & ~hole
        by = np.zeros((n, n), dtype=bool)
        if about.any():
            floor = whole(about, n - 1, 2 * n + 1)
            for a in range(3):
                for b in range(3):
                    by |= floor[a:a + n, b:b + n]
        been = lv.been.get(key)
        return by if been is None else by | been

    def _hall_wall(self, lv, key, a, d, length):
        """A distant wall without a visible roof needs both a continuous
        band of repeated body-height returns and a path along its face.
        Walking towards it, or standing and looking through a door, is
        not enough. Only inspect the neighbourhood of this tile."""
        tile = lv.tiles[key]
        idx = np.flatnonzero(tile.wall & (tile.bits & self.body != 0) & (tile.scans >= 2 * SEEN))
        if len(idx) < FEW:
            return False
        rel = np.column_stack((tile.sx[idx], tile.sy[idx])) / tile.n[idx, None] + np.array(key) * TILE - a
        normal = np.array([-d[1], d[0]])
        along = rel @ d
        on = (along >= 0) & (along <= length) & (np.abs(rel @ normal) < OFF)
        if length < LONG:
            # A grid boundary can split a long wall into short pieces.
            # A short piece needs the taller columns along the whole run.
            on &= _COUNT[tile.bits[idx]] >= FULL_WALL / BIN
        if filled(along[on], 0, length) < FILL:
            return False
        radius = math.ceil(HALL_REACH / TILE)
        tile.hall = True
        keys = [(x, y) for x in range(key[0] - radius, key[0] + radius + 1)
                for y in range(key[1] - radius, key[1] + radius + 1)]
        near = [lv.path[k] for k in keys if k in lv.path]
        if not near:
            return False
        path = np.vstack(near)[:, :2] - a
        u, v = path @ d, path @ normal
        facing = (u >= 0) & (u <= length) & (np.abs(v) <= HALL_REACH)
        if facing.sum() < 2:
            return False
        # Project each path sample onto this wall. If a nearer fitted line
        # lies in between (including its openings), that view does not count.
        # Use fitted lines, not published ones: no dependency cycle between tiles.
        u, v = u[facing], v[facing]
        lines = np.vstack([lv.tiles[k].segs for k in keys if k in lv.tiles])
        ends = lines.reshape(-1, 2, 2) - a
        along, depth = ends @ d, ends @ normal
        visible = np.ones(len(u), dtype=bool)
        for (u0, u1), (v0, v1) in zip(along, depth):
            if abs(u1 - u0) < CELL or max(u0, u1) < 0 or min(u0, u1) > length:
                continue
            part = (u - u0) / (u1 - u0)
            offset = v0 + part * (v1 - v0)
            visible &= ~((part >= 0) & (part <= 1) & (offset * v > 0)
                         & (np.abs(offset) > BESIDE) & (np.abs(offset) < np.abs(v)))
        for side in (v > 0, v < 0):
            passed = np.sort(u[visible & side])
            if len(passed) and np.minimum(np.diff(passed), 2 * STRIDE).sum() >= ALONG:
                return True
        return False

    def _continued(self, lv, key, s):
        """A fitted piece cut off on both tile borders. Require independent
        support at *both* ends and tall returns all the way across. Never
        extrapolate across empty space or use a recovered piece as support."""
        a, b = s[:2], s[2:]
        length = math.dist(a, b)
        if length < LEAST:
            return False
        d = (b - a) / length
        normal = np.array([-d[1], d[0]])
        for end, out in ((a, -d), (b, d)):
            other = tuple(np.floor((end + CELL * out) / TILE).astype(int))
            if other == key:
                return False
            for line in lv.anchors.get(other, ()):
                delta = line.reshape(2, 2) - end
                along, across = delta @ out, np.abs(delta @ normal)
                i = int(along.argmax())
                if (np.linalg.norm(delta[1-i]) <= CLEAR and along[i] >= 0.6
                        and across[i] <= CLEAR + 0.08 * along[i]):
                    break
            else:
                return False
        tile = lv.tiles[key]
        idx = np.flatnonzero(tile.wall & (tile.scans >= 2 * SEEN) & (tile.bits & self.body != 0))
        rel = np.column_stack((tile.sx[idx], tile.sy[idx])) / tile.n[idx, None] + np.array(key) * TILE - a
        along = rel @ d
        on = (along >= 0) & (along <= length) & (np.abs(rel @ normal) < OFF)
        # Short stretches may not have returns over the full 1.5 m of
        # height. They must still have continuous body-height evidence.
        tall = on & (_COUNT[tile.bits[idx]] >= FULL_WALL / BIN)
        return (filled(along[tall], 0, length) >= FILL
                and np.diff(np.r_[0, np.sort(along[on]), length]).max() <= GAP)

    def _roofless(self, lv, key, stand, doors, wins, cells):
        """The walls of a tile, its doorways and its windows (as _hollowed
        gives them) without those that have no floor by them: no ceiling
        was seen over what they are the walls of, and the device has not
        come by. Such is what is seen far off through a window or a door, or
        across a yard: a wall by itself in the dark, and as often a row of
        cupboards or of cars. With OWN of floor by it, or along half of it,
        a piece is given out whole."""
        tile = lv.tiles[key]
        tile.bare = tile.hall = False
        if not self.floored:
            return stand, doors, wins
        if not (len(stand) or len(doors) or len(wins)) and key not in lv.anchors:
            return stand, doors, wins
        by = self._floor_by(lv, key)
        corner = np.array([key[0] * TILE, key[1] * TILE])

        def stays(s, wall=False):
            a, r = np.asarray(s[:2], dtype=np.float64), np.asarray(s[2:4], dtype=np.float64) - s[:2]
            length = float(np.hypot(*r))
            n = max(1, int(math.ceil(length / CELL)))
            at = np.clip(np.floor((a + ((np.arange(n) + 0.5) / n)[:, None] * r - corner) / PLATE).astype(np.int64), 0, PLATES - 1)
            if by[at[:, 0], at[:, 1]].sum() * length / n >= min(OWN, 0.5 * length):
                return True
            if not wall or length < ALONG:
                return False
            if length < LONG and not np.any(np.abs(s - np.round(s / TILE) * TILE) <= .01):
                return False
            return self._hall_wall(lv, key, a, r / length, length)

        keep = np.array([stays(s, wall=True) for s in stand], dtype=bool)
        anchors = stand[keep]
        old = lv.anchors.get(key)
        if (old is None and len(anchors)) or (old is not None and not same(old, anchors, SAME)):
            lv.anchors[key] = anchors
            # A previously roofless wall may now bound indoor floor even
            # though its published endpoints haven't moved.
            self._refaced(lv, key)
            for x in range(key[0] - 1, key[0] + 2):
                for y in range(key[1] - 1, key[1] + 2):
                    neighbour = lv.tiles.get((x, y))
                    if neighbour is not None and neighbour.bare:
                        lv.dress.add((x, y))
        open_ = np.array([stays(d) for d in doors], dtype=bool)
        lit = np.array([stays(w) for w in wins], dtype=bool)
        tile.bare = not (keep.all() and open_.all() and lit.all())
        if not tile.bare:
            return stand, doors, wins
        if not keep.all():
            # As with _continued, never promote these to anchors for other
            # tiles. No new ground, door or window follows from these alone.
            tall = cells[cells[:, 5] != 0, :2] if cells.shape[1] > 5 else np.empty((0, 2))
            for i in np.flatnonzero(~keep):
                keep[i] = _long_wall(stand[i], tall) or self._continued(lv, key, stand[i])
        return (np.asarray(stand).reshape(-1, 4)[keep], np.asarray(doors).reshape(-1, 5)[open_],
                np.asarray(wins).reshape(-1, 6)[lit])

    # — the floor —

    def _roofed(self, lv, xy, under):
        """The points of a scan higher than a ceiling may be (xy), and those
        lower (under). Those with none under them (in the same STEM of plan)
        are ceiling: a square with PLATE_POINTS of them over it has a ceiling
        in this scan, and with PLATE_SEEN such scans it is floor. What is
        under a ceiling has a floor; where the ceiling is a few points,
        there is none to draw."""
        if len(under):
            xy = xy[~np.isin(squares(xy, STEM)[1], squares(under, STEM)[1])]
        p, key = squares(xy, PLATE)
        key, first, count = np.unique(key, return_index=True, return_counts=True)
        p = p[first[count >= PLATE_POINTS]]
        if not len(p):
            return
        pi, pj = p[:, 0], p[:, 1]
        tx, ty = pi // PLATES, pj // PLATES
        loc = (pi - tx * PLATES) * PLATES + (pj - ty * PLATES)
        tkey = (tx << 32) + (ty & 0xFFFFFFFF)
        for k in np.unique(tkey):
            m = tkey == k
            key = (int(tx[m][0]), int(ty[m][0]))
            g = lv.ground.get(key)
            if g is None:
                g = lv.ground[key] = Ground()
            sq = loc[m]
            sq = sq[g.seen[sq] < PLATE_SEEN]
            g.seen[sq] += 1
            new = sq[g.seen[sq] == PLATE_SEEN]
            if len(new):
                g.cells[new] = True
                self._more(lv, key, g, len(new))
                # With more floor here, the few squares held back next door may be few no longer,
                # and a wall there that had no floor by it may have.
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        near = (key[0] + a, key[1] + b)
                        h = lv.ground.get(near)
                        if h is not None and h.held and h is not g:
                            self._more(lv, near, h, 1)
                        tile = lv.tiles.get(near)
                        if tile is not None and (tile.bare or (self.windows and (len(tile.doors) or len(tile.wins)))):
                            lv.dress.add(near)

    def _more(self, lv, key, g, n):
        if not g.grown:
            g.since = self.scan
        g.grown += n
        lv.laid.add(key)

    def _faced(self, lv, key):
        """The squares of a tile with two walls about them (two_walls), of the
        walls given out within reach of it, doorways and windows with them:
        (PLATES, PLATES) of bool. It is kept until one of those walls is
        another (_refaced); if it is then no longer what it was, the floor
        here and next door is laid again."""
        was = lv.faced.get(key)
        if was is not None and key not in lv.reface:
            return was
        lv.reface.discard(key)
        n = int(math.ceil(self.between / TILE))
        segs = [np.zeros((0, 4))]
        for a in range(-n, n + 1):
            for b in range(-n, n + 1):
                tile = lv.tiles.get((key[0] + a, key[1] + b))
                if tile is not None:
                    # A distant facade alone must not turn an eave into a room.
                    walls = lv.anchors.get((key[0] + a, key[1] + b), ()) if self.floored else tile.walls
                    segs += [np.asarray(walls, dtype=np.float64).reshape(-1, 4),
                             np.asarray(tile.doors, dtype=np.float64).reshape(-1, 5)[:, :4],
                             np.asarray(tile.wins, dtype=np.float64).reshape(-1, 6)[:, :4]]
        mid = (np.arange(PLATES) + 0.5) * PLATE
        at = np.stack(np.meshgrid(key[0] * TILE + mid, key[1] * TILE + mid, indexing="ij"), axis=-1)
        now = two_walls(at, np.vstack(segs), self.between).reshape(PLATES, PLATES)
        lv.faced[key] = now
        if was is not None and (now != was).any():
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    near = (key[0] + a, key[1] + b)
                    g = lv.ground.get(near)
                    if g is not None:
                        self._more(lv, near, g, NEWS)
        return now

    def _refaced(self, lv, key):
        """The walls given out of a tile are others than they were: which
        squares have two walls is to be worked out again, as far as they
        reach."""
        if not self.walled:
            return
        n = int(math.ceil(self.between / TILE))
        lv.reface.update(k for k in lv.faced if abs(k[0] - key[0]) <= n and abs(k[1] - key[1]) <= n)

    def _lay(self, lv, key):
        """The floor of a tile as it is given out, brought up to what was seen
        of it and to the walls that are about it: (k, 5) strips."""
        g = lv.ground.get(key)
        if g is None:
            return np.zeros((0, 5))
        if self.walled and lv.reface:
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    near = (key[0] + a, key[1] + b)
                    if near in lv.reface:
                        self._faced(lv, near)      # other than it was, and this tile has grown
        if g.grown:
            # With the tiles about it: a few squares at its edge may be the edge of many.
            about = np.zeros((3 * PLATES, 3 * PLATES), dtype=bool)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    near = (key[0] + a, key[1] + b)
                    h = lv.ground.get(near)
                    if h is not None:
                        there, hole = h.cells.reshape(PLATES, PLATES), self._hole(lv, near)
                        if hole is not None:
                            there = there & ~hole
                        if self.walled:
                            there = there & self._faced(lv, near)
                        about[(a + 1) * PLATES:(a + 2) * PLATES, (b + 1) * PLATES:(b + 2) * PLATES] = there
            cells = whole(about, PLATES, 2 * PLATES)
            g.held = bool((about[PLATES:2 * PLATES, PLATES:2 * PLATES] & ~cells).any())
            g.strips = strips(cells, key[0] * TILE, key[1] * TILE)
            g.grown = 0
        lv.laid.discard(key)
        return g.strips

    # — points in —

    def add(self, t, device, xyz):
        """A scan in the map's frame, seen from device (x, y, z) at time t."""
        was = self.on
        lv = self._level(t, float(device[2]))
        self._between(t, float(device[0]), float(device[1]), float(device[2]), was, lv)
        self.scanned = t
        self.at = (float(device[0]), float(device[1]))
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if lv is None or not len(xyz):
            return
        self._went_by(lv, self.at[0], self.at[1])
        d = xyz - np.asarray(device, dtype=np.float64)
        r2 = d[:, 0] ** 2 + d[:, 1] ** 2
        up = d[(r2 < TOP_NEAR ** 2) & (d[:, 2] >= TOP_FROM) & (d[:, 2] < TOP_TO), 2]
        if len(up):
            lv.tops += np.bincount(((up - TOP_FROM) / TOP_STEP).astype(np.int64), minlength=len(lv.tops))[:len(lv.tops)]
        roof = (d[:, 2] >= self.roof) & (d[:, 2] < TOP_TO) & (r2 < self.far ** 2)
        if roof.any():
            self._roofed(lv, xyz[roof, :2], xyz[(d[:, 2] >= LOW) & (d[:, 2] < self.roof) & (r2 < self.far ** 2), :2])
        keep = (d[:, 2] >= LOW) & (d[:, 2] < HIGH) & (r2 >= NEAR ** 2) & (r2 < self.far ** 2)
        if not keep.any():
            return
        over = (d[:, 2] >= HIGH) & (d[:, 2] < TOP_TO) & (r2 < self.far ** 2)
        self.scan += 1
        xy, dz = xyz[keep, :2], d[keep, 2]
        ij = np.floor(xy / CELL).astype(np.int64)
        tij = ij // TILE_CELLS
        loc = ij - tij * TILE_CELLS
        flat = loc[:, 0] * TILE_CELLS + loc[:, 1]
        step = np.minimum(((dz - LOW) / BIN).astype(np.int64), STEPS - 1)
        rel = xy - tij * TILE
        tkey = (tij[:, 0] << 32) + tij[:, 1]
        for key in np.unique(tkey):
            m = tkey == key
            tx, ty = int(tij[m][0, 0]), int(tij[m][0, 1])
            tile = lv.tiles.get((tx, ty))
            if tile is None:
                tile = lv.tiles[(tx, ty)] = Tile()
            f = flat[m]
            np.add.at(tile.sx, f, rel[m, 0])
            np.add.at(tile.sy, f, rel[m, 1])
            np.add.at(tile.n, f, 1)
            uf = np.unique(f)
            tile.scans[uf] += tile.scans[uf] < 65535
            tile.mark[uf] = self.scan
            tile.hits += int(tile.wall[uf].sum())
            seen = tile.seen.reshape(-1)
            fs = np.unique(f * (STEPS + 1) + step[m])
            tile.low[fs[fs % (STEPS + 1) < self.bodies] // (STEPS + 1)] = self.scan
            fs = fs[seen[fs] < SEEN]
            seen[fs] += 1
            fs = fs[seen[fs] == SEEN]
            if len(fs):
                cells = fs // (STEPS + 1)
                np.bitwise_or.at(tile.bits, cells, (1 << (fs % (STEPS + 1))).astype(np.uint16))
            back = uf[tile.dead[uf]]
            back = back[2 * tile.gone[back] <= GONE + tile.scans[back] // GONE_PER]   # well clear of going again
            tile.dead[back] = False           # seen through once, and there again since
            if len(fs) or len(back):
                self._stand_at(lv, tx, ty, np.r_[fs // (STEPS + 1), back])
            elif tile.hits >= tile.again:
                tile.again = 2 * tile.hits
                lv.stale.add((tx, ty))
            # A column already counted as wall may just have qualified
            # for a short off-axis piece without changing tile.wall.
            ready = uf[(tile.scans[uf] == 2 * SEEN) & tile.wall[uf]]
            if len(fs):
                ready = np.union1d(ready, fs // (STEPS + 1))
            if len(ready):
                full = ready[(_COUNT[tile.bits[ready]] >= FULL_WALL / BIN) & (tile.scans[ready] >= 2 * SEEN)]
                if len(full):
                    self._stale(lv, tx, ty, full)
        if self.reach and over.any():
            self._above(lv, xyz[over, :2])
        if self.doorways:
            up = xyz[:, 2] - lv.sample_z - self.open
            hung = (up >= 0.0) & (up < HEADS * HEAD_BIN) & (r2 >= NEAR ** 2) & (r2 < self.far ** 2)
            if hung.any():
                self._hung(lv, xyz[hung, :2], up[hung])
        if self.windows:
            up = xyz[:, 2] - (lv.sample_z - self.carried) - SILL
            low = (up >= 0.0) & (up < LOWS * HEAD_BIN) & (r2 >= NEAR ** 2) & (r2 < self.far ** 2)
            if low.any():
                self._hung(lv, xyz[low, :2], up[low], low=True)
        if self.scan % THROUGH_EVERY == 0:
            self._through(lv, device, xy, dz)

    def _hung(self, lv, xy, up, low=False):
        """Points higher than a head is: the steps of height each cell has
        them in (in SEEN scans), and where HANG of those are one on another.
        That is something hanging there, the wall over a doorway or a beam;
        a ceiling is flat.
        low: the points are lower than that (from SILL up): the steps each
        cell has those in, kept likewise. What is low with nothing over it
        may be a window's sill (_ledge)."""
        ij = np.floor(xy / CELL).astype(np.int64)
        tij = ij // TILE_CELLS
        loc = ij - tij * TILE_CELLS
        flat = loc[:, 0] * TILE_CELLS + loc[:, 1]
        bit = np.left_shift(1, (up / HEAD_BIN).astype(np.int64))
        tkey = (tij[:, 0] << 32) + tij[:, 1]
        order = np.lexsort((flat, tkey))
        tkey, flat, bit, tij = tkey[order], flat[order], bit[order], tij[order]
        first = np.flatnonzero(np.r_[True, (tkey[1:] != tkey[:-1]) | (flat[1:] != flat[:-1])])
        now = np.bitwise_or.reduceat(bit, first).astype(np.uint16)     # a cell's steps in this scan
        tkey, flat, tij = tkey[first], flat[first], tij[first]
        cut = np.flatnonzero(np.r_[True, tkey[1:] != tkey[:-1], True])
        for a, b in zip(cut[:-1], cut[1:]):
            key = (int(tij[a, 0]), int(tij[a, 1]))
            tile = lv.tiles.get(key)
            if tile is None:
                continue              # nothing stands there
            f, new = flat[a:b], now[a:b]
            one, two, all_ = (tile.lo1, tile.lo2, tile.lo) if low else (tile.up1, tile.up2, tile.up)
            if low:
                few = f[tile.lows[f] < SILL_SEEN]
                tile.lows[few] += 1
                if tile.ledges and (tile.ledge[few[tile.lows[few] == SILL_SEEN]] != NONE).any():
                    lv.known.add(key)
            had = all_[f]
            got = had | (two[f] & new)
            two[f] |= one[f] & new
            one[f] |= new
            more = got != had
            if more.any():
                all_[f] = got
                if not low:
                    hang = hanging(got)
                    hang = (hang != 0) & (hang & 1 == 0)      # ... and not from as low as is looked: that stands
                    changed = (more & (hang | tile.hang[f])).any()
                    tile.hang[f] = hang
                    tile.hangs = tile.hangs or bool(hang.any())
                    if changed:
                        lv.known.add(key)
                        if tile.ledges:
                            updated = f[more & (tile.sill[f] != NONE)]
                            if len(updated):
                                self._stale(lv, *key, updated, lv.dress)
                if self.windows and (low or tile.ledges):
                    self._ledge(lv, key, tile, f[more])

    def _ledge(self, lv, key, tile, f):
        """More is known of what is in the cells f of a tile, low or high:
        which of them have something low (no higher than LEDGE) with GLASS
        steps of nothing over it, and how high that comes. Whether it is a
        sill is for what sees through over it to say (_through)."""
        low = tile.lo[f]
        top = _HIGHEST[low].astype(np.int64)
        col = low.astype(np.int64) | (tile.up[f].astype(np.int64) << LOWS)
        ok = (low != 0) & (top < int(round((LEDGE - SILL) / HEAD_BIN))) & ((col >> (top + 1)) & ((1 << GLASS) - 1) == 0)
        ledge = np.where(ok, top, NONE).astype(np.uint8)
        was = tile.ledge[f]
        new = ledge != was
        if new.any():
            tile.ledge[f] = ledge
            tile.over[f[new & (was == NONE)]] = 0
            tile.ledges = tile.ledges or bool(ok.any())
            if (tile.sill[f[new]] != NONE).any():
                lv.known.add(key)

    def _above(self, lv, xy):
        """Points higher than the steps go (the ceiling, and a wall on its way
        up to it): which cells have something above them. A cell that has
        both that and points of its own, with nothing between, does not reach
        the ceiling (_STANDS)."""
        ij = np.floor(xy / CELL).astype(np.int64)
        tij = ij // TILE_CELLS
        loc = ij - tij * TILE_CELLS
        flat = (loc[:, 0] * TILE_CELLS + loc[:, 1]) * (STEPS + 1) + STEPS
        tkey = (tij[:, 0] << 32) + tij[:, 1]
        for key in np.unique(tkey):
            m = tkey == key
            tile = lv.tiles.get((int(tij[m][0, 0]), int(tij[m][0, 1])))
            if tile is None:
                continue              # nothing stands there
            seen = tile.seen.reshape(-1)
            fs = np.unique(flat[m])
            fs = fs[seen[fs] < SEEN]
            seen[fs] += 1
            fs = fs[seen[fs] == SEEN] // (STEPS + 1)
            if len(fs):
                tile.bits[fs] |= ABOVE
                if tile.n[fs].any():
                    self._stand_at(lv, int(tij[m][0, 0]), int(tij[m][0, 1]), fs)

    def _stand_at(self, lv, tx, ty, cells):
        """These cells of a tile have more to them or less than they had:
        which cells stand is worked out again, and across the border too,
        as a cell stands by what is right next to it."""
        self._stand(lv, tx, ty)
        i, j = cells // TILE_CELLS, cells % TILE_CELLS
        sx = ([-1] if (i == 0).any() else []) + [0] + ([1] if (i == TILE_CELLS - 1).any() else [])
        sy = ([-1] if (j == 0).any() else []) + [0] + ([1] if (j == TILE_CELLS - 1).any() else [])
        for ax in sx:
            for ay in sy:
                if (ax or ay) and (tx + ax, ty + ay) in lv.tiles:
                    self._stand(lv, tx + ax, ty + ay)

    def _stale(self, lv, tx, ty, cells, into=None):
        """The walls of a tile changed in these cells: it is to be fitted
        again, and so are the tiles next door that fit along its edge.
        into: the set they are put in, if not that (lv.dress: only what is
        given out of the lines found is to be looked at again)."""
        into = lv.stale if into is None else into
        into.add((tx, ty))
        i, j = cells // TILE_CELLS, cells % TILE_CELLS
        sx = ([-1] if (i < MARGIN).any() else []) + [0] + ([1] if (i >= TILE_CELLS - MARGIN).any() else [])
        sy = ([-1] if (j < MARGIN).any() else []) + [0] + ([1] if (j >= TILE_CELLS - MARGIN).any() else [])
        for ax in sx:
            for ay in sy:
                if (ax or ay) and (tx + ax, ty + ay) in lv.tiles:
                    into.add((tx + ax, ty + ay))

    def _stand(self, lv, tx, ty):
        """Which cells of a tile stand: points of their own, and with the
        eight cells around them TALL steps of height one on another up to
        the highest thing seen there, leaving out what was seen through.
        And which are a doorway's head: something hangs there (_hung) and
        not down to where a body would go, it was seen through under it,
        and nothing of the cell's own stands there. Such a cell is no wall,
        however much of one hangs there.
        And which are a window's sill: something low there with nothing
        over it (_ledge), seen through over it, and no wall."""
        n = TILE_CELLS
        tile = lv.tiles[(tx, ty)]
        head = tile.head
        window = (tile.over >= UNDER) & (tile.lows >= SILL_SEEN) & (tile.ledge != NONE) if tile.ledges else False
        if tile.hangs:
            head = np.full(n * n, NONE, dtype=np.uint8)
            f = np.flatnonzero(tile.hang & (tile.under >= UNDER))
            f = f[(tile.bits[f] & self.body == 0) | tile.dead[f]]
            low = _LOWEST[hanging(tile.up[f])]
            head[f[low < self.tallest]] = low[low < self.tallest]
        # What a head has hanging there does not make the cells next to it stand, any more than itself.
        pad = np.zeros((n + 2, n + 2), dtype=np.uint16)
        pad[1:-1, 1:-1] = np.where(tile.dead | (head != NONE) | window, 0, tile.bits).reshape(n, n)
        for ax in (-1, 0, 1):
            for ay in (-1, 0, 1):
                other = lv.tiles.get((tx + ax, ty + ay)) if (ax or ay) else None
                if other is None:
                    continue
                rows = (slice(1, n + 1), slice(None)) if ax == 0 else ((0, n - 1) if ax < 0 else (n + 1, 0))
                cols = (slice(1, n + 1), slice(None)) if ay == 0 else ((0, n - 1) if ay < 0 else (n + 1, 0))
                pad[rows[0], cols[0]] = np.where(other.dead | (other.head != NONE) | (other.sill != NONE), 0,
                                                 other.bits).reshape(n, n)[rows[1], cols[1]]
        around = np.zeros((n, n), dtype=np.uint16)
        for a in range(3):
            for b in range(3):
                around |= pad[a:a + n, b:b + n]
        tall = (_STANDS if self.reach else _COUNT)[around] >= TALL
        wall = (tall & (pad[1:-1, 1:-1] & (ABOVE - 1) != 0)).ravel()
        new = np.flatnonzero((wall != tile.wall) | (head != tile.head)) if tile.hangs else np.flatnonzero(wall != tile.wall)
        if len(new):
            tile.wall, tile.head = wall, head
            self._stale(lv, tx, ty, new)
        if tile.ledges:
            sill = np.where(window, tile.ledge, NONE).astype(np.uint8)
            new = np.flatnonzero(sill != tile.sill)
            if len(new):
                tile.sill = sill
                self._stale(lv, tx, ty, new, lv.dress)

    def _through(self, lv, device, xy, dz):
        """What this scan saw through. A ray that went on past where a cell's
        points lie, at a height they were seen at, did not meet them: counted
        against the cell, unless the same scan had points in it."""
        o = np.asarray(device[:2], dtype=np.float64)
        v = xy - o
        rng = np.hypot(v[:, 0], v[:, 1])
        count = np.ceil((rng - BEYOND - NEAR) / CELL).astype(np.int64)
        ok = count > 0
        if not ok.any():
            return
        v, rng, dz, count = v[ok], rng[ok], dz[ok], count[ok]
        u = v / rng[:, None]
        ray = np.repeat(np.arange(len(count)), count)
        along = NEAR + (np.arange(len(ray)) - np.repeat(np.cumsum(count) - count, count) + 0.5) * CELL
        ij = np.floor((o + u[ray] * along[:, None]) / CELL).astype(np.int64)
        high = dz[ray] * along / rng[ray]                 # the ray there, above the device
        step = np.clip(((high - LOW) / BIN).astype(np.int64), 0, STEPS - 1)
        tij = ij // TILE_CELLS
        loc = ij - tij * TILE_CELLS
        flat = loc[:, 0] * TILE_CELLS + loc[:, 1]
        tkey = (tij[:, 0] << 32) + tij[:, 1]
        for key in np.unique(tkey):
            m = np.flatnonzero(tkey == key)
            tx, ty = int(tij[m[0], 0]), int(tij[m[0], 1])
            tile = lv.tiles.get((tx, ty))
            if tile is None:
                continue
            f = flat[m]
            if tile.hangs:
                below = m[tile.hang[f]]
                below = below[high[below] < lv.sample_z - device[2] + self.open]
                if len(below):
                    self._under(lv, tx, ty, flat[below], o, u[ray[below]])
            if tile.ledges:
                over = m[(tile.ledge[f] != NONE) & (tile.over[f] < UNDER)]
                if len(over):
                    # Horizontal rays can pass more than GLASS above a low
                    # sill. Count those too, but not rays over the jambs.
                    local = lv.sample_z - device[2]
                    top = local - self.carried + SILL + (tile.ledge[flat[over]] + 1.0) * HEAD_BIN
                    over = over[(high[over] > top + PASS) & (high[over] < np.maximum(top + GLASS * HEAD_BIN, local + self.open))]
                    if len(over):
                        self._under(lv, tx, ty, flat[over], o, u[ray[over]], tile.over)
            # ... unless all it has had for a while is higher than the ray went by, where a body would
            # go: with the wall over a doorway seen scan after scan, the door has still gone from under it.
            m = m[((tile.bits[f] >> step[m]) & 1 == 1)
                  & ((tile.mark[f] != self.scan) | ((step[m] < self.bodies) & (tile.low[f] + LATELY <= self.scan)))]
            if not len(m):
                continue
            f, r = flat[m], ray[m]
            cx = tx * TILE + tile.sx[f] / tile.n[f] - o[0]
            cy = ty * TILE + tile.sy[f] / tile.n[f] - o[1]
            f = np.unique(f[np.abs(cx * u[r, 1] - cy * u[r, 0]) < PASS])
            if not len(f):
                continue
            tile.gone[f] += tile.gone[f] < 65535
            out = f[~tile.dead[f] & (tile.gone[f] > GONE + tile.scans[f] // GONE_PER)]
            if len(out):
                tile.dead[out] = True
                # What stood there has gone (a door was opened): what hangs over it is looked at anew,
                # as the top of what stood there was taken for part of it.
                tile.up[out] = tile.up1[out] = tile.up2[out] = 0
                tile.hang[out] = False
                tile.lo[out] = tile.lo1[out] = tile.lo2[out] = tile.lows[out] = 0
                tile.ledge[out], tile.over[out] = NONE, 0
                self._stand_at(lv, tx, ty, out)

    def _under(self, lv, tx, ty, f, o, u, count=None):
        """Rays (from o, along u) that went on through cells f of a tile where
        something hangs, lower than it hangs: it was seen through under it.
        Counted a scan at a time, for the rays that went by where the cell's
        points lie (or through its middle, if all it has is higher up).
        count: what they are counted in, if not that (the tile's over: the
        rays went over what is low in the cells)."""
        tile = lv.tiles[(tx, ty)]
        count = tile.under if count is None else count
        n = tile.n[f]
        cx = tx * TILE + np.where(n > 0, tile.sx[f] / np.maximum(n, 1), (f // TILE_CELLS + 0.5) * CELL) - o[0]
        cy = ty * TILE + np.where(n > 0, tile.sy[f] / np.maximum(n, 1), (f % TILE_CELLS + 0.5) * CELL) - o[1]
        f = np.unique(f[np.abs(cx * u[:, 1] - cy * u[:, 0]) < 0.5 * CELL])
        f = f[count[f] < UNDER]
        if len(f):
            count[f] += 1
            if (count[f] == UNDER).any():
                lv.known.add((tx, ty))

    # — walls out —

    def _cells(self, lv, tx, ty):
        """Where the wall cells of a tile are, and of the edge of those around
        it: (n, 6) of x, y, three height steps and a full-wall flag. Include
        doorway heads, with the step they hang down to, and cells that are
        a window's sill: with NONE or that, the step the sill comes up to,
        and the step that what hangs over it comes down to (or NONE)."""
        got = []
        for ax in (-1, 0, 1):
            for ay in (-1, 0, 1):
                tile = lv.tiles.get((tx + ax, ty + ay))
                if tile is None:
                    continue
                idx = np.flatnonzero(tile.wall | (tile.head != NONE) | (tile.sill != NONE))
                if ax or ay:
                    i, j = idx // TILE_CELLS, idx % TILE_CELLS
                    ok = np.ones(len(idx), dtype=bool)
                    if ax:
                        ok &= (i >= TILE_CELLS - MARGIN) if ax < 0 else (i < MARGIN)
                    if ay:
                        ok &= (j >= TILE_CELLS - MARGIN) if ay < 0 else (j < MARGIN)
                    idx = idx[ok]
                if len(idx):
                    # Where its points lie; a head all of which is higher than the walls are looked for has none.
                    n = tile.n[idx]
                    hung = _LOWEST[hanging(tile.up[idx])]
                    bits = tile.bits[idx]
                    full = (tile.wall[idx] & (tile.scans[idx] >= 2 * SEEN) & (bits & self.body != 0)
                            & (_COUNT[bits] >= FULL_WALL / BIN))
                    got.append(np.stack([
                        (tx + ax) * TILE + np.where(n > 0, tile.sx[idx] / np.maximum(n, 1), (idx // TILE_CELLS + 0.5) * CELL),
                        (ty + ay) * TILE + np.where(n > 0, tile.sy[idx] / np.maximum(n, 1), (idx % TILE_CELLS + 0.5) * CELL),
                        tile.head[idx], tile.sill[idx],
                        np.where(tile.hang[idx] & (hung < self.tallest), hung, NONE), full], axis=1))
        return np.concatenate(got) if got else np.zeros((0, 6))

    def _fit(self, lv, tx, ty):
        tile = lv.tiles[(tx, ty)]
        x0, y0 = tx * TILE, ty * TILE
        every = self._cells(lv, tx, ty)
        found = every[(every[:, 3] == NONE) | (every[:, 2] != NONE)]      # the lines are found without the sills
        heads, cells = found[:, 2], found[:, :2]
        tile.metres = np.zeros(WAYS)
        segs = [clip(s, x0, y0, x0 + TILE, y0 + TILE)
                for s in one_wall(segments(cells, ways=lv.ways, seen=tile.metres, solid=heads == NONE,
                                           full=found[:, 5].astype(bool)))]
        if lv.run():
            # Which way the walls run is better known: what was too short to
            # be a wall may be one now, and the other way about.
            lv.stale.update(k for k, other in lv.tiles.items() if other.wall.any())
        # Each piece from its lesser end, so that it is the same piece next time.
        segs = [s if s[:2] <= s[2:] else s[2:] + s[:2] for s in segs if s is not None]
        segs = np.round(np.array(segs).reshape(-1, 4), 2)
        # A piece given out stays while there is wall under it and no other
        # piece has taken its place: found by a hair this time and missed by
        # a hair the next, it would blink.
        stay = [o for o in tile.segs
                if not any(covers(o, n) for n in segs) and held(o, cells)
                and (lv.ways[way(o)] or math.hypot(o[2] - o[0], o[3] - o[1]) >= LONG)]
        # ... and where a new piece goes through it, it is the new one that
        # gives way: of two rows through a heap, now one is the longer and now
        # the other.
        segs = one_wall(np.vstack([np.array(stay).reshape(-1, 4), segs]), first=len(stay))
        old = np.array([any(np.array_equal(s, o) for o in stay) for s in segs], dtype=bool)
        segs = np.round(uncrossed(np.vstack([segs[old], segs[~old]]), first=int(old.sum())), 2)
        if len(segs):
            segs = segs[np.lexsort(segs.T[::-1])]
        if not same(segs, tile.segs, SAME):
            tile.segs = segs
            if self.floored:
                radius = math.ceil(HALL_REACH / TILE)
                for x in range(tx - radius, tx + radius + 1):
                    for y in range(ty - radius, ty + radius + 1):
                        other = lv.tiles.get((x, y))
                        if other is not None and other.hall:
                            lv.dress.add((x, y))
        return self._dress(lv, tx, ty, every)

    def _dress(self, lv, tx, ty, cells=None):
        """What is given out of the lines found in a tile (segs): the walls
        as they stand, with their doorways and windows, without what the
        stairs and the lifts take of them, and without those that have no
        floor by them. Whether that is no longer what it was."""
        tile = lv.tiles[(tx, ty)]
        lv.dress.discard((tx, ty))
        x0, y0 = tx * TILE, ty * TILE
        if cells is None:
            cells = self._cells(lv, tx, ty)
        passed = []
        stand, doors, wins = self._doorways(lv, tile.segs, cells, (x0, y0, x0 + TILE, y0 + TILE), passed)
        if self.windows:
            # A long header can win the line vote at a different angle.
            # A repeated sill can supply its own axis, but not its own
            # jambs: require the same wall ends plus a measured head.
            sills = cells[cells[:, 3] != NONE, :2]
            if len(sills) >= FEW and np.count_nonzero(cells[:, 4] != NONE) >= 3:
                axes = segments(sills, least=DOOR)
                _, _, extra = self._doorways(lv, axes, cells, (x0, y0, x0 + TILE, y0 + TILE))
                steps = lv.path.get((tx, ty))
                for win in extra:
                    if win[5] >= lv.draw_z + TOP_TO - CELL or any(
                            covers(win[:4], s[:4]) or covers(s[:4], win[:4]) for rows in (stand, doors, wins) for s in rows):
                        continue
                    # A projecting header and the sill can yield two axes
                    # for one window. Prefer the sill fit in that case,
                    # but never discard a frame the path went through.
                    for k, prior in enumerate(wins):
                        if (np.max(np.abs(prior[4:] - win[4:])) <= HEAD_BIN + 0.001
                                and _frame_projection(prior, win, FILL) is not None
                                and not (steps and (len(crossings(prior, steps)) or len(crossings(win, steps))))):
                            wins[k] = win
                            break
                    else:
                        wins = np.vstack([wins, win])
        stand, doors = self._passed(lv, (tx, ty), stand, doors)
        doors, wins = self._walked(lv, (tx, ty), doors, wins)
        stand, doors, wins = self._hollowed(lv, (tx, ty), stand, doors, wins)
        if passed:
            # A shaft can cut the opening in two. Keep only the portion
            # actually crossed, not a second frame on the other side.
            _, parts, _ = self._hollowed(lv, (tx, ty), [], np.asarray(passed), [])
            for part in parts:
                if not len(crossings(part, lv.path[tx, ty])):
                    continue
                if not any(covers(part[:4], s[:4]) or covers(s[:4], part[:4]) for rows in (stand, doors, wins) for s in rows):
                    doors = np.vstack([doors, np.round(part, 2)])
        stand, doors, wins = self._roofless(lv, (tx, ty), stand, doors, wins, cells)
        doors = _single_passages(doors, lv.path.get((tx, ty)), lv.draw_z - self.carried + HEAD)
        high = (SAME, SAME, SAME, SAME, HEAD_BIN + 0.001)
        if same(stand, tile.walls, SAME) and same(doors, tile.doors, high) and same(wins, tile.wins, high + high[-1:]):
            return False
        tile.walls, tile.doors, tile.wins = stand, doors, wins
        self._refaced(lv, (tx, ty))
        return True

    def _facade(self, lv, a, d, lo, hi, step, along, across, heads):
        """A missing sill is not by itself evidence for either class.
        Require a roof on just one side and either a high head or another
        separated row of through-seen heads at the same height."""
        if not self.windows or not lv.ground or hi - lo > 2.0:
            return False
        if OPEN + (step + .5) * HEAD_BIN < HIGH_HEAD:
            same = (np.abs(across) < THICK) & (np.abs(heads - step) <= LEVEL)
            for offset in (lo - along[same], along[same] - hi):
                row = np.sort(offset[(offset >= JAMB) & (offset <= DOOR_MAX)])
                if len(row) >= 4 and any(len(part) >= 4 and np.ptp(part) >= DOOR / 2
                                         for part in np.split(row, np.flatnonzero(np.diff(row) > GAP) + 1)):
                    break
            else:
                return False
        # Sample measured ceiling squares, never inferred floor or path.
        mid = a + d * ((lo + hi) * .5)
        normal = np.array([-d[1], d[0]])
        totals = []
        for side in (-1, 1):
            count = 0
            for offset in (1., 1.5, 2.):
                p = mid + side * offset * normal
                for u in (-PLATE, 0., PLATE):
                    x, y = np.floor((p + u * d) / PLATE).astype(int)
                    ground = lv.ground.get((x // PLATES, y // PLATES))
                    if ground is not None and ground.cells[(x % PLATES) * PLATES + y % PLATES]:
                        count += 1
            totals.append(count)
        return min(totals) <= 1 and max(totals) >= 6

    def _doorways(self, lv, segs, cells, box, passed=None):
        """The lines segs as they are drawn: (where the wall stands from the
        floor up (m, 4), the doorways in it (k, 5): x1, y1, x2, y2 and the
        height its head hangs down to, the windows in it (k, 6): x1, y1, x2,
        y2, the height its sill comes up to and the height its head hangs
        down to).

        A line was found through cells that are wall and cells that are a
        wall's head (cells, as _cells gives them); along it lie cells that
        are a sill, too. A stretch of DOOR and more with no wall in it is
        an opening, from the wall on one side of it to the wall on the
        other (which may be another line's: an opening is given once, by
        the tile it is in, box).

        With a stretch of wall on both sides and a level head over most of it (WINDOW),
        an opening up to DOOR_MAX wide is a doorway, if
        the head does hang: lower than the ceiling to either side (_hangs).
        If not, the ceiling is all there is of it, and the line has a gap
        there.

        With a sill along most of it, it is a window: nobody walks through
        what stands to the hips and higher. The sill has to be level, as
        what stands about in an opening is not, and the window has to have
        wall to either side, for what is low and in line with a wall where
        that ends is as often a cupboard. Its head is what hangs over it,
        if anything does, lower than the ceiling; if not, it is open as far
        up as the wall goes (a height no ceiling is at says so).

        What is left of the wall next to an opening is drawn however short."""
        stand, doors, wins = [], [], []
        steps = lv.path.get((int(box[0] / TILE), int(box[1] / TILE)))
        far = 2 * MARGIN * CELL  # wide windows can have a sill but no header to extend the fitted line
        xy, heads, sills, hung = cells[:, :2], cells[:, 2], cells[:, 3], cells[:, 4]
        solid = (heads == NONE) & (sills == NONE)
        for s in segs:
            a, r = s[:2], s[2:] - s[:2]
            length = float(np.hypot(*r))
            parts = []
            if length > CELL and len(cells):
                d = r / length
                rel = xy - a
                along, across = rel @ d, rel @ np.array([-d[1], d[0]])
                # ... and on past its ends: a line ends at the tile's edge, or at the doorway. That need not.
                on = np.flatnonzero((np.abs(across) < np.where(solid, OFF, THICK)) & (along > -far) & (along < length + far))
                on = on[np.argsort(along[on])]
                # A tall window head can itself pass the wall-height test
                # in the neighbouring cell. Don't let that second return
                # split a confirmed row of sills at the same position.
                ledges = on[sills[on] != NONE]
                if len(ledges) >= 3:
                    pos = np.searchsorted(along[ledges], along[on])
                    duplicate = np.zeros(len(on), dtype=bool)
                    for k in (pos - 1, pos):
                        nearby = ledges[k.clip(0, len(ledges) - 1)]
                        duplicate |= ((along[nearby] - along[on]) ** 2 + (across[nearby] - across[on]) ** 2 < OFF ** 2)
                    on = on[~(duplicate & solid[on])]
                t, w = along[on], solid[on]
                if passed is not None and steps and self.doorways:
                    _walked_specks(t, w, heads[on], a, d, steps)
                    # No head or sill is needed where the path crossed a
                    # door-sized break between two well supported jambs.
                    body = t[w]
                    widths = np.diff(body)
                    for k in np.flatnonzero((widths >= DOOR) & (widths <= DOOR_MAX)):
                        lo, hi = body[k:k+2]
                        if hi < -GAP or lo > length + GAP:
                            continue
                        left_run = body[(body >= lo - JAMB) & (body <= lo)]
                        right_run = body[(body >= hi) & (body <= hi + JAMB)]
                        # Multiple hits on a post are not a length of wall.
                        # Wide unmeasured gaps need substantial flanks; a
                        # high or rejected beam must not become a 2.1 m door.
                        support = JAMB - CELL if hi - lo > SINGLE else GAP
                        if (len(left_run) < FEW or len(right_run) < FEW
                                or min(np.ptp(left_run), np.ptp(right_run)) + .001 < support):
                            continue
                        opening = np.r_[a + d * lo, a + d * hi]
                        hit = crossings(opening, steps)
                        if ((hit > CELL) & (hit < hi - lo - CELL)).any():
                            inside = on[(t > lo) & (t < hi)]
                            if np.count_nonzero(heads[inside] != NONE) >= 3:
                                # Measured headers are judged below, including
                                # the ceiling check. Do not bypass that veto.
                                continue
                            part = clip(opening, *box)
                            if part is not None and math.dist(part[:2], part[2:]) > CELL:
                                passed.append(np.r_[part, lv.draw_z - self.carried + HEAD])
                i = 0
                while i < len(on):
                    if w[i]:
                        i += 1
                        continue
                    j = i
                    while j + 1 < len(on) and not w[j + 1] and t[j + 1] - t[j] <= GAP:
                        j += 1
                    t0, t1 = t[i], t[j]
                    edge = JAMB if np.any(sills[on[i:j + 1]] != NONE) else GAP
                    left = i > 0 and w[i - 1] and t0 - t[i - 1] <= edge
                    right = j + 1 < len(on) and w[j + 1] and t[j + 1] - t1 <= edge
                    if left:
                        t0 = t[i - 1]                    # from the wall it opens in
                    if right:
                        t1 = t[j + 1]                    # to the wall beyond
                    if t1 - t0 >= DOOR and t1 > -GAP and t0 < length + GAP:
                        cut = on[i:j + 1]
                        h, low, over = heads[cut], sills[cut], hung[cut]
                        ends = a + d * t[i], a + d * t[j]
                        given = None
                        lintel = False
                        span = t[i:j + 1]
                        sill_step = _opening_step(span, low, t0, t1)
                        if sill_step is not None and left and right:
                            top = lv.draw_z + TOP_TO            # open to the top
                            step = _opening_step(span, over, t0, t1)
                            if step is not None and self._hangs(lv, ends[0], ends[1], step):
                                top = lv.draw_z + self.open + (step + 0.5) * HEAD_BIN
                            sill = lv.draw_z - self.carried + SILL + (sill_step + 1.0) * HEAD_BIN
                            given = (wins, (sill, top))
                        elif t1 - t0 <= DOOR_MAX:
                            walked = steps and len(crossings(np.r_[a + d * t0, a + d * t1], steps))
                            has_sill = (low != NONE).any()
                            if left and right and (not has_sill or filled(span[low != NONE], t0, t1) < 1 - WINDOW):
                                step = _opening_step(span, h, t0, t1, lintel=True)
                                lintel = step is not None and self._hangs(lv, ends[0], ends[1], step)
                            if lintel:
                                if (not walked and not has_sill and cells.shape[1] > 5
                                        and _backed(along, across, cells[:, 5], t0, t1)):
                                    # Keep only the fitted wall. Never extend it into an unobserved gap.
                                    i = j + 1
                                    continue
                                # A recessed jamb may be just beyond GAP.
                                # Wide openings need a stretch of wall, not
                                # the thickness of a post under a beam.
                                window = not walked and self._facade(lv, a, d, t0, t1, step, along, across, heads)
                                wide = not window and t1 - t0 > SINGLE
                                support = GAP if wide else CELL / 2
                                left_wall = np.any(w & (t >= t0 - JAMB) & (t <= t0 - support))
                                right_wall = np.any(w & (t <= t1 + JAMB) & (t >= t1 + support))
                                if (walked and not wide) or (left_wall and right_wall):
                                    top = lv.draw_z + self.open + (step + 0.5) * HEAD_BIN
                                    if window:
                                        given = (wins, (lv.draw_z - self.carried + ASSUMED_SILL, top))
                                    else:
                                        given = (doors, (top,))
                            # A walk under a beam is a passage, not a
                            # frame. Only the two-jamb gap check above may
                            # supply a door when no lintel was measured.
                        if min(t1, length) - max(t0, 0.0) > 0:
                            # A measured lintel still bounds short wall fragments
                            # even when one jamb is too weak to call it a door.
                            parts.append((max(t0, 0.0), min(t1, length), lintel or given is not None))
                        piece = clip(np.r_[a + d * t0, a + d * t1], *box) if given else None
                        if (piece is not None and math.hypot(piece[2] - piece[0], piece[3] - piece[1]) > CELL
                                and not any(covers(o[:4], piece) for o in doors + wins)):
                            given[0].append(np.r_[piece, given[1]])
                    i = j + 1
            if not parts:
                stand.append(s)
                continue
            at, was = 0.0, False
            for lo, hi, hangs in parts + [(length, length, False)]:
                if lo - at > CELL:
                    keep = was or hangs or lo - at >= LEAST
                    if not keep and lo - at >= DOOR:
                        # An uncertain opening must not erase its short,
                        # well observed jambs along with the lintel.
                        flank = t[w & (t >= at) & (t <= lo)]
                        keep = len(flank) >= FEW and filled(flank, at, lo) >= FILL
                    if keep:
                        stand.append(np.r_[a + d * at, a + d * lo])
                at, was = hi, hangs
        return (np.round(np.array(stand).reshape(-1, 4), 2), np.round(np.array(doors).reshape(-1, 5), 2),
                np.round(np.array(wins).reshape(-1, 6), 2))

    def _hangs(self, lv, a, b, step):
        """Whether what is over the doorway from a to b hangs lower (to step)
        than the ceiling to either side of it, as far as that was seen: a
        ceiling of laths, or one with beams across it, hangs everywhere, and
        is no doorway where it comes in line with a wall. The ceiling is
        what lies flat over the cells there, some way off the wall's line;
        what hangs there too (the wall's other face, a door in its recess)
        is none."""
        r = b - a
        length = float(np.hypot(*r))
        if length < CELL:
            return False
        d = r / length
        n = np.array([-d[1], d[0]])
        mid = a + d * np.arange(0.5 * CELL, length, CELL)[:, None]
        for side in (1.0, -1.0):
            up = np.concatenate([self._up(lv, mid + side * off * n) for off in ASIDE])
            up = up[(up != 0) & (hanging(up) == 0)]
            if len(up) >= len(mid) and float(np.median(_LEVEL[up])) < step + LOWER:
                return False
        return True

    def _up(self, lv, xy):
        """The steps of height from OPEN up seen at the points xy (n, 2), a bit each."""
        ij = np.floor(xy / CELL).astype(np.int64)
        tij = ij // TILE_CELLS
        loc = ij - tij * TILE_CELLS
        out = np.zeros(len(xy), dtype=np.uint16)
        for i in range(len(xy)):
            tile = lv.tiles.get((int(tij[i, 0]), int(tij[i, 1])))
            if tile is not None:
                out[i] = tile.up[loc[i, 0] * TILE_CELLS + loc[i, 1]]
        return out

    def take(self, most=4, within=None):
        """The tiles whose walls are no longer what was given out, nearest the
        device first and no more than `most` a call: [(level id, tx, ty, segs,
        doorways, floor, windows)]. Then those whose lines are as they were,
        but not perhaps what is given out of them (_dress). Then, of the
        tiles that only have more floor than was given out (NEWS squares of
        it, or for NEWS_SCANS scans), or other walls about their floor than
        it was laid by (_faced), those with the most, if what is given out
        of it is not what it was.
        within: seconds after which no further tile is begun (the rest wait
        for the next call): scans are not taken in meanwhile."""
        began = time.monotonic()
        for lv in self.levels:
            if lv.real and (abs(lv.z - lv.draw_z) > STEADY_M or
                            (lv.draw_z - lv.z > HEAD_BIN / 2 and
                             any(len(t.doors) and t.doors[:, 4].max() > lv.z - self.carried + TALLEST
                                 for t in lv.tiles.values()))):
                # The viewer draws all tiles against the *current* floor.
                # Refresh previous openings too, even outside the live scan.
                lv.draw_z = lv.z
                lv.dress.update(k for k, tile in lv.tiles.items() if len(tile.doors) or len(tile.wins))
            for key in lv.known:
                self._stand(lv, *key)
            lv.known.clear()
        todo = [(lv, k) for lv in self.levels if lv.real for k in lv.stale]
        if self.at is not None:
            ax, ay = self.at
            todo.sort(key=lambda e: (e[0] is not self.on,
                                     ((e[1][0] + 0.5) * TILE - ax) ** 2 + ((e[1][1] + 0.5) * TILE - ay) ** 2))
        out = []
        for i, (lv, (tx, ty)) in enumerate(todo[:most]):
            if i and within is not None and time.monotonic() - began >= within:
                break
            lv.stale.discard((tx, ty))
            if self._fit(lv, tx, ty):
                tile = lv.tiles[(tx, ty)]
                out.append((lv.id, tx, ty, tile.walls, tile.doors, self._lay(lv, (tx, ty)), tile.wins))
        looked = len(todo[:most])
        for lv in self.levels:
            if not lv.real:
                continue
            for key in sorted(lv.dress - lv.stale):
                if len(out) >= most or (looked and within is not None and time.monotonic() - began >= within):
                    break
                looked += 1
                if self._dress(lv, *key):
                    tile = lv.tiles[key]
                    out.append((lv.id, key[0], key[1], tile.walls, tile.doors, self._lay(lv, key), tile.wins))
        for lv in self.levels:
            for key in sorted(lv.reface):
                self._faced(lv, key)              # where walls came or went, the floor may have to
        more = [(lv, k) for lv in self.levels if lv.real for k in lv.laid
                if lv.ground[k].grown >= NEWS or self.scan - lv.ground[k].since >= NEWS_SCANS]
        more.sort(key=lambda e: -e[0].ground[e[1]].grown)
        for lv, key in more:
            if len(out) >= most or (out and within is not None and time.monotonic() - began >= within):
                break
            tile, had = lv.tiles.get(key), lv.ground[key].strips
            laid = self._lay(lv, key)
            if laid.shape == had.shape and (laid == had).all():
                continue                      # squares too few together to be given out: nothing new to say
            out.append((lv.id, key[0], key[1], tile.walls if tile else np.zeros((0, 4)),
                        tile.doors if tile else np.zeros((0, 5)), laid, tile.wins if tile else np.zeros((0, 6))))
        return out

    def everything(self):
        """All the walls given out so far, and the floor: [(level id, tx, ty,
        segs, doorways, floor, windows)]."""
        out = []
        for lv in self.levels:
            if not lv.real:
                continue
            for key in sorted(set(lv.tiles) | set(lv.ground)):
                t, g = lv.tiles.get(key), lv.ground.get(key)
                if (t is not None and (len(t.walls) or len(t.doors) or len(t.wins))) or (g is not None and len(g.strips)):
                    out.append((lv.id, key[0], key[1], t.walls if t else np.zeros((0, 4)),
                                t.doors if t else np.zeros((0, 5)), g.strips if g else np.zeros((0, 5)),
                                t.wins if t else np.zeros((0, 6))))
        return out

    def floors(self):
        """The floors, as the messages give them: not the heights the device only held on the stairs."""
        return [lv.about(self.carried) for lv in self.levels if lv.real]


def message(frame, t, floors, tiles):
    """What is published and sent to MyView: the walls of these tiles are now
    these (docs/myview-walls.md). A tile is named by its floor and its place
    in plan; one not named keeps the walls it had. tiles: what take() gives,
    (floor, x, y, pieces, doorways, floor strips, windows); a tile's
    doorways ("d"), its floor ("g") and its windows ("w") are only said if
    it has any."""
    said = []
    for f, tx, ty, segs, *more in tiles:
        tile = {"f": int(f), "x": int(tx), "y": int(ty), "s": np.asarray(segs).tolist()}
        if more and len(more[0]):
            tile["d"] = np.asarray(more[0]).tolist()
        if len(more) > 1 and len(more[1]):
            tile["g"] = np.asarray(more[1]).tolist()
        if len(more) > 2 and len(more[2]):
            tile["w"] = np.asarray(more[2]).tolist()
        said.append(tile)
    return {"type": "walls", "v": 1, "frame": frame, "t": round(float(t), 3), "tile": TILE, "floors": floors, "tiles": said}


class WallBook:
    """The walls said so far (the messages above), tile by tile: what the
    relay and the viewer keep, to tell whoever comes later all of it."""

    def __init__(self):
        self.frame = None
        self.floors = []
        self.t = 0.0
        self.tiles = {}          # (floor, x, y) → pieces
        self.doors = {}          # (floor, x, y) → doorways, of the tiles that have any
        self.ground = {}         # (floor, x, y) → floor strips, likewise
        self.windows = {}        # (floor, x, y) → windows, likewise
        self.when = {}           # (floor, x, y) → the t of the message that last named it

    def clear(self):
        self.__init__()

    def hear(self, msg, everything=False):
        """Take a message in. Returns the tiles that are news, or None if it
        is not about walls at all. A message of another map than the one
        kept starts the book anew. everything: the message is all the walls
        there are (/pointlio/walls/all), so a tile it does not name has none
        any more, unless a later message has named it since (the wall node
        was started again and has forgotten it)."""
        if not isinstance(msg, dict) or msg.get("type") != "walls":
            return None
        if msg.get("frame") != self.frame:
            self.clear()
            self.frame = msg.get("frame")
        self.floors = msg.get("floors") or []
        t = float(msg.get("t") or 0.0)
        self.t = max(self.t, t)
        news, named = [], set()
        for tile in msg.get("tiles") or []:
            key = (tile["f"], tile["x"], tile["y"])
            named.add(key)
            self.when[key] = max(t, self.when.get(key, 0.0))
            more = [(self.doors, tile.get("d") or []), (self.ground, tile.get("g") or []), (self.windows, tile.get("w") or [])]
            if self.tiles.get(key) != tile["s"] or any(kept.get(key, []) != now for kept, now in more):
                self.tiles[key] = tile["s"]
                for kept, now in more:
                    if now:
                        kept[key] = now
                    else:
                        kept.pop(key, None)
                news.append(tile)
        if everything:
            for key in sorted(k for k, s in self.tiles.items()
                              if (s or self._more(k)) and k not in named and self.when.get(k, 0.0) <= t):
                self.tiles[key] = []
                for kept in (self.doors, self.ground, self.windows):
                    kept.pop(key, None)
                news.append({"f": key[0], "x": key[1], "y": key[2], "s": []})
        return news

    def _more(self, key):
        """What a tile has besides walls: {"d": doorways, "g": floor, "w": windows}, each only if it has any."""
        return {name: kept[key] for name, kept in (("d", self.doors), ("g", self.ground), ("w", self.windows)) if key in kept}

    def pages(self, per=100, skip=()):
        """All of it as tiles for messages of no more than `per` tiles each
        (at least one list, so that the floors are told even with no walls)."""
        tiles = [dict({"f": f, "x": x, "y": y, "s": s}, **self._more((f, x, y)))
                 for (f, x, y), s in sorted(self.tiles.items())
                 if (s or self._more((f, x, y))) and (f, x, y) not in skip]
        return [tiles[i:i + per] for i in range(0, len(tiles), per)] or [[]]


def outgoing(session, t, floors, tiles):
    """The message as MyView (and the viewer's page) gets it: the map is
    named by the session the poses carry, not by the frame."""
    return {"type": "walls", "v": 1, "session": session, "t": round(float(t), 3), "tile": TILE,
            "floors": floors, "tiles": tiles}
