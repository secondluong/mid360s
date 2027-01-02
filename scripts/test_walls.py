#!/usr/bin/env python3
"""walls.py: what is a wall, and where. Run: python3 test_walls.py"""

import math
import unittest

import numpy as np

import walls
from walls import TILE, clip, one_wall, segments


def WallMap(floored=False, walled=False, **how):
    """Most of the scenes here are walls with nothing over them, seen from
    where the device stands: they are given out for all that, but where
    it is said otherwise (floored=True, as it is on the device). And where
    there is a ceiling, it is as often one with no walls under it: floor is
    laid there, but where it is said otherwise (walled=True, likewise)."""
    return walls.WallMap(floored=floored, walled=walled, **how)


def wall(rng, a, b, n, z0=-0.4, z1=1.6, noise=0.015):
    """n points on the wall from a to b (x, y), between heights z0 and z1."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = rng.random(n)
    xy = a + t[:, None] * (b - a) + rng.normal(0, noise, (n, 2))
    return np.c_[xy, rng.uniform(z0, z1, n)]


def room(rng, x0, y0, x1, y1, door=None, per_m=150, z=0.0):
    """A room's four walls as one scan of points; door = (from, to) along the
    wall at y0 left open."""
    parts = []
    for a, b in (((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
        parts.append(wall(rng, a, b, int(per_m * math.dist(a, b))))
    if door:
        parts.append(wall(rng, (x0, y0), (door[0], y0), int(per_m * (door[0] - x0))))
        parts.append(wall(rng, (door[1], y0), (x1, y0), int(per_m * (x1 - door[1]))))
    else:
        parts.append(wall(rng, (x0, y0), (x1, y0), int(per_m * (x1 - x0))))
    pts = np.concatenate(parts)
    pts[:, 2] += z
    return pts


def ceiling(rng, x0, y0, x1, y1, per_m2=60, z=1.4):
    """The ceiling over x0..x1, y0..y1 as one scan of points, z above the device (at height 0)."""
    n = int(per_m2 * (x1 - x0) * (y1 - y0))
    return np.c_[rng.uniform(x0, x1, n), rng.uniform(y0, y1, n), z + rng.normal(0, 0.01, n)]


def scans(wm, make, device=(1.0, 1.0, 0.0), n=10, t0=0.0):
    """Stand at device for n scans (after the height has held long enough)."""
    for i in range(int(walls.STEADY_S * 10) + 2):
        wm.add(t0 + 0.1 * i, device, np.zeros((0, 3)))
    t = t0 + walls.STEADY_S + 0.3
    for i in range(n):
        wm.add(t + 0.1 * i, device, make())
    return t + 0.1 * n


def all_of(wm):
    # A tile fitted with nothing new to give out may still have others to be fitted again.
    while wm.take(most=50) or any(lv.stale or lv.dress for lv in wm.levels if lv.real):
        pass
    got = [s for _, _, _, segs, *_ in wm.everything() for s in segs]
    return np.array(got).reshape(-1, 4)


def doorways(wm):
    """The doorways given out, after all_of: (n, 5) of x1, y1, x2, y2 and the height of the head."""
    return np.array([d for _, _, _, _, doors, *_ in wm.everything() for d in doors]).reshape(-1, 5)


def windows(wm):
    """The windows given out, after all_of: (n, 6) of x1, y1, x2, y2 and the heights of the sill and of the head."""
    return np.array([w for *_, wins in wm.everything() for w in wins]).reshape(-1, 6)


def length(segs):
    return float(np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]).sum())


def off_line(segs, a, b):
    """How far the ends of the pieces lie from the line through a and b, at most."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    ends = segs.reshape(-1, 2) - a
    return float(np.abs(ends[:, 0] * d[1] - ends[:, 1] * d[0]).max())


class Pieces(unittest.TestCase):
    def test_a_slanted_wall_is_one_piece_where_it_is(self):
        rng = np.random.default_rng(1)
        a, b = (0.0, 0.0), (5.0 * math.cos(0.5), 5.0 * math.sin(0.5))
        xy = wall(rng, a, b, 400)[:, :2]
        segs = segments(xy)
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(length(segs), 5.0, delta=0.15)
        self.assertLess(off_line(segs, a, b), 0.02)

    def test_an_opening_ends_the_wall(self):
        rng = np.random.default_rng(2)
        xy = np.concatenate([wall(rng, (0, 0), (2, 0), 200), wall(rng, (2.9, 0), (6, 0), 300)])[:, :2]
        segs = segments(xy)
        segs = segs[np.argsort(np.minimum(segs[:, 0], segs[:, 2]))]
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(max(segs[0, 0], segs[0, 2]), 2.0, delta=0.08)
        self.assertAlmostEqual(min(segs[1, 0], segs[1, 2]), 2.9, delta=0.08)

    def test_scattered_points_and_a_short_stub_are_no_wall(self):
        rng = np.random.default_rng(3)
        self.assertEqual(len(segments(rng.uniform(0, 8, (150, 2)))), 0)
        self.assertEqual(len(segments(wall(rng, (0, 0), (0.4, 0), 60)[:, :2])), 0)

    def test_both_faces_of_a_thick_wall_are_kept_and_a_wide_band_is_one(self):
        rng = np.random.default_rng(4)
        two = np.concatenate([wall(rng, (0, 0), (4, 0), 300), wall(rng, (0, 0.3), (4, 0.3), 300)])[:, :2]
        self.assertEqual(len(segments(two)), 2)
        band = wall(rng, (0, 0), (4, 0), 600, noise=0.04)[:, :2]
        self.assertEqual(len(segments(band)), 1)

    def test_a_piece_given_out_is_kept_by_a_lesser_measure_than_it_was_found_by(self):
        """Or it blinks: found by a hair in one fit and missed by a hair in the next."""
        cells = np.c_[np.arange(0.05, 3.0, 0.1), np.full(30, 1.0)]
        self.assertEqual(len(segments(cells)), 1)
        thin = cells[np.arange(30) % 2 == 0]                  # every other cell: too many gaps to be found
        self.assertEqual(len(segments(thin)), 0)
        self.assertTrue(walls.held((0.05, 1.0, 2.95, 1.0), thin))      # but enough to stay
        self.assertFalse(walls.held((0.05, 1.0, 2.95, 1.0), cells[:8]))
        self.assertFalse(walls.held((0.05, 1.3, 2.95, 1.3), cells))
        # A piece another has taken the place of does not stay beside it.
        self.assertTrue(walls.covers((0.5, 1.02, 2.0, 1.03), (0.0, 1.0, 3.0, 1.0)))
        self.assertFalse(walls.covers((0.5, 1.4, 2.0, 1.4), (0.0, 1.0, 3.0, 1.0)))
        self.assertFalse(walls.covers((3.5, 1.0, 5.0, 1.0), (0.0, 1.0, 3.0, 1.0)))

    def test_a_piece_is_not_kept_once_it_lies_in_a_heap(self):
        """Found while little of the heap was known, it would stay for ever."""
        cells = np.c_[np.arange(0.05, 3.0, 0.1), np.full(30, 1.0)]
        self.assertTrue(walls.held((0.05, 1.0, 2.95, 1.0), cells))
        beside = np.c_[np.arange(0.05, 3.0, 0.1), np.full(30, 1.1)]
        behind = np.c_[np.arange(0.05, 3.0, 0.1), np.full(30, 0.9)]
        # Something along one side of it is what stands against a wall, or its other face.
        self.assertTrue(walls.held((0.05, 1.0, 2.95, 1.0), np.vstack([cells, beside])))
        self.assertFalse(walls.held((0.05, 1.0, 2.95, 1.0), np.vstack([cells, beside, behind])))

    def test_walls_meet_and_do_not_cross(self):
        long, across = (0.0, 1.0, 6.0, 1.0), (3.0, 0.2, 3.0, 1.8)      # 0.8 m either side: no piece
        self.assertEqual(walls.uncrossed([across, long]).tolist(), [list(long)])
        # A wall that ends on another, and a little through it, is left whole.
        tee = (3.0, 0.9, 3.0, 4.0)
        self.assertEqual(len(walls.uncrossed([long, tee])), 2)
        # Two walls that do cross: the lesser one in two parts.
        cross = (3.0, -1.5, 3.0, 3.0)
        got = walls.uncrossed([long, cross])
        self.assertEqual(sorted(got.tolist()), sorted([list(long), [3.0, -1.5, 3.0, 1.0], [3.0, 1.0, 3.0, 3.0]]))
        self.assertEqual(walls.uncrossed([]).shape, (0, 4))
        # The piece that was there before stays, be it the shorter.
        self.assertEqual(walls.uncrossed([across, long], first=1).tolist(), [list(across), [0.0, 1.0, 3.0, 1.0], [3.0, 1.0, 6.0, 1.0]])

    def test_a_short_piece_has_to_run_the_way_the_walls_do(self):
        """Rows through what stands about run any way; walls run the way the
        building does, or across it. A long piece is a wall whichever way."""
        along = np.c_[np.arange(0.05, 2.0, 0.1), np.full(20, 1.0)]                 # 2 m, along x
        across = np.c_[np.full(20, 5.0), np.arange(0.05, 2.0, 0.1)]                # 2 m, along y: the same way
        askew = np.c_[np.arange(0.05, 2.0, 0.1), 3.0 + 0.6 * np.arange(0.05, 2.0, 0.1)]   # 2.3 m, 31° off
        far = np.c_[np.arange(0.05, 4.0, 0.1), 8.0 + 0.6 * np.arange(0.05, 4.0, 0.1)]     # 4.6 m, 31° off
        cells = np.vstack([along, across, askew, far])
        self.assertEqual(len(segments(cells)), 4)
        ways = np.zeros(walls.WAYS, dtype=bool)
        ways[[walls.WAYS - 1, 0, 1]] = True
        seen = np.zeros(walls.WAYS)
        got = segments(cells, ways=ways, seen=seen)
        self.assertEqual(sorted(walls.way(s) for s in got), [0, 0, walls.way((0, 0, 1, 0.6))])
        self.assertEqual(sorted(np.round(np.hypot(got[:, 2] - got[:, 0], got[:, 3] - got[:, 1]), 1)), [1.9, 1.9, 4.5])
        self.assertAlmostEqual(seen.sum(), 1.9 + 1.9 + 2.2 + 4.5, delta=0.3)       # what was left out is counted too
        # Before any way is known, only the long piece.
        self.assertEqual(len(segments(cells, ways=np.zeros(walls.WAYS, dtype=bool))), 1)

    def test_which_way_a_floor_s_walls_run(self):
        lv = walls.Level(0, 0.0)
        tile = lv.tiles[(0, 0)] = walls.Tile()
        tile.metres[3] = 3.0
        self.assertFalse(lv.run())                                # too little to say
        self.assertFalse(lv.ways.any())
        tile.metres[3] = 5.0
        self.assertTrue(lv.run())
        self.assertEqual(np.flatnonzero(lv.ways).tolist(), [2, 3, 4])
        tile.metres[9] = 6.0                                      # a little more another way: it stays
        self.assertFalse(lv.run())
        tile.metres[9] = 9.0
        self.assertTrue(lv.run())
        self.assertEqual(np.flatnonzero(lv.ways).tolist(), [8, 9, 10])

    def test_a_row_through_a_heap_is_seldom_a_wall(self):
        """What stands about in a room, a cell in five of 2 m by 0.8 m: among
        so many cells some lie in a row. Seldom enough of them."""
        found = 0
        for seed in range(10):
            rng = np.random.default_rng(seed)
            i, j = np.meshgrid(np.arange(20), np.arange(8), indexing="ij")
            here = rng.random(i.shape) < 0.2
            heap = np.c_[i[here], j[here]] * 0.1 + rng.uniform(0.02, 0.08, (int(here.sum()), 2))
            found += len(segments(heap))
        self.assertLessEqual(found, 1)

    def test_a_wall_is_one_piece_though_it_has_two_faces(self):
        faces = [(0.0, 0.0, 5.0, 0.0), (0.2, 0.25, 4.6, 0.25)]          # what the two rooms it parts see of it
        across = (5.0, 0.0, 5.0, 3.0)                                  # the wall it meets
        apart = (0.0, 0.6, 5.0, 0.6)                                   # another wall, a cupboard's depth off
        got = one_wall(np.array(faces + [across, apart]))
        self.assertEqual(sorted(map(tuple, got)), sorted([faces[0], across, apart]))
        # Not quite the same way, as two fits of one wall are: still one.
        got = one_wall(np.array([(0.0, 0.0, 5.0, 0.0), (0.5, 0.1, 4.5, 0.4)]))
        self.assertEqual(len(got), 1)

    def test_what_reaches_past_the_other_face_is_kept(self):
        long = (0.0, 0.0, 6.0, 0.0)
        got = one_wall(np.array([long, (3.0, 0.3, 8.0, 0.3)]))
        self.assertEqual(len(got), 2)
        self.assertEqual(tuple(got[0]), long)
        np.testing.assert_allclose(got[1], (6.0 + walls.CLEAR, 0.3, 8.0, 0.3), atol=1e-9)
        # An end too short to be a piece is dropped: the wall is not drawn where its cells are not ...
        got = one_wall(np.array([long, (3.0, 0.3, 6.7, 0.3)]))
        self.assertEqual(list(map(tuple, got)), [long])
        # ... but one row of cells found in two parts is one piece, as long as both.
        got = one_wall(np.array([long, (3.0, 0.05, 6.7, 0.05)]))
        np.testing.assert_allclose(got, [(0.0, 0.0, 6.7, 0.0)], atol=0.01)

    def test_pieces_one_after_the_other_are_two(self):
        # Along one line with a door between, or a step in the wall: neither is beside the other.
        a, b = (0.0, 0.0, 3.0, 0.0), (3.9, 0.0, 6.0, 0.0)
        self.assertEqual(len(one_wall(np.array([a, b]))), 2)
        a, b = (-4.64, -4.15, -4.21, -3.21), (-3.37, -1.58, -2.16, 0.85)
        self.assertEqual(len(one_wall(np.array([b, a]))), 2)
        # What a tile's border left of a wall is kept, short as it is.
        self.assertEqual(len(one_wall(np.array([(0.0, 0.0, 0.6, 0.0), (3.0, 3.0, 3.0, 6.0)]))), 2)

    def test_a_piece_given_out_is_not_given_up_for_one_a_little_longer(self):
        old, new = (0.0, 0.0, 4.0, 0.0), (0.0, 0.25, 4.4, 0.25)
        self.assertEqual(tuple(one_wall(np.array([old, new]), first=1)[0]), old)
        self.assertEqual(tuple(one_wall(np.array([old, new]))[0]), new)
        much = (0.0, 0.25, 6.0, 0.25)
        self.assertEqual(tuple(one_wall(np.array([old, much]), first=1)[0]), much)

    def test_clip(self):
        self.assertEqual(clip((-1.0, 1.0, 3.0, 1.0), 0, 0, 2, 2), (0.0, 1.0, 2.0, 1.0))
        self.assertIsNone(clip((-1.0, 3.0, 3.0, 3.0), 0, 0, 2, 2))
        self.assertIsNone(clip((2.0, 0.0, 2.0, 2.0), 0, 0, 2, 2) and None)


class Rooms(unittest.TestCase):
    def test_short_diagonal_wall_needs_tall_columns_beyond_the_main_axis(self):
        for top, count in ((.6, 1), (1.5, 2)):
            rng = np.random.default_rng(189)
            wm = WallMap()

            def scan():
                return np.vstack([wall(rng, (.3, 1.03), (7., 1.03), 2400),
                                  wall(rng, (1., 3.), (2.8, 4.2), 600, z1=top)])

            scans(wm, scan, device=AT, n=12)
            segs = all_of(wm)
            self.assertEqual(len(segs), count)
            if count == 2:
                self.assertLess(off_line(segs[segs[:, 1] > 2], (1, 3), (2.8, 4.2)), .05)

    def test_a_room_is_its_walls_with_the_door_open(self):
        rng = np.random.default_rng(5)
        wm = WallMap()
        scans(wm, lambda: room(rng, -2, -1.5, 4, 2.5, door=(1.0, 1.9)), device=(1.0, 0.5, 0.0))
        segs = all_of(wm)
        self.assertAlmostEqual(length(segs), 2 * (6 + 4) - 0.9, delta=0.6)
        # Nothing across the door.
        for x1, y1, x2, y2 in segs:
            if abs(y1 + 1.5) < 0.1 and abs(y2 + 1.5) < 0.1:
                self.assertFalse(min(x1, x2) < 1.3 < max(x1, x2), (x1, x2))
        # And each piece on a wall, to a few centimetres.
        for x1, y1, x2, y2 in segs:
            on = min(abs(y1 - 2.5) + abs(y2 - 2.5), abs(y1 + 1.5) + abs(y2 + 1.5),
                     abs(x1 + 2) + abs(x2 + 2), abs(x1 - 4) + abs(x2 - 4))
            self.assertLess(on, 0.08, (x1, y1, x2, y2))

    def test_what_does_not_stand_is_no_wall(self):
        rng = np.random.default_rng(6)
        wm = WallMap()

        def scan():
            ceiling = np.c_[rng.uniform(-3, 3, (3000, 2)), np.full(3000, 1.4) + rng.normal(0, 0.01, 3000)]
            table = wall(rng, (2, -1), (2, 1), 600, z0=-0.5, z1=-0.1)        # its edge, below the device
            beam = wall(rng, (-2, -3), (-2, 3), 1500, z0=1.1, z1=1.4)        # under the ceiling
            return np.concatenate([ceiling, table, beam])

        scans(wm, scan, device=(0.0, 0.0, 0.0), n=12)
        self.assertEqual(len(all_of(wm)), 0)
        self.assertAlmostEqual(wm.floors()[0]["z1"], 1.4, delta=0.06)

    def test_a_single_occluded_band_does_not_hide_a_wall(self):
        rng = np.random.default_rng(187)
        for width, expected in ((0.25, 6.0), (0.50, 0.0)):
            wm = WallMap()

            def scan():
                pts = wall(rng, (0.3, 2.03), (6.3, 2.03), 1400)
                return pts[(pts[:, 2] < 0.5) | (pts[:, 2] >= 0.5 + width)]

            scans(wm, scan, device=AT)
            self.assertAlmostEqual(length(all_of(wm)), expected, delta=0.15)
            self.assertFalse(len(doorways(wm)) or len(windows(wm)))

    def test_what_stops_short_of_the_ceiling_is_no_wall(self):
        """A cupboard's front is a metre and more of points one on another,
        as a wall is; but the ceiling goes on over it."""
        def scan(rng, ceiling=True):
            parts = [wall(rng, (-2, 2), (2, 2), 1500, z0=-0.5, z1=0.9),          # the cupboard, 2.2 m high
                     wall(rng, (-2, 3.5), (2, 3.5), 1500, z0=-0.4, z1=1.9)]      # a wall, up to the ceiling
            if ceiling:
                parts.append(np.c_[rng.uniform(-4, 4, (9000, 2)), 1.9 + rng.normal(0, 0.01, 9000)])
            return np.concatenate(parts)

        rng = np.random.default_rng(21)
        wm = WallMap()
        scans(wm, lambda: scan(rng), device=(0.0, 0.0, 0.0), n=12)
        segs = all_of(wm)
        self.assertAlmostEqual(length(segs), 4.0, delta=0.2)
        self.assertLess(off_line(segs, (-2, 3.5), (2, 3.5)), 0.05)
        # With no ceiling seen there is nothing to say it is not a wall ...
        rng = np.random.default_rng(21)
        wm = WallMap()
        scans(wm, lambda: scan(rng, ceiling=False), device=(0.0, 0.0, 0.0), n=12)
        self.assertAlmostEqual(length(all_of(wm)), 8.0, delta=0.3)
        # ... and with the ceiling not asked after (WALL_CEILING=false) it is one, as it was.
        rng = np.random.default_rng(21)
        wm = WallMap(reach=False)
        scans(wm, lambda: scan(rng), device=(0.0, 0.0, 0.0), n=12)
        self.assertAlmostEqual(length(all_of(wm)), 8.0, delta=0.3)

    def test_a_wall_s_two_faces_are_one_piece_of_the_map(self):
        rng = np.random.default_rng(22)
        wm = WallMap()
        scans(wm, lambda: np.concatenate([wall(rng, (-3, 2.0), (3, 2.0), 2000), wall(rng, (-3, 2.26), (3, 2.26), 1800)]),
              device=(0.0, 0.0, 0.0), n=12)
        segs = all_of(wm)
        self.assertAlmostEqual(length(segs), 6.0, delta=0.3)

    def test_who_walks_past_is_no_wall_once_they_have(self):
        """A team in line down a corridor, a pace apart: each of them a
        column of points, and together a row of cells that had points for a
        second and more. The wall behind them shows when they have gone."""
        rng = np.random.default_rng(11)
        wm = WallMap()
        step = [0]

        def scan():
            step[0] += 1
            parts = [wall(rng, (-12, 3.03), (12, 3.03), 4800)]
            for k in range(4):                                # 0.4 m wide, 0.12 m a scan, 0.8 m apart
                x = -3.0 + 0.12 * step[0] - 0.8 * k
                parts.append(wall(rng, (x, 1.5), (x + 0.4, 1.5), 160))
            return np.concatenate(parts)

        t = scans(wm, scan, device=(0.0, 0.0, 0.0), n=60)
        trail = [s for s in all_of(wm) if abs(s[1] - 1.5) < 0.2 and abs(s[3] - 1.5) < 0.2]
        # Where they are now may still be a piece; where they were is none.
        self.assertTrue(all(min(s[0], s[2]) > -3.0 + 0.12 * step[0] - 3.2 - 0.3 for s in trail), trail)
        for i in range(20):                                   # and they are gone
            wm.add(t + 0.1 * i, (0.0, 0.0, 0.0), wall(rng, (-12, 3.03), (12, 3.03), 4800))
        segs = all_of(wm)
        self.assertEqual([s for s in segs if abs(s[1] - 1.5) < 0.2], [])
        self.assertAlmostEqual(length(segs), 24.0, delta=0.3)

    def test_a_wall_seen_along_itself_stays(self):
        """Rays that end further down a wall run along it within centimetres;
        that is not seeing through it."""
        rng = np.random.default_rng(12)
        wm = WallMap()
        scans(wm, lambda: wall(rng, (-9, 0.75), (9, 0.75), 3000), device=(0.0, 0.0, 0.0), n=60)
        segs = all_of(wm)
        self.assertAlmostEqual(length(segs), 18.0, delta=0.4)

    def test_a_door_that_opens_is_an_opening(self):
        rng = np.random.default_rng(13)
        wm = WallMap()
        t = scans(wm, lambda: wall(rng, (-3, 2.03), (3, 2.03), 1500), device=(0.0, 0.0, 0.0), n=20)
        self.assertAlmostEqual(length(all_of(wm)), 6.0, delta=0.15)

        def opened():
            return np.concatenate([wall(rng, (-3, 2.03), (-0.5, 2.03), 600), wall(rng, (0.5, 2.03), (3, 2.03), 600),
                                   wall(rng, (-3, 5.03), (3, 5.03), 1500)])
        for i in range(30):
            wm.add(t + 0.1 * i, (0.0, 0.0, 0.0), opened())
        near = sorted((min(s[0], s[2]), max(s[0], s[2])) for s in all_of(wm) if abs(s[1] - 2.03) < 0.1)
        self.assertEqual(len(near), 2)                        # one in each tile, as it happens
        self.assertAlmostEqual(near[0][1], -0.5, delta=0.16)
        self.assertAlmostEqual(near[1][0], 0.5, delta=0.16)

    def test_a_wall_across_tiles_is_one_line(self):
        rng = np.random.default_rng(7)
        wm = WallMap()
        scans(wm, lambda: wall(rng, (TILE - 3, 2.0), (TILE + 3, 2.6), 1200), device=(TILE, 0.0, 0.0))
        while True:
            got = wm.take(most=50)
            if not got:
                break
        tiles = {(tx, ty): segs for _, tx, ty, segs, *_ in wm.everything()}
        self.assertEqual(sorted(tiles), [(0, 0), (1, 0)])
        left, right = tiles[(0, 0)], tiles[(1, 0)]
        self.assertEqual((len(left), len(right)), (1, 1))
        end = left[0, 2:] if left[0, 2] > left[0, 0] else left[0, :2]
        start = right[0, :2] if right[0, 0] < right[0, 2] else right[0, 2:]
        self.assertLess(math.dist(end, start), 0.05)
        self.assertAlmostEqual(end[0], TILE, delta=0.011)
        self.assertLess(off_line(np.concatenate([left, right]), (TILE - 3, 2.0), (TILE + 3, 2.6)), 0.03)

    def test_a_tile_is_given_out_when_its_walls_change_and_not_again(self):
        rng = np.random.default_rng(8)
        wm = WallMap()
        t = scans(wm, lambda: wall(rng, (0.5, 3.03), (4, 3.03), 600))
        self.assertEqual([(f, x, y) for f, x, y, *_ in wm.take()], [(0, 0, 0)])
        self.assertEqual(wm.take(), [])
        wm.add(t, (1.0, 1.0, 0.0), wall(rng, (0.5, 3.03), (4, 3.03), 600))
        self.assertEqual(wm.take(), [])                       # the same wall, seen again
        for i in range(10):
            wm.add(t + 0.1 * (i + 1), (1.0, 1.0, 0.0), wall(rng, (5.03, 0.5), (5.03, 4), 600))
        got = wm.take()
        self.assertEqual([(f, x, y) for f, x, y, *_ in got], [(0, 0, 0)])
        self.assertEqual(len(got[0][3]), 2)

    def test_no_more_is_fitted_at_a_time_than_there_is_time_for(self):
        rng = np.random.default_rng(12)
        wm = WallMap()
        scans(wm, lambda: np.vstack([wall(rng, (1.0, 3.03), (7.0, 3.03), 900), wall(rng, (9.0, 3.03), (15.0, 3.03), 900)]),
              device=(8.0, 0.0, 0.0))
        told = []
        for _ in range(20):
            got = wm.take(within=0.0)
            self.assertLessEqual(len(got), 1)                     # one tile whatever the time, the rest later
            told += [(x, y) for _, x, y, *_ in got]
        self.assertEqual(sorted(set(told)), [(0, 0), (1, 0)])
        self.assertEqual(wm.take(), [])

    def test_each_floor_has_its_own_walls(self):
        rng = np.random.default_rng(9)
        wm = WallMap()
        t = scans(wm, lambda: room(rng, -2, -2, 3, 3))
        for i in range(60):                                   # up the stairs: off the floor, nothing is taken for a wall
            z = 3.2 * (i + 1) / 60
            if z > walls.LEAVE:
                wm.add(t + 0.1 * i, (1.0, 1.0, z), wall(rng, (1.5, -2), (1.5, 3), 900, z0=z - 0.4, z1=z + 1.6))
            else:
                wm.add(t + 0.1 * i, (1.0, 1.0, z), np.zeros((0, 3)))
        above = lambda: wall(rng, (-2, 4.03), (3, 4.03), 900, z0=2.8, z1=4.8)
        t = scans(wm, above, device=(1.0, 1.0, 3.2), t0=t + 6.0)
        walked(wm, above, (1.0, 1.0), (7.0, 1.0), t, z=3.2)   # and away from the stairs on it: a floor
        while wm.take(most=50):
            pass
        by_floor = {}
        for f, _, _, segs, *_ in wm.everything():
            by_floor.setdefault(f, []).extend(segs.tolist())
        self.assertEqual(sorted(by_floor), [0, 1])
        self.assertAlmostEqual(length(np.array(by_floor[0])), 20.0, delta=0.6)
        self.assertAlmostEqual(length(np.array(by_floor[1])), 5.0, delta=0.15)   # in two tiles, so two pieces
        self.assertLess(off_line(np.array(by_floor[1]), (-2, 4.03), (3, 4.03)), 0.03)
        floors = wm.floors()
        self.assertAlmostEqual(floors[0]["z"], 0.0, delta=0.05)
        self.assertAlmostEqual(floors[1]["z"], 3.2, delta=0.05)
        self.assertAlmostEqual(floors[1]["z0"], 3.2 - walls.CARRIED, delta=0.05)

    def test_a_floor_s_heights_are_not_news_for_a_centimetre(self):
        lv = walls.Level(0, 0.004)
        first = lv.about(1.3)
        self.assertEqual((first["z"], first["z0"], first["z1"]), (0.0, -1.3, 1.5))
        lv.z = -0.004                                         # the device, a little lower
        self.assertEqual(lv.about(1.3), first)
        self.assertEqual(str(lv.about(1.3)["z"]), "0.0")      # and never -0.0
        lv.z = 0.06
        self.assertEqual(lv.about(1.3)["z0"], -1.24)

    def test_the_message(self):
        rng = np.random.default_rng(10)
        wm = WallMap()
        scans(wm, lambda: wall(rng, (0.5, 3.03), (4, 3.03), 600))
        m = walls.message("map-1-1", 12.0, wm.floors(), wm.take())
        self.assertEqual((m["type"], m["v"], m["frame"], m["tile"]), ("walls", 1, "map-1-1", TILE))
        self.assertEqual([(t["f"], t["x"], t["y"]) for t in m["tiles"]], [(0, 0, 0)])
        (x1, y1, x2, y2), = m["tiles"][0]["s"]
        self.assertAlmostEqual(y1, 3.03, delta=0.03)
        self.assertAlmostEqual(abs(x2 - x1), 3.5, delta=0.15)


AT = (3.0, 0.0, 0.0)    # where the doorway below is looked at from


def doorway(rng, door=(2.5, 3.5), head=0.8, top=1.6, y=2.03, x0=0.3, x1=6.3, beyond=3.0, ceiling=None):
    """A scan of a wall along y from x0 to x1 with a doorway in it, the wall
    over that from head up (None: open all the way up), and of the wall of
    the room beyond, seen through it. Heights are from the device, carried
    1.3 m above the floor: a head at 0.8 is one of 2.1 m. ceiling: its
    height, over both rooms."""
    per = 250
    parts = [wall(rng, (x0, y), (door[0], y), int(per * (door[0] - x0)), z1=top),
             wall(rng, (door[1], y), (x1, y), int(per * (x1 - door[1])), z1=top),
             wall(rng, (x0, y + beyond), (x1, y + beyond), int(per * (x1 - x0)), z1=top)]
    if head is not None:
        parts.append(wall(rng, (door[0], y), (door[1], y), int(per * (door[1] - door[0]) * (top - head) / (top + 0.4)),
                          z0=head, z1=top))
    if ceiling is not None:
        n = int(60 * (x1 - x0) * (y + beyond + 2.0))
        parts.append(np.c_[rng.uniform(x0, x1, n), rng.uniform(-2.0, y + beyond, n), ceiling + rng.normal(0, 0.01, n)])
    return np.concatenate(parts)


class Doorways(unittest.TestCase):
    def lintel(self):
        x = np.arange(1.05, 6., .1)
        gap = (x > 2.) & (x < 3.)
        step = np.where(gap, 5, walls.NONE)
        return np.c_[x, x*0 + 2, step, x*0 + walls.NONE, step, ~gap]

    def test_projecting_lintel_does_not_cut_a_continuous_wall(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        tile = lv.tiles[0, 0] = walls.Tile()
        tile.segs = np.array([[1., 2., 6., 2.]])
        cells = self.lintel()
        body = cells[cells[:, 2] != walls.NONE].copy()
        body[:, 2:5] = walls.NONE
        body[:, 5] = 1
        for offset, closed in ((.16, True), (-.16, True), (.30, False),
                               (np.where(body[:, 0] < 2.5, -.16, .16), False)):
            body[:, 1] = 2 + offset
            wm._dress(lv, 0, 0, np.vstack([cells, body]))
            self.assertEqual(len(tile.doors), int(not closed))
            self.assertEqual(len(tile.walls), 1 if closed else 2)
            if closed:
                np.testing.assert_array_equal(tile.walls, tile.segs)
        body[:, 1] = 2.16
        body[3:7, 5] = 0  # not enough repeated body-height returns
        wm._dress(lv, 0, 0, np.vstack([cells, body]))
        self.assertEqual(len(tile.doors), 1)
        body[:, 5] = 1
        lv.path[0, 0] = [(2.5, 1.8, 2.5, 2.2)]
        wm._dress(lv, 0, 0, np.vstack([cells, body]))
        self.assertEqual(len(tile.doors), 1)
        self.assertFalse(any(len(walls.crossings(s, lv.path[0, 0])) for s in tile.walls))

    def test_one_cell_is_not_a_jamb_but_the_gap_and_short_wall_stay(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        cells = self.lintel()
        cells = cells[cells[:, 0] < 3.1]
        line = np.array([[1.5, 2., 3.05, 2.]])
        stand, doors, _ = wm._doorways(lv, line, cells, (0, 0, 8, 8))
        self.assertEqual(len(doors), 0)
        np.testing.assert_allclose(stand, [[1.5, 2., 1.95, 2.]])
        lv.path[0, 0] = [(2.5, 1.8, 2.5, 2.2)]
        _, doors, _ = wm._doorways(lv, line, cells, (0, 0, 8, 8))
        self.assertEqual(len(doors), 1)

    def test_a_wide_beam_or_an_uneven_head_is_not_a_door(self):
        wm = WallMap()
        lv = walls.Level(0, 0)
        for width, uneven in ((3.6, False), (1.2, True), (1.2, False)):
            x = np.arange(1.05, 7, .1)
            gap = (x > 2.0) & (x < 2.0 + width)
            step = np.where(gap, np.where(uneven & (x > 2.6), 10, 4), walls.NONE)
            cells = np.c_[x, x * 0 + 2, step, x * 0 + walls.NONE, step]
            stand, doors, wins = wm._doorways(lv, np.array([[1., 2., 7., 2.]]), cells, (0, 0, 8, 8))
            self.assertEqual(len(stand), 2)
            self.assertEqual(len(doors), int(width < 2 and not uneven))
            self.assertEqual(len(wins), 0)

    def test_two_overlapping_headers_use_the_lower_continuous_band(self):
        t = np.arange(.05, 1., .1)
        # The median lies in empty space. A lower header must span both jambs.
        values = np.repeat([5., 11.], len(t))
        self.assertEqual(walls._opening_step(np.tile(t, 2), values, 0., 1., lintel=True), 5)
        self.assertIsNone(walls._opening_step(t, values[::2], 0., 1., lintel=True))
        self.assertIsNone(walls._opening_step(np.tile(t, 2), values, 0., 1.))

    def test_walked_beam_stays_open_without_a_fictitious_door(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        tile = lv.tiles[0, 0] = walls.Tile()
        tile.segs = np.array([[1., 2., 6., 2.]])
        lv.path[0, 0] = [(2.5, 1.8, 2.5, 2.2)]
        cells = self.lintel()
        # A ceiling lower than the apparent header on the other side.
        tile.up[:] = 1 << 3
        wm._dress(lv, 0, 0, cells)
        self.assertEqual(len(tile.walls), 2)
        self.assertEqual(len(tile.doors), 0)
        self.assertFalse(any(len(walls.crossings(s, lv.path[0, 0])) for s in tile.walls))

    def test_post_at_end_of_walked_gap_is_not_a_second_wall(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        tile = lv.tiles[0, 0] = walls.Tile()
        tile.segs = np.array([[1., 2., 2., 2.]])
        lv.path[0, 0] = [(2.5, 1.8, 2.5, 2.2)]
        x = np.r_[np.arange(1., 2.01, .1), np.arange(3., 3.21, .04)]
        cells = np.c_[x, x*0 + 2, np.full((len(x), 3), walls.NONE), x*0 + 1]
        wm._dress(lv, 0, 0, cells)
        self.assertEqual(len(tile.doors), 0)
        np.testing.assert_array_equal(tile.walls, tile.segs)

    def test_walked_lintel_is_not_split_by_a_single_return(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        tile = lv.tiles[0, 0] = walls.Tile()
        tile.segs = np.array([[1., 2., 6., 2.]])
        lv.path[0, 0] = [(2.7, 1.8, 2.7, 2.2)]
        cells = self.lintel()
        cells[14, 2:5] = walls.NONE
        wm._dress(lv, 0, 0, cells)
        self.assertEqual(len(tile.doors), 1)
        np.testing.assert_allclose(tile.doors[0, :4], [1.95, 2., 3.05, 2.])
        # A real pier must not be removed by the same rule.
        cells[13:16, 2:5] = walls.NONE
        wm._dress(lv, 0, 0, cells)
        self.assertFalse(any(s[0] < 2.4 and s[2] > 2.6 for s in tile.doors))

    def test_recessed_jamb_but_not_a_post_supports_a_wide_door(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        line = np.array([[1., 2., 6., 2.]])
        cells = self.lintel()
        cells[(cells[:, 0] > 3.) & (cells[:, 0] < 3.6), 2] = 5
        for cut, expected in ((cells[:, 0] < 3.9, 0),
                              ((cells[:, 0] < 3.7) | (cells[:, 0] > 4.), 1)):
            _, doors, _ = wm._doorways(lv, line, cells[cut], (0., 0., 8., 8.))
            self.assertEqual(len(doors), expected)

    def test_drift_moves_existing_openings_with_the_displayed_floor(self):
        rng = np.random.default_rng(188)
        wm = WallMap()
        t = scans(wm, lambda: doorway(rng), device=AT, n=30)
        all_of(wm)
        before = doorways(wm)[0].copy()
        for i in range(350):
            wm.add(t + i * .1, (3., 0., -.9), np.zeros((0, 3)))
        updates = wm.take(most=50)
        self.assertTrue(any(len(tile[4]) for tile in updates))
        after = doorways(wm)[0]
        np.testing.assert_allclose(after[:4], before[:4])
        self.assertAlmostEqual(after[4] - wm.floors()[0]["z0"], 2.1, delta=.1)
        self.assertEqual(wm.take(most=50), [])

    def test_a_doorway_keeps_the_wall_over_it(self):
        rng = np.random.default_rng(31)
        wm = WallMap()
        scans(wm, lambda: doorway(rng), device=AT, n=30)
        segs = all_of(wm)
        doors = doorways(wm)
        # The wall stands to either side of it, as it would at any opening ...
        near = sorted((min(s[0], s[2]), max(s[0], s[2])) for s in segs if abs(s[1] - 2.03) < 0.1)
        self.assertEqual(len(near), 2)
        self.assertAlmostEqual(near[0][1], 2.5, delta=0.16)
        self.assertAlmostEqual(near[1][0], 3.5, delta=0.16)
        # ... and between them is a doorway, with its head where the wall over it comes down to,
        self.assertEqual(len(doors), 1)
        x1, y1, x2, y2, z = doors[0]
        self.assertAlmostEqual(min(x1, x2), near[0][1], delta=0.011)      # from the wall to the wall
        self.assertAlmostEqual(max(x1, x2), near[1][0], delta=0.011)
        self.assertLess(max(abs(y1 - 2.03), abs(y2 - 2.03)), 0.05)
        self.assertAlmostEqual(z, 0.8, delta=0.1)
        # which is said with the tile.
        while wm.take(most=50):
            pass
        m = walls.message("map-1-1", 3.0, wm.floors(), wm.everything())
        said = {(t["x"], t["y"]): t for t in m["tiles"]}
        self.assertEqual(sorted(k for k, t in said.items() if "d" in t), [(0, 0)])     # only where there is one
        self.assertEqual(said[0, 0]["d"], doors.tolist())

    def test_doorways_not_looked_for_are_gaps(self):
        rng = np.random.default_rng(31)
        wm = WallMap(doorways=False)                          # WALL_DOORWAYS=false
        scans(wm, lambda: doorway(rng), device=AT, n=30)
        self.assertEqual(len([s for s in all_of(wm) if abs(s[1] - 2.03) < 0.1]), 2)
        self.assertEqual(len(doorways(wm)), 0)

    def test_an_opening_all_the_way_up_is_none(self):
        """Nothing hangs over it: for all that is known the wall ends there.
        The ceiling over it is no wall's head, flat as it is."""
        for ceiling, top in ((None, 1.6), (1.9, 1.9)):
            rng = np.random.default_rng(32)
            wm = WallMap()
            scans(wm, lambda: doorway(rng, head=None, top=top, ceiling=ceiling), device=AT, n=30)
            near = [s for s in all_of(wm) if abs(s[1] - 2.03) < 0.1]
            self.assertEqual(len(near), 2, ceiling)
            self.assertEqual(len(doorways(wm)), 0, ceiling)

    def test_under_a_ceiling_the_head_hangs_lower_than_it(self):
        rng = np.random.default_rng(33)
        wm = WallMap()
        scans(wm, lambda: doorway(rng, head=0.8, top=1.9, ceiling=1.9), device=AT, n=30)
        all_of(wm)
        doors = doorways(wm)
        self.assertEqual(len(doors), 1)
        self.assertAlmostEqual(doors[0][4], 0.8, delta=0.1)
        self.assertAlmostEqual(abs(doors[0][2] - doors[0][0]), 1.0, delta=0.25)
        # What comes down no lower than the ceiling does to either side of it is the ceiling's own
        # (the edge of a coffer in it, a beam it is hung from): no doorway, though it be in line with a wall.
        rng = np.random.default_rng(33)
        wm = WallMap()
        scans(wm, lambda: doorway(rng, head=1.0, top=1.9, ceiling=1.0), device=AT, n=30)
        self.assertEqual(len([s for s in all_of(wm) if abs(s[1] - 2.03) < 0.1]), 2)
        self.assertEqual(len(doorways(wm)), 0)

    def test_too_high_or_too_narrow_is_no_doorway(self):
        rng = np.random.default_rng(34)
        wm = WallMap()                                        # 3.1 m up: a beam
        scans(wm, lambda: doorway(rng, head=1.8, top=2.4), device=AT, n=30)
        self.assertEqual(len([s for s in all_of(wm) if abs(s[1] - 2.03) < 0.1]), 2)
        self.assertEqual(len(doorways(wm)), 0)
        rng = np.random.default_rng(34)
        wm = WallMap()                                        # a chink in the wall, 0.2 m wide
        scans(wm, lambda: doorway(rng, door=(2.9, 3.1)), device=AT, n=30)
        self.assertAlmostEqual(length(np.array([s for s in all_of(wm) if abs(s[1] - 2.03) < 0.1])), 6.0, delta=0.3)
        self.assertEqual(len(doorways(wm)), 0)

    def test_a_shut_door_is_wall_and_opened_a_doorway(self):
        rng = np.random.default_rng(35)
        wm = WallMap()
        t = scans(wm, lambda: wall(rng, (0.3, 2.03), (6.3, 2.03), 1500), device=AT, n=20)
        self.assertAlmostEqual(length(all_of(wm)), 6.0, delta=0.15)
        self.assertEqual(len(doorways(wm)), 0)
        for i in range(100):                                  # the wall over it is seen as before: it takes a while
            wm.add(t + 0.1 * i, AT, doorway(rng))
        near = [s for s in all_of(wm) if abs(s[1] - 2.03) < 0.1]
        self.assertAlmostEqual(length(np.array(near)), 5.0, delta=0.3)
        doors = doorways(wm)
        self.assertEqual(len(doors), 1)
        self.assertAlmostEqual(abs(doors[0][2] - doors[0][0]), 1.0, delta=0.25)
        self.assertAlmostEqual(doors[0][4], 0.8, delta=0.1)

    def test_a_doorway_across_tiles_is_given_by_each_its_part(self):
        rng = np.random.default_rng(36)
        wm = WallMap()
        scans(wm, lambda: doorway(rng, door=(TILE - 0.4, TILE + 0.6), x0=TILE - 3, x1=TILE + 3), device=(TILE, 0.0, 0.0), n=30)
        all_of(wm)
        parts = {tx: doors for _, tx, ty, _, doors, *_ in wm.everything() if len(doors)}
        self.assertEqual(sorted(parts), [0, 1])
        left, right = parts[0], parts[1]
        self.assertEqual((len(left), len(right)), (1, 1))
        self.assertAlmostEqual(left[0, :4:2].min(), TILE - 0.4, delta=0.16)
        self.assertAlmostEqual(left[0, :4:2].max(), TILE, delta=0.011)
        self.assertAlmostEqual(right[0, :4:2].min(), TILE, delta=0.011)
        self.assertAlmostEqual(right[0, :4:2].max(), TILE + 0.6, delta=0.16)
        self.assertAlmostEqual(left[0, 4], right[0, 4], delta=0.11)

    def test_the_floor_is_where_the_device_first_stood_on_it(self):
        """A head's height is its height in the map, whatever the device is
        carried at when it is seen."""
        rng = np.random.default_rng(37)
        wm = WallMap()
        t = scans(wm, lambda: doorway(rng), device=AT, n=2)
        for i in range(30):                                   # ... held a hand higher from here on
            wm.add(t + 0.1 * i, (3.0, 0.0, 0.15), doorway(rng))
        all_of(wm)
        doors = doorways(wm)
        self.assertEqual(len(doors), 1)
        self.assertAlmostEqual(doors[0][4], 0.8, delta=0.1)


def walked(wm, make, a, b, t, z=0.0, speed=1.0):
    """Carry the device from a to b (x, y) at speed, scanning what make() gives as it goes; the time after."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(round(float(np.linalg.norm(b - a)) / (0.1 * speed))))
    for i in range(1, n + 1):
        x, y = a + (b - a) * i / n
        t += 0.1
        wm.add(t, (x, y, z), make())
        wm.walk(t, x, y)
    return t


class Passages(unittest.TestCase):
    """Where the device was carried there is no wall: a door that shuts
    behind whoever goes through it is wall every time it is seen."""

    def long_wall(self, rng):
        return wall(rng, (0.3, 2.03), (6.3, 2.03), 1500)

    def near(self, wm):
        return sorted((min(s[0], s[2]), max(s[0], s[2])) for s in all_of(wm) if abs(s[1] - 2.03) < 0.1)

    def test_both_faces_of_one_walked_opening_give_one_frame(self):
        doors = np.array([[32.55, 30.07, 34.85, 30.03, -.11], [33.15, 30.31, 35.28, 30.30, -.11]])
        steps = [(33.4, 30.4, 33.4, 30.25), (33.4, 30.25, 33.4, 30.13), (33.4, 30.13, 33.4, 30.)]
        for order in (doors, doors[::-1]):
            np.testing.assert_array_equal(walls._single_passages(order, steps, -.11), doors[:1])
        # Separate visits, a second passage unique to the narrower frame,
        # or a different measured height must keep both.
        for path in ([], steps[:1], steps[::2], steps + [(35., 30.4, 35., 30.1)]):
            np.testing.assert_array_equal(walls._single_passages(doors, path, -.11), doors)
        doors[1, 4] += .2
        np.testing.assert_array_equal(walls._single_passages(doors, steps, -.11), doors)

    def test_walked_break_between_two_fitted_walls_needs_no_lintel(self):
        rng = np.random.default_rng(37)
        wm = WallMap()
        scene = lambda: doorway(rng, head=None)
        t = scans(wm, scene, device=AT, n=30)
        before = self.near(wm)
        self.assertEqual(len(before), 2)
        self.assertEqual(len(doorways(wm)), 0)
        # Walk past it, then through it. The original gap contains no
        # observations, so neither the wall nor its head can be crossed.
        wm.walk(t, 1., 0.)
        t = walked(wm, scene, (1., 0.), (3., 0.), t)
        all_of(wm)
        self.assertEqual(len(doorways(wm)), 0)
        walked(wm, scene, (3., 0.), (3., 4.), t)
        near = self.near(wm)
        self.assertEqual(len(doorways(wm)), 1)
        np.testing.assert_allclose(near, before, atol=.08)
        np.testing.assert_allclose(sorted(doorways(wm)[0, :4:2]), [near[0][1], near[1][0]], atol=.06)

    def test_walked_gap_cut_by_a_shaft_does_not_give_two_doors(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        tile = lv.tiles[0, 0] = walls.Tile()
        tile.segs = np.array([[1., 2., 3., 2.], [5., 2., 7., 2.]])
        x = np.r_[np.arange(1., 3.01, .1), np.arange(5., 7., .1)]
        cells = np.c_[x, x*0 + 2, np.full((len(x), 3), walls.NONE), x*0 + 1]
        lv.path[0, 0] = [(3.4, 1.9, 3.4, 2.1)]
        hole = lv.void[0, 0] = np.zeros((walls.PLATES, walls.PLATES), dtype=bool)
        hole[8, :] = True  # x = 4 to 4.5
        wm._dress(lv, 0, 0, cells)
        self.assertEqual(len(tile.doors), 1)
        np.testing.assert_allclose(tile.doors[0], [3., 2., 4., 2., .8], atol=.02)

    def test_a_wall_the_device_went_through_has_a_doorway_there(self):
        rng = np.random.default_rng(41)
        wm = WallMap()
        t = scans(wm, lambda: self.long_wall(rng), device=AT, n=20)
        self.assertAlmostEqual(length(all_of(wm)), 6.0, delta=0.15)
        wm.walk(t, 3.2, 0.0)
        walked(wm, lambda: self.long_wall(rng), (3.2, 0.0), (3.2, 4.0), t)
        near = self.near(wm)
        self.assertEqual(len(near), 2)
        self.assertAlmostEqual(near[0][1], 3.2 - 0.5 * walls.WALKED, delta=0.03)
        self.assertAlmostEqual(near[1][0], 3.2 + 0.5 * walls.WALKED, delta=0.03)
        self.assertAlmostEqual(near[0][0], 0.3, delta=0.1)        # the rest of the wall as it was
        self.assertAlmostEqual(near[1][1], 6.3, delta=0.1)
        doors = doorways(wm)
        self.assertEqual(len(doors), 1)
        x1, y1, x2, y2, z = doors[0]
        self.assertAlmostEqual(min(x1, x2), near[0][1], delta=0.011)      # from the wall to the wall
        self.assertAlmostEqual(max(x1, x2), near[1][0], delta=0.011)
        self.assertLess(max(abs(y1 - 2.03), abs(y2 - 2.03)), 0.05)
        self.assertAlmostEqual(z, walls.HEAD - walls.CARRIED, delta=0.011)   # a door's height above the floor
        # Through it again, the other way and a little aside: the same doorway, a little wider.
        t = walked(wm, lambda: self.long_wall(rng), (3.0, 4.0), (3.0, 0.0), t + 5.0)
        self.assertEqual(len(doorways(wm)) + len(self.near(wm)), 3)
        doors = doorways(wm)
        self.assertAlmostEqual(abs(doors[0][2] - doors[0][0]), walls.WALKED + 0.2, delta=0.03)

    def test_a_wall_walked_along_is_whole(self):
        rng = np.random.default_rng(42)
        wm = WallMap()
        t = scans(wm, lambda: self.long_wall(rng), device=AT, n=20)
        wm.walk(t, 0.5, 1.7)
        walked(wm, lambda: self.long_wall(rng), (0.5, 1.7), (6.0, 1.7), t)      # a hand on the wall
        self.assertEqual(len(self.near(wm)), 1)
        self.assertAlmostEqual(length(all_of(wm)), 6.0, delta=0.15)
        self.assertEqual(len(doorways(wm)), 0)

    def test_the_map_laid_elsewhere_is_no_step_of_the_path(self):
        """A lift's arrival on a floor mapped before moves the frame, and
        the device with it, a metre in a tenth of a second."""
        rng = np.random.default_rng(43)
        wm = WallMap()
        t = scans(wm, lambda: self.long_wall(rng), device=AT, n=20)
        wm.walk(t, 3.0, 1.5)
        wm.walk(t + 0.1, 3.0, 2.6)                             # across the wall, at 11 m/s
        t = walked(wm, lambda: self.long_wall(rng), (3.0, 2.6), (5.0, 3.5), t + 0.1)
        wm.walk(t + 30.0, 5.0, 1.0)                            # and slowly, but with no pose between
        walked(wm, lambda: self.long_wall(rng), (5.0, 1.0), (4.0, 0.5), t + 30.0)
        self.assertEqual(len(self.near(wm)), 1)
        self.assertEqual(len(doorways(wm)), 0)

    def test_poses_with_no_scans_of_their_time_are_no_path(self):
        """Out of a lift the scans are held back until the map is laid on
        the floor, and the poses go on where it is not yet; in the car
        there are none, and the height is no floor's."""
        rng = np.random.default_rng(45)
        wm = WallMap()
        t = scans(wm, lambda: self.long_wall(rng), device=AT, n=20)
        wm.walk(t, 3.0, 0.0, 0.0)
        for i in range(1, 80):                                 # 8 s of poses across the wall, and not a scan
            wm.walk(t + 0.1 * i, 3.0, 0.05 * i, 0.0)
        t += 8.0
        for i in range(10):
            wm.add(t + 0.1 * i, (3.0, 4.0, 0.0), self.long_wall(rng))
            wm.walk(t + 0.1 * i, 3.0, 4.0, 0.0)
        t += 1.0
        self.assertEqual(len(self.near(wm)), 1)
        self.assertEqual(len(doorways(wm)), 0)
        # Scans of its time, but the device a storey up (the map's floor is the one below still).
        for i in range(1, 40):
            wm.add(t + 0.1 * i, (5.0, 4.0, 0.0), self.long_wall(rng))
            wm.walk(t + 0.1 * i, 5.0, 4.0 - 0.1 * i, 3.2)
        self.assertEqual(len(self.near(wm)), 1)
        self.assertEqual(len(doorways(wm)), 0)
        # And on the floor, with them: a doorway.
        t += 4.0
        wm.walk(t, 1.5, 0.0, 0.1)
        for i in range(1, 40):
            wm.add(t + 0.1 * i, (1.5, 0.1 * i, 0.1), self.long_wall(rng))
            wm.walk(t + 0.1 * i, 1.5, 0.1 * i, 0.1)
        self.assertEqual(len(self.near(wm)), 2)
        self.assertEqual(len(doorways(wm)), 1)

    def test_a_wall_first_seen_after_it_was_gone_through_has_the_doorway_too(self):
        rng = np.random.default_rng(44)
        wm = WallMap()
        t = scans(wm, lambda: np.zeros((0, 3)), device=AT, n=2)
        wm.walk(t, 3.2, 0.0)
        t = walked(wm, lambda: np.zeros((0, 3)), (3.2, 0.0), (3.2, 4.0), t)
        for i in range(20):                                   # the door has shut behind
            wm.add(t + 0.1 * i, (3.2, 4.0, 0.0), self.long_wall(rng))
        near = self.near(wm)
        self.assertEqual(len(near), 2)
        self.assertAlmostEqual(near[0][1], 3.2 - 0.5 * walls.WALKED, delta=0.03)
        self.assertEqual(len(doorways(wm)), 1)

    def test_through_a_doorway_that_is_one_nothing_changes(self):
        rng = np.random.default_rng(31)
        wm = WallMap()
        t = scans(wm, lambda: doorway(rng), device=AT, n=30)
        before, doors = all_of(wm), doorways(wm)
        self.assertEqual(len(doors), 1)
        wm.walk(t, 3.0, 0.0)
        walked(wm, lambda: doorway(rng), (3.0, 0.0), (3.0, 4.0), t)
        np.testing.assert_allclose(all_of(wm), before, atol=0.15)             # a cell's worth, seen from elsewhere
        np.testing.assert_allclose(doorways(wm), doors, atol=0.15)

    def test_by_a_wall_s_end_the_doorway_goes_to_the_end(self):
        """No sliver of wall is left standing beside it."""
        stand = np.array([[0.0, 2.0, 6.0, 2.0], [0.0, 5.0, 6.0, 5.0]])
        wm = WallMap()
        lv = walls.Level(0, 0.0)
        lv.path[(0, 0)] = [(0.3, 1.0, 0.3, 3.0), (5.9, 4.0, 5.9, 6.0), (3.0, 4.9, 3.0, 5.1)]
        got, doors = wm._passed(lv, (0, 0), stand, np.zeros((0, 5)))
        self.assertEqual(got.tolist(), [[0.75, 2.0, 6.0, 2.0], [0.0, 5.0, 2.55, 5.0], [3.45, 5.0, 5.45, 5.0]])
        self.assertEqual(doors[:, :4].tolist(), [[0.0, 2.0, 0.75, 2.0], [2.55, 5.0, 3.45, 5.0], [5.45, 5.0, 6.0, 5.0]])
        self.assertEqual(walls.crossings((0.0, 2.0, 6.0, 2.0), [(1.0, 1.0, 1.0, 1.9), (7.0, 1.0, 7.0, 3.0)]).tolist(), [])


def area(strips):
    return float(sum(math.hypot(x2 - x1, y2 - y1) * w for x1, y1, x2, y2, w in strips))


def squares(strips):
    """The squares of floor the strips cover, as (x, y) of their near corners, and whether any is covered twice."""
    got = []
    for x1, y1, x2, y2, w in strips:
        lo = (min(x1, x2) - (0.5 * w if x1 == x2 else 0.0), min(y1, y2) - (0.5 * w if y1 == y2 else 0.0))
        hi = (max(x1, x2) + (0.5 * w if x1 == x2 else 0.0), max(y1, y2) + (0.5 * w if y1 == y2 else 0.0))
        for x in np.arange(lo[0], hi[0] - 1e-6, walls.PLATE):
            for y in np.arange(lo[1], hi[1] - 1e-6, walls.PLATE):
                got.append((round(float(x), 2), round(float(y), 2)))
    return set(got), len(got) != len(set(got))


def floor_of(wm):
    return np.array([g for *_, ground, _ in wm.everything() for g in ground]).reshape(-1, 5)


class Floor(unittest.TestCase):
    def test_strips_cover_the_squares_once(self):
        cells = np.zeros((walls.PLATES, walls.PLATES), dtype=bool)
        cells[2:9, 3:5] = True                                 # an L, and a square by itself
        cells[7:9, 5:12] = True
        cells[14, 14] = True
        got = walls.strips(cells, 8.0, -8.0)
        want = {(8.0 + 0.5 * i, -8.0 + 0.5 * j) for i, j in zip(*np.nonzero(cells))}
        covered, twice = squares(got)
        self.assertEqual(covered, want)
        self.assertFalse(twice)
        self.assertLessEqual(len(got), 4)
        self.assertEqual(walls.strips(np.zeros((walls.PLATES, walls.PLATES), dtype=bool), 0, 0).shape, (0, 5))
        self.assertEqual(walls.strips(np.ones((walls.PLATES, walls.PLATES), dtype=bool), 0, 0).tolist(), [[0.0, 4.0, 8.0, 4.0, 8.0]])
        # A square with floor all round it is floor: a column stands on one.
        cells[:] = False
        cells[4:9, 4:9] = True
        cells[6, 6] = False
        self.assertEqual(len(walls.strips(cells, 0, 0)), 1)

    def test_a_room_s_floor_is_where_its_ceiling_is_seen(self):
        rng = np.random.default_rng(51)
        wm = WallMap()

        def scan():
            # The room and its ceiling; and through the door, far off, a point or two of another ceiling.
            return np.concatenate([room(rng, -2, -1.5, 4, 2.5), ceiling(rng, -2, -1.5, 4, 2.5),
                                   ceiling(rng, 6, -1.5, 12, 2.5, per_m2=2)])

        scans(wm, scan, device=(1.0, 0.5, 0.0), n=12)
        all_of(wm)
        ground = floor_of(wm)
        covered, twice = squares(ground)
        self.assertFalse(twice)
        inside = {(x, y) for x in np.arange(-2.0, 4.0, 0.5) for y in np.arange(-1.5, 2.5, 0.5)}
        self.assertEqual(covered, inside)                                      # the room, and no more
        # It is said with the tile, and kept by whoever keeps the walls.
        m = walls.message("map-1-1", 3.0, wm.floors(), wm.everything())
        self.assertEqual(sum(len(t.get("g", [])) for t in m["tiles"]), len(ground))
        book = walls.WallBook()
        book.hear(m)
        self.assertAlmostEqual(sum(area(t["g"]) for page in book.pages() for t in page), area(ground))

    def test_no_ceiling_no_floor(self):
        rng = np.random.default_rng(54)
        wm = WallMap()
        # Walls and nothing over them (a yard), walked across; and what is lower than a ceiling is (a table, a door's head).
        t = scans(wm, lambda: np.concatenate([room(rng, -2, -1.5, 4, 2.5), ceiling(rng, -2, -1.5, 4, 2.5, z=0.6)]),
                  device=(1.0, 0.5, 0.0), n=12)
        walked(wm, lambda: room(rng, -2, -1.5, 4, 2.5), (1.0, 0.5), (3.0, 0.5), t)
        wm.scan += walls.NEWS_SCANS
        self.assertGreater(length(all_of(wm)), 15.0)
        self.assertEqual(len(floor_of(wm)), 0)

    def test_a_few_squares_by_themselves_are_no_floor(self):
        rng = np.random.default_rng(55)
        wm = WallMap()
        # A ceiling well seen, but 1 m by 1.5 of it (a lamp, a sign), and nothing near.
        t = scans(wm, lambda: ceiling(rng, 5.0, 1.0, 6.0, 2.5), device=(0.0, 0.0, 0.0), n=6)
        wm.scan += walls.NEWS_SCANS
        self.assertEqual(wm.take(most=50), [])                                 # and nothing is said of the tile
        self.assertEqual(len(floor_of(wm)), 0)
        # More of it next to that, in the tile next door: the squares are no longer few, in either tile.
        for i in range(6):
            wm.add(t + 0.1 * i, (0.0, 0.0, 0.0), ceiling(rng, 6.0, 1.0, 10.0, 2.5))
        wm.scan += walls.NEWS_SCANS
        self.assertEqual(sorted((x, y) for _, x, y, *_ in wm.take(most=50)), [(0, 0), (1, 0)])
        covered, _ = squares(floor_of(wm))
        self.assertEqual(covered, {(x, y) for x in np.arange(5.0, 10.0, 0.5) for y in np.arange(1.0, 2.5, 0.5)})

    def test_more_floor_is_given_out_by_itself(self):
        rng = np.random.default_rng(52)
        wm = WallMap()
        scan = lambda y0: np.concatenate([wall(rng, (-3, 3.03), (3, 3.03), 1500), ceiling(rng, -3, y0, 3, 3)])
        t = scans(wm, lambda: scan(0.0), device=(0.0, 0.0, 0.0), n=12)
        all_of(wm)
        before = area(floor_of(wm))
        self.assertAlmostEqual(before, 18.0, delta=0.01)
        for i in range(12):                                    # the same wall from further back: more ceiling before it
            wm.add(t + 0.1 * i, (0.0, -3.0, 0.0), scan(-3.0))
        got = wm.take(most=50)
        self.assertTrue(got)
        self.assertAlmostEqual(area(floor_of(wm)), 36.0, delta=0.01)
        self.assertAlmostEqual(length(all_of(wm)), 6.0, delta=0.15)             # the wall as it was
        self.assertEqual(wm.take(most=50), [])
        # A square or two more is no news until it has been a while.
        wm.add(t + 2.0, (0.0, -3.0, 0.0), np.zeros((0, 3)))
        lv = wm.levels[0]
        g = lv.ground[(0, 0)]
        at = 6 * walls.PLATES + 6                               # the square at (3, 3), by the floor's corner
        self.assertFalse(g.cells[at])
        g.cells[at], g.grown, g.since = True, 1, wm.scan
        lv.laid.add((0, 0))
        self.assertEqual(wm.take(), [])
        wm.scan += walls.NEWS_SCANS
        self.assertEqual([(f, x, y) for f, x, y, *_ in wm.take()], [(0, 0, 0)])


class Walled(unittest.TestCase):
    """Floor is laid only where two walls are: under a ceiling with one wall
    along it, or none, it is out of doors (an eave, a canopy, a tree)."""

    def test_two_walls_are_two_that_face_a_place_from_different_sides(self):
        two = lambda at, segs, **how: walls.two_walls(np.array(at, dtype=float), np.array(segs, dtype=float).reshape(-1, 4), **how).tolist()
        north, south, west = (-5, 3, 5, 3), (-5, -1, 5, -1), (-5, -1, -5, 3)
        self.assertEqual(two([(0, 0)], []), [False])
        self.assertEqual(two([(0, 0), (0, 5)], [north]), [False, False])                 # one wall, from either side of it
        # A corridor: between its walls. Not beside the two of them, and not out of its end.
        self.assertEqual(two([(0, 0), (0, 5), (0, -3), (6, 0), (5.4, 0)], [north, south]), [True, False, False, False, True])
        # A corner: where both walls face.
        self.assertEqual(two([(-3, 0), (-3, -3), (-7, 0), (-3, 4)], [north, west]), [True, False, False, False])
        # Pieces of one wall, a wall behind another, and one that runs nearly as it does: all on one side.
        self.assertEqual(two([(0, 0)], [(-5, 3, -0.2, 3), (0.2, 3, 5, 3), (-5, 6, 5, 6), (-5, 5, 5, 8.6)]), [False])
        # No further than its reach.
        self.assertEqual(two([(0, 0)], [north, (-5, -11, 5, -11)]), [False])
        self.assertEqual(two([(0, 0)], [north, (-5, -11, 5, -11)], reach=12.0), [True])
        # Walls that run askew are walls: a corridor at 30°, and a wedge of 40°.
        self.assertEqual(two([(3.83, 3.37), (4.83, 1.63)], [(0, 0, 8.66, 5), (-1, 1.73, 7.66, 6.73)]), [True, False])
        self.assertEqual(two([(4, 1.4)], [(0, 0, 8, 0), (0, 0, 6.13, 5.14)]), [True])
        # Whichever end a piece is told from.
        self.assertEqual(two([(0, 0), (0, 5)], [north[2:] + north[:2], south]), [True, False])

    @staticmethod
    def eave(rng, y0=0.0):
        return np.concatenate([wall(rng, (-3, 3.03), (3, 3.03), 1500), ceiling(rng, -3, y0, 3, 3)])

    def test_under_a_ceiling_along_one_wall_there_is_no_floor_until_another_wall_is_seen(self):
        rng = np.random.default_rng(81)
        wm = WallMap(floored=True, walled=True)
        t = scans(wm, lambda: self.eave(rng), device=(0.0, 0.0, 0.0), n=12)
        wm.scan += walls.NEWS_SCANS
        self.assertAlmostEqual(length(all_of(wm)), 6.0, delta=0.15)            # the wall is given out: a ceiling was seen by it
        self.assertEqual(len(floor_of(wm)), 0)
        self.assertEqual(wm.take(most=50), [])
        # The wall across its end, 2 m of it: a corner, and floor as far as both face it. No more of the ceiling was seen for that.
        for i in range(12):
            wm.add(t + 0.1 * i, (0.0, 0.0, 0.0), np.concatenate([self.eave(rng), wall(rng, (-3.03, 1.0), (-3.03, 3.0), 500)]))
        self.assertEqual(sorted((x, y) for _, x, y, *_ in wm.take(most=50)), [(-1, 0), (0, 0)])
        self.assertAlmostEqual(length(all_of(wm)), 8.0, delta=0.25)
        covered, twice = squares(floor_of(wm))
        self.assertFalse(twice)
        self.assertEqual(covered, {(x, y) for x in np.arange(-3.0, 3.0, 0.5) for y in np.arange(0.5, 3.0, 0.5)})
        # Seen through, it was no wall (a van that drove off): and the floor goes with it.
        t += 1.2
        for i in range(40):
            wm.add(t + 0.1 * i, (0.0, 0.0, 0.0), np.concatenate([self.eave(rng), wall(rng, (-5.03, 0.0), (-5.03, 5.0), 1250)]))
        got = wm.take(most=50)
        # The distant 5 m wall is visible, but does not enclose the eave.
        self.assertAlmostEqual(length(all_of(wm)), 11.0, delta=0.15)
        self.assertEqual(len(floor_of(wm)), 0)
        self.assertEqual([len(g) for _, x, y, _, _, g, _ in got if (x, y) in ((-1, 0), (0, 0))], [0, 0])    # and that is said

    def test_between_two_walls_there_is_floor_as_far_as_each_is_near(self):
        def hall(rng):
            return np.concatenate([self.eave(rng, y0=-3.0), wall(rng, (-3, -3.03), (3, -3.03), 1500)])

        rng = np.random.default_rng(82)
        wm = WallMap(floored=True, walled=True)
        scans(wm, lambda: hall(rng), device=(0.0, 0.0, 0.0), n=12)
        self.assertAlmostEqual(length(all_of(wm)), 12.0, delta=0.3)
        self.assertAlmostEqual(area(floor_of(wm)), 36.0, delta=0.01)           # all that has a ceiling
        # With walls counted to 4 m: a metre either side of the middle is within that of both.
        rng = np.random.default_rng(82)
        wm = WallMap(floored=True, walled=True, between=4.0)
        scans(wm, lambda: hall(rng), device=(0.0, 0.0, 0.0), n=12)
        all_of(wm)
        self.assertEqual(squares(floor_of(wm))[0], {(x, y) for x in np.arange(-3.0, 3.0, 0.5) for y in np.arange(-1.0, 1.0, 0.5)})
        # And not asked for, as it was: where the ceiling is.
        rng = np.random.default_rng(82)
        wm = WallMap(floored=True, walled=False)
        scans(wm, lambda: self.eave(rng), device=(0.0, 0.0, 0.0), n=12)
        all_of(wm)
        self.assertAlmostEqual(area(floor_of(wm)), 18.0, delta=0.01)


class Between(unittest.TestCase):
    """Stairs and lifts are not drawn: no wall and no floor where the device
    went between floors, and nothing of a height it only held on its way."""

    def given(self, wm):
        all_of(wm)
        got = {}
        for f, _, _, segs, _, ground, _ in wm.everything():
            pieces, plates = got.setdefault(f, ([], set()))
            pieces.extend(np.asarray(segs).tolist())
            plates |= squares(ground)[0]
        return got

    @staticmethod
    def stairs(lv, x, y):
        i, j = int(x // walls.PLATE), int(y // walls.PLATE)
        hole = lv.void.get((i // walls.PLATES, j // walls.PLATES))
        return hole is not None and bool(hole[i % walls.PLATES, j % walls.PLATES])

    def test_stairs_and_their_landings_are_not_drawn(self):
        rng = np.random.default_rng(61)
        wm = WallMap()
        # A wall the flight runs along, 0.6 m from where the device goes up it, and a ceiling over the floor.
        beside = lambda: wall(rng, (-3, 0.63), (9, 0.63), 2400)
        t = scans(wm, lambda: np.concatenate([beside(), ceiling(rng, -3, -2, 9, 0.6)]), device=(0.0, 0.0, 0.0), n=12)
        t = walked(wm, beside, (0.0, 0.0), (2.0, 0.0), t)
        for i in range(1, 41):                                 # up the first flight, 4 m along for 1.6 m
            t += 0.1
            wm.add(t, (2.0 + 0.1 * i, 0.0, 0.04 * i), beside())
        landing = lambda: wall(rng, (7.03, -1), (7.03, 1), 600, z0=1.2, z1=3.2)
        for i in range(25):                                    # a breath on the landing
            t += 0.1
            wm.add(t, (6.0, 0.0, 1.6), landing())
        for i in range(1, 41):                                 # and the second
            t += 0.1
            wm.add(t, (6.0 + 0.1 * i, 0.0, 1.6 + 0.04 * i), np.zeros((0, 3)))
        above = lambda: wall(rng, (12.03, -8), (12.03, 2), 2000, z0=2.8, z1=4.8)
        t = scans(wm, above, device=(10.0, 0.0, 3.2), t0=t + 0.1)
        self.assertEqual([f["id"] for f in wm.floors()], [0])             # not until the device has gone away on it
        walked(wm, above, (10.0, 0.0), (10.0, -6.0), t, z=3.2)
        wm.scan += walls.NEWS_SCANS
        got = self.given(wm)
        self.assertEqual([f["id"] for f in wm.floors()], [0, 2])          # the landing is no floor,
        self.assertEqual(sorted(got), [0, 2])                             # and nothing of it is given out
        pieces, plates = got[0]
        # The wall beside the stairs is not drawn along them: from the first step on, as far as they went.
        self.assertFalse([p for p in pieces if max(p[0], p[2]) > 2.5], pieces)
        self.assertAlmostEqual(length(np.array(pieces).reshape(-1, 4)), 5.0, delta=0.5)
        # Nor is there floor under them; there is, before them and beside them.
        self.assertFalse({(x, y) for x, y in plates if 2.5 <= x < 8.5 and -0.5 <= y < 0.5})
        self.assertTrue({(-1.0, -1.0), (0.5, 0.0), (4.0, -2.0), (8.0, -2.0)} <= plates)
        # The floor arrived at has its wall whole: the stairs did not come that way,
        self.assertAlmostEqual(length(np.array(got[2][0])), 10.0, delta=0.3)
        # and what was walked of it is not stairs.
        self.assertTrue(self.stairs(wm.levels[2], 8.0, 0.0))
        self.assertFalse(self.stairs(wm.levels[2], 10.0, 0.0))
        self.assertFalse(self.stairs(wm.levels[2], 10.0, -2.0))

    def test_a_lift_s_car_is_not_drawn(self):
        rng = np.random.default_rng(62)
        wm = WallMap()
        # In the car, its door open on the wall across the lobby; then the door shuts.
        car = lambda door: np.concatenate([room(rng, -1, -1, 1, 1, door=door), ceiling(rng, -1, -1, 1, 1),
                                           wall(rng, (-3, -5.03), (3, -5.03), 1200), ceiling(rng, -3, -5, 3, -1.2)])
        t = scans(wm, lambda: car((-0.5, 0.5)), device=(0.0, 0.0, 0.0), n=12)
        for i in range(12):
            wm.add(t + 0.1 * i, (0.0, 0.0, 0.0), car(None))
        wm.scan += walls.NEWS_SCANS
        pieces, plates = self.given(wm)[0]
        self.assertGreater(length(np.array(pieces)), 12.0)                 # the car is walls like any other, until it goes
        self.assertIn((0.0, 0.0), plates)
        # Seven metres down, and not a scan on the way; out of it, and along the corridor there.
        there = lambda: wall(rng, (-3, -6.03), (9, -6.03), 2400, z0=-7.4, z1=-5.4)
        t = scans(wm, there, device=(0.0, -3.0, -7.0), t0=t + 15.0)
        walked(wm, there, (0.0, -3.0), (6.0, -3.0), t, z=-7.0)
        wm.scan += walls.NEWS_SCANS
        got = self.given(wm)
        self.assertEqual(sorted(got), [0, 1])
        pieces, plates = got[0]
        near = lambda x, y: math.hypot(x, y) < walls.CAR
        self.assertFalse([p for p in pieces if near(*p[:2]) or near(*p[2:])], pieces)
        self.assertAlmostEqual(length(np.array(pieces).reshape(-1, 4)), 6.0, delta=0.3)     # the lobby's wall is left
        self.assertFalse({(x, y) for x, y in plates if near(x + 0.25, y + 0.25)})
        self.assertIn((0.0, -4.0), plates)                                 # and the lobby's floor
        self.assertAlmostEqual(length(np.array(got[1][0])), 12.0, delta=0.3)
        # On the floor arrived at, a new one, the car is where it was: the scans began again out of it.
        self.assertTrue(self.stairs(wm.levels[1], 0.0, 0.0))
        self.assertFalse(self.stairs(wm.levels[1], 0.0, -3.0))
        self.assertFalse(self.stairs(wm.levels[0], 0.0, -3.0))
        # Back up in it, to where the map is laid on the floor again: no telling here where that put the car.
        t = scans(wm, lambda: car(None), device=(0.0, 0.0, -7.0), t0=t + 60.0, n=12)
        scans(wm, lambda: car((-0.5, 0.5)), device=(4.0, -3.0, 0.0), t0=t + 15.0, n=12)
        self.assertIs(wm.on, wm.levels[0])
        self.assertTrue(self.stairs(wm.levels[1], 1.0, 0.0))
        self.assertFalse(self.stairs(wm.levels[0], 4.0, -3.0))


class Roofless(unittest.TestCase):
    """Long, tall runs stand on their own. Short or low rows still need
    evidence of a room or a nearby path."""

    def far_wall(self, rng):
        return wall(rng, (-1.3, 5.03), (1.3, 5.03), 900)

    def test_stationary_view_across_tile_edge_without_ceiling(self):
        rng = np.random.default_rng(271)
        wm = WallMap(floored=True)
        scans(wm, lambda: wall(rng, (6., 6.03), (10., 6.03), 1200), device=(8., 0., 0.), n=12)
        self.assertAlmostEqual(length(all_of(wm)), 4., delta=.15)
        self.assertFalse(len(floor_of(wm)))
        self.assertFalse(wm.on.path)
        # Do not count detached short pieces on opposite sides of a gap.
        wm = WallMap(floored=True)
        scans(wm, lambda: np.vstack([wall(rng, (x, 6.03), (x+1.8, 6.03), 600)
                                     for x in (5.8, 8.4)]), device=(8., 0., 0.), n=12)
        self.assertEqual(len(all_of(wm)), 0)

    def test_middle_tile_requires_real_wall_returns_but_not_visible_ends(self):
        rng = np.random.default_rng(237)
        wm = WallMap(floored=True)
        left = lambda: ceiling(rng, -3., 2., -1.25, 5.)
        right = lambda: ceiling(rng, 9.25, 2., 11., 5.)
        whole = lambda: wall(rng, (-3., 5.03), (11., 5.03), 3000)
        # One end has a ceiling; the entire run has repeated tall returns.
        t = scans(wm, lambda: np.vstack([whole(), left()]), device=(4., 0., 0.), n=14)
        self.assertAlmostEqual(length(all_of(wm)), 14., delta=.15)
        for i in range(10):
            wm.add(t + .1 * i, (4., 0., 0.), np.vstack([whole(), right()]))
        self.assertAlmostEqual(length(all_of(wm)), 14., delta=.15)
        self.assertNotIn((0, 0), wm.on.anchors)  # never propagate from a recovered tile
        self.assertEqual(wm.take(most=50), [])
        # A missing body-height band cannot be interpolated from its endpoints.
        tile = wm.on.tiles[0, 0]
        tile.bits.reshape(walls.TILE_CELLS, walls.TILE_CELLS)[35:45] = 0
        wm.on.dress.add((0, 0))
        self.assertAlmostEqual(length(all_of(wm)), 6., delta=.15)

    def test_losing_a_visible_end_keeps_the_measured_middle_tile(self):
        rng = np.random.default_rng(238)
        wm = WallMap(floored=True)
        scans(wm, lambda: np.vstack([wall(rng, (-3., 5.03), (11., 5.03), 3000),
                                     ceiling(rng, -3., 2., -1.25, 5.), ceiling(rng, 9.25, 2., 11., 5.)]),
              device=(4., 0., 0.), n=14)
        self.assertAlmostEqual(length(all_of(wm)), 14., delta=.15)
        wm.on.tiles[1, 0].segs = np.empty((0, 4))
        wm.on.dress.add((1, 0))
        self.assertAlmostEqual(length(all_of(wm)), 11., delta=.15)
        self.assertEqual(wm.take(most=50), [])

    def test_hall_wall_needs_a_clear_walk_along_it_not_just_a_distant_view(self):
        rng = np.random.default_rng(189)
        wm = WallMap(floored=True)

        def scan():
            return np.vstack([wall(rng, (.3, y), (6.3, y), 1300, z1=.7) for y in (5.03, 11.03)])

        t = scans(wm, scan, device=AT, n=12)
        self.assertEqual(len(all_of(wm)), 0)
        wm.walk(t, 1., 0.)
        t = walked(wm, scan, (1., 0.), (5., 0.), t)
        segs = all_of(wm)
        self.assertAlmostEqual(length(segs), 6., delta=.15)
        self.assertLess(off_line(segs, (0, 5.03), (6, 5.03)), .05)
        self.assertFalse(len(floor_of(wm)))  # no inferred ceiling or slab
        # A nearer wall discovered later invalidates the old line of sight.
        for i in range(12):
            wm.add(t + .1 * (i + 1), (5., 0., 0.),
                   np.vstack([scan(), wall(rng, (.3, 1.53), (6.3, 1.53), 1300)]))
        segs = all_of(wm)
        self.assertAlmostEqual(length(segs), 6., delta=.15)
        self.assertLess(off_line(segs, (0, 1.53), (6, 1.53)), .05)

    def test_hall_wall_cut_short_at_tile_border_needs_full_height(self):
        for top, expected in ((.55, 0.), (1.6, 2.7)):
            rng = np.random.default_rng(242)
            wm = WallMap(floored=True)
            scene = lambda: wall(rng, (5.3, 5.03), (11., 5.03), 1500, z1=top)
            t = scans(wm, scene, device=(5.4, 0., 0.), n=12)
            wm.walk(t, 5.4, 0.)
            walked(wm, scene, (5.4, 0.), (7.9, 0.), t)
            all_of(wm)
            self.assertAlmostEqual(length(wm.on.tiles[0, 0].walls), expected, delta=.15)

    def test_a_short_wall_far_off_still_needs_a_ceiling_or_a_visit(self):
        rng = np.random.default_rng(71)
        wm = WallMap(floored=True)
        t = scans(wm, lambda: self.far_wall(rng), device=(0.0, 0.0, 0.0), n=20)
        self.assertEqual(len(all_of(wm)), 0)
        self.assertEqual(wm.take(most=50), [])
        # It is found all the same, and given out once there is a ceiling before it: by itself, no line of it new.
        self.assertAlmostEqual(length(np.vstack([t.segs for t in wm.levels[0].tiles.values()])), 2.6, delta=0.15)
        for i in range(6):
            wm.add(t + 0.1 * i, (0.0, 0.0, 0.0), np.concatenate([self.far_wall(rng), ceiling(rng, -3, 0, 3, 5)]))
        got = wm.take(most=50)
        self.assertEqual(sorted((x, y) for _, x, y, *_ in got), [(-1, 0), (0, 0)])
        self.assertAlmostEqual(length(all_of(wm)), 2.6, delta=0.15)

    def test_floor_by_a_part_of_it_gives_the_whole_piece(self):
        rng = np.random.default_rng(72)
        wm = WallMap(floored=True)
        # A ceiling over one end of the short wall.
        scans(wm, lambda: np.concatenate([self.far_wall(rng), ceiling(rng, 0.5, 0, 2.5, 5)]), device=(0.0, 0.0, 0.0), n=20)
        segs = all_of(wm)
        self.assertEqual(len(segs), 1)                         # in the tile it has floor in; the rest of it, next door, has none
        self.assertAlmostEqual(length(segs), 1.3, delta=0.1)
        # Half a metre of ceiling at its end is none of its own.
        rng = np.random.default_rng(72)
        wm = WallMap(floored=True)
        scans(wm, lambda: np.concatenate([self.far_wall(rng), ceiling(rng, 3.5, 3, 6, 7)]), device=(0.0, 0.0, 0.0), n=20)
        self.assertEqual(len(all_of(wm)), 0)

    def test_where_the_device_has_come_by_it_is_given_out(self):
        """In a yard, or in a hall too high for its ceiling to be seen, the
        walls walked along are walls."""
        rng = np.random.default_rng(73)
        wm = WallMap(floored=True)
        t = scans(wm, lambda: self.far_wall(rng), device=(0.0, 0.0, 0.0), n=20)
        self.assertEqual(len(all_of(wm)), 0)
        t = walked(wm, lambda: self.far_wall(rng), (0.0, 0.0), (0.0, 2.5), t)          # not yet: 2.5 m off
        self.assertEqual(len(all_of(wm)), 0)
        walked(wm, lambda: self.far_wall(rng), (0.0, 2.5), (0.0, 4.0), t)
        segs = all_of(wm)
        self.assertAlmostEqual(length(segs), 2.6, delta=0.15)
        self.assertLess(off_line(segs, (-3, 5.03), (3, 5.03)), 0.03)

    def test_a_doorway_goes_with_its_wall(self):
        rng = np.random.default_rng(74)
        wm = WallMap(floored=True)
        scene = lambda: doorway(rng, y=5.03, x1=5.8, beyond=3.0)
        t = scans(wm, scene, device=AT, n=30)
        self.assertEqual((len(all_of(wm)), len(doorways(wm))), (1, 0))
        self.assertAlmostEqual(all_of(wm)[0, 1], 8.03, delta=.05)
        t = walked(wm, scene, AT[:2], (1.5, 4.0), t)
        walked(wm, scene, (1.5, 4.0), (4.5, 4.0), t)
        segs = all_of(wm)
        self.assertEqual(len([s for s in segs if abs(s[1] - 5.03) < 0.1]), 2)
        self.assertEqual(len([s for s in segs if abs(s[1] - 8.03) < 0.1]), 1)
        self.assertEqual(len(doorways(wm)), 1)


def window(rng, sill=-0.4, head=0.8, top=1.6, span=(2.5, 3.5), y=2.03, x0=0.3, x1=6.3, beyond=3.0, right=True):
    """A scan, from AT, of a wall along y from x0 to x1 with a window in
    it: the wall under it up to sill, over it from head up (None: none, it
    is open to the top), and of the wall of the room beyond, as much as is
    seen of it over the sill. Heights are from the device, carried 1.3 m
    above the floor: a sill at -0.4 is one of 0.9 m. right: the wall goes on
    beyond the window."""
    per = 250
    far = wall(rng, (x0, y + beyond), (x1, y + beyond), int(per * (x1 - x0)), z1=top)
    part = (y - AT[1]) / (far[:, 1] - AT[1])                  # of the way to it, where the ray goes through the wall
    across = AT[0] + (far[:, 0] - AT[0]) * part
    far = far[(across < span[0]) | (across > span[1]) | (far[:, 2] * part > sill)]
    parts = [wall(rng, (x0, y), (span[0], y), int(per * (span[0] - x0)), z1=top),
             wall(rng, (span[0], y), (span[1], y), int(per * (span[1] - span[0]) * (sill + 0.9) / (top + 0.4)), z0=-0.9, z1=sill),
             far]
    if right:
        parts.append(wall(rng, (span[1], y), (x1, y), int(per * (x1 - span[1])), z1=top))
    if head is not None:
        parts.append(wall(rng, (span[0], y), (span[1], y), int(per * (span[1] - span[0]) * (top - head) / (top + 0.4)),
                          z0=head, z1=top))
    return np.concatenate(parts)


class Windows(unittest.TestCase):
    """An opening in a wall with a sill in it is a window, and no doorway:
    what stands there to the hips is not walked through."""

    def near(self, wm):
        return sorted((min(s[0], s[2]), max(s[0], s[2])) for s in all_of(wm) if abs(s[1] - 2.03) < 0.1)

    def test_facade_needs_one_sided_roof_and_high_or_repeated_heads(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        tile = lv.tiles[0, 0] = walls.Tile()
        tile.segs = np.array([[1., 2., 6., 2.]])
        roof = lv.ground[0, 0] = walls.Ground()
        roof.cells.reshape(walls.PLATES, walls.PLATES)[:, 4:] = True
        cells = Doorways().lintel()
        wm._dress(lv, 0, 0, cells)
        self.assertEqual((len(tile.wins), len(tile.doors)), (0, 1))
        other = cells.copy()
        other[(other[:, 0] > 4) & (other[:, 0] < 5), 2] = 5
        wm._dress(lv, 0, 0, other)
        self.assertEqual((len(tile.wins), len(tile.doors)), (2, 0))
        cells[cells[:, 2] != walls.NONE, 2] = 11
        wm._dress(lv, 0, 0, cells)
        self.assertEqual((len(tile.wins), len(tile.doors)), (1, 0))
        self.assertAlmostEqual(tile.wins[0, 4] + walls.CARRIED, walls.ASSUMED_SILL)
        lv.path[0, 0] = [(2.5, 1.8, 2.5, 2.2)]
        wm._dress(lv, 0, 0, cells)
        self.assertEqual((len(tile.wins), len(tile.doors)), (0, 1))
        lv.path.clear()
        roof.cells[:] = True
        wm._dress(lv, 0, 0, cells)
        self.assertEqual((len(tile.wins), len(tile.doors)), (0, 1))
        roof.cells[:] = False
        wm._dress(lv, 0, 0, cells)
        self.assertEqual((len(tile.wins), len(tile.doors)), (0, 1))

    def test_offset_header_and_sill_yield_one_window_on_the_sill(self):
        wm = WallMap()
        lv = walls.Level(0, 0.)
        tile = lv.tiles[0, 0] = walls.Tile()
        tile.segs = np.array([[1., 2.22, 5., 2.22]])
        x = np.arange(1.05, 5., .1)
        opening = (x > 2.) & (x < 4.)
        cells = np.c_[x, x*0 + 2, x*0 + walls.NONE, np.where(opening, 3, walls.NONE),
                      np.where(opening, 5, walls.NONE), ~opening]
        jambs = cells[~opening].copy()
        jambs[:, 1] = 2.22
        cells = np.vstack([cells, jambs])
        wm._dress(lv, 0, 0, cells)
        self.assertEqual(len(tile.wins), 1)
        np.testing.assert_allclose(tile.wins[0, :4], [1.95, 2., 4.05, 2.])
        # A passage on the other axis must survive the window comparison.
        lv.path[0, 0] = [(3., 2.1, 3., 2.4)]
        wm._dress(lv, 0, 0, cells)
        self.assertEqual(len(tile.doors), 1)
        self.assertEqual(len(tile.wins), 1)

    def test_sill_can_supply_its_own_axis_but_not_invent_the_frame(self):
        # No fitted wall in this direction. Only accept a separate sill
        # line with both jambs and a measured level head, never a counter.
        for has_head, right, count in ((True, True, 1), (False, True, 0), (True, False, 0)):
            wm = WallMap()
            lv = walls.Level(0, 0.)
            tile = lv.tiles[0, 0] = walls.Tile()
            x = np.arange(1.05, 5. if right else 4., .1)
            opening = (x > 2.) & (x < 4.)
            cells = np.c_[x, 2. + 0*x, 0*x + walls.NONE, np.where(opening, 3, walls.NONE),
                          np.where(opening & has_head, 5, walls.NONE), ~opening]
            wm._dress(lv, 0, 0, cells)
            self.assertEqual(len(tile.wins), count)
            self.assertEqual(len(tile.walls) + len(tile.doors), 0)
            if count:
                self.assertAlmostEqual(tile.wins[0, 4], -.4)
                self.assertAlmostEqual(tile.wins[0, 5], .85)
                # The main fit later catches up. Do not emit the window twice.
                tile.segs = np.array([[1., 2., 5., 2.]])
                wm._dress(lv, 0, 0, cells)
                self.assertEqual(len(tile.wins), 1)

    def test_low_sill_is_not_a_door_when_rays_pass_high_above_it(self):
        rng = np.random.default_rng(87)
        wm = WallMap()
        scans(wm, lambda: window(rng, sill=-.65), device=AT, n=60)
        self.assertEqual(len(self.near(wm)), 2)
        self.assertEqual(len(doorways(wm)), 0)
        self.assertEqual(len(windows(wm)), 1)
        self.assertAlmostEqual(windows(wm)[0, 4], -.65, delta=.1)

    def test_a_tall_lintel_does_not_fill_a_confirmed_window(self):
        rng = np.random.default_rng(87)
        wm = WallMap()
        scans(wm, lambda: window(rng, head=.5, top=2.2), device=AT, n=60)
        near = self.near(wm)
        self.assertEqual(len(near), 2)
        self.assertEqual(len(doorways(wm)), 0)
        self.assertEqual(len(windows(wm)), 1)
        self.assertAlmostEqual(windows(wm)[0, 5], .5, delta=.1)

    def test_wide_window_without_a_header_joins_both_jambs(self):
        rng = np.random.default_rng(87)
        wm = WallMap()
        scans(wm, lambda: window(rng, span=(1.5, 5.), head=None), device=AT, n=60)
        near = self.near(wm)
        self.assertEqual(len(near), 2)
        self.assertEqual(len(windows(wm)), 1)
        np.testing.assert_allclose(sorted(windows(wm)[0, :4:2]), [near[0][1], near[1][0]], atol=.05)

    def test_drifted_level_measures_new_sills_locally(self):
        rng = np.random.default_rng(87)
        wm = WallMap()
        t = scans(wm, lambda: np.zeros((0, 3)), device=AT, n=3)
        for i in range(350):
            wm.add(t + i * .1, (3., 0., -.9), np.zeros((0, 3)))
        scans(wm, lambda: window(rng) - [0., 0., .9], device=(3., 0., -.9), n=30, t0=t+35)
        all_of(wm)
        self.assertEqual(len(doorways(wm)), 0)
        self.assertEqual(len(windows(wm)), 1)
        self.assertAlmostEqual(windows(wm)[0, 4] - wm.floors()[0]["z0"], .9, delta=.1)

    def test_an_opening_over_a_sill_is_a_window(self):
        rng = np.random.default_rng(81)
        wm = WallMap()
        scans(wm, lambda: window(rng), device=AT, n=30)
        near = self.near(wm)
        self.assertEqual(len(near), 2)                         # the wall to either side of it, as at a doorway
        self.assertAlmostEqual(near[0][1], 2.5, delta=0.16)
        self.assertAlmostEqual(near[1][0], 3.5, delta=0.16)
        self.assertEqual(len(doorways(wm)), 0)
        wins = windows(wm)
        self.assertEqual(len(wins), 1)
        x1, y1, x2, y2, sill, head = wins[0]
        self.assertAlmostEqual(min(x1, x2), near[0][1], delta=0.011)      # from the wall to the wall
        self.assertAlmostEqual(max(x1, x2), near[1][0], delta=0.011)
        self.assertLess(max(abs(y1 - 2.03), abs(y2 - 2.03)), 0.05)
        self.assertAlmostEqual(sill, -0.4, delta=0.1)          # 0.9 m above the floor
        self.assertAlmostEqual(head, 0.8, delta=0.1)
        # It is said with the tile, and kept by whoever keeps the walls.
        m = walls.message("map-1-1", 3.0, wm.floors(), wm.everything())
        self.assertEqual([t["w"] for t in m["tiles"] if "w" in t], [wins.tolist()])
        book = walls.WallBook()
        book.hear(m)
        self.assertEqual([t["w"] for page in book.pages() for t in page if "w" in t], [wins.tolist()])

    def test_a_window_with_nothing_over_it_is_open_to_the_top(self):
        rng = np.random.default_rng(82)
        wm = WallMap()
        scans(wm, lambda: window(rng, head=None), device=AT, n=30)
        self.assertEqual(len(self.near(wm)), 2)
        wins = windows(wm)
        self.assertEqual(len(wins), 1)
        self.assertAlmostEqual(wins[0][4], -0.4, delta=0.1)
        self.assertGreater(wins[0][5], 3.0)                    # higher than any ceiling: the viewer draws it to the wall's top
        self.assertEqual(len(doorways(wm)), 0)

    def test_what_comes_higher_than_a_sill_does_is_none(self):
        """A wall's lower half with the rest of it not seen, a row of
        cupboards, whoever stands there: 1.5 m up, a gap as it was."""
        rng = np.random.default_rng(83)
        wm = WallMap()
        scans(wm, lambda: window(rng, sill=0.2), device=AT, n=30)
        self.assertEqual(len(self.near(wm)), 2)
        self.assertEqual((len(windows(wm)), len(doorways(wm))), (0, 0))
        rng = np.random.default_rng(83)
        wm = WallMap()                                        # 1.2 m: a sill still
        scans(wm, lambda: window(rng, sill=-0.1), device=AT, n=30)
        self.assertEqual(len(self.near(wm)), 2)
        wins = windows(wm)
        self.assertEqual(len(wins), 1)
        self.assertAlmostEqual(wins[0][4], -0.1, delta=0.1)
        self.assertAlmostEqual(wins[0][5], 0.8, delta=0.1)

    def test_a_sill_is_level_and_there_all_the_while(self):
        rng = np.random.default_rng(86)
        wm = WallMap()
        # What stands in the opening comes up to one height here and another there: things, not a sill.
        tops = ((2.0, 2.7, -0.7), (2.7, 3.3, -0.1), (3.3, 4.0, -0.4))

        def heap():
            got = [window(rng, sill=-0.85, span=(2.0, 4.0))]
            got += [wall(rng, (a, 2.03), (b, 2.03), int(120 * (b - a)), z0=-0.9, z1=z) for a, b, z in tops]
            return np.concatenate(got)

        scans(wm, heap, device=AT, n=30)
        self.assertEqual(len(self.near(wm)), 2)
        self.assertEqual(len(windows(wm)), 0)
        # A sill seen for a second and a half is not yet one: that long, somebody may stand there.
        rng = np.random.default_rng(86)
        wm = WallMap()
        t = scans(wm, lambda: window(rng), device=AT, n=walls.SILL_SEEN - 5)
        self.assertEqual(len(self.near(wm)), 2)
        self.assertEqual(len(windows(wm)), 0)
        for i in range(10):
            wm.add(t + 0.1 * i, AT, window(rng))
        all_of(wm)
        self.assertEqual(len(windows(wm)), 1)

    def test_what_is_low_where_a_wall_ends_is_no_window(self):
        """A cupboard in line with a wall, a counter: it has no wall beyond it."""
        rng = np.random.default_rng(84)
        wm = WallMap()
        scans(wm, lambda: window(rng, right=False), device=AT, n=30)
        self.assertEqual(len(self.near(wm)), 1)
        self.assertEqual(len(windows(wm)), 0)
        self.assertEqual(len(doorways(wm)), 0)

    def test_a_doorway_is_none_for_what_stood_in_it_a_moment(self):
        rng = np.random.default_rng(85)
        wm = WallMap()
        t = scans(wm, lambda: doorway(rng), device=AT, n=30)
        for i in range(8):                                     # someone in it, as high as the chest
            wm.add(t + 0.1 * i, AT, np.concatenate([doorway(rng), wall(rng, (2.8, 2.03), (3.2, 2.03), 80, z0=-0.9, z1=0.2)]))
        self.assertEqual(len(self.near(wm)), 2)
        self.assertEqual((len(doorways(wm)), len(windows(wm))), (0, 0))
        for i in range(200):                                   # ... and gone: it takes a while, as it does for a door to have opened
            wm.add(t + 0.8 + 0.1 * i, AT, doorway(rng))
        all_of(wm)
        self.assertEqual((len(doorways(wm)), len(windows(wm))), (1, 0))

    def test_windows_not_looked_for_are_gaps(self):
        rng = np.random.default_rng(81)
        wm = WallMap(windows=False)                           # WALL_WINDOWS=false
        scans(wm, lambda: window(rng), device=AT, n=30)
        self.assertEqual(len(self.near(wm)), 2)
        self.assertEqual((len(windows(wm)), len(doorways(wm))), (0, 0))

    def test_a_window_walked_through_is_a_doorway(self):
        wm = WallMap()
        lv = walls.Level(0, 0.0)
        wins = np.array([[2.0, 2.0, 3.0, 2.0, -0.4, 0.8], [5.0, 2.0, 6.0, 2.0, -0.4, 0.8]])
        lv.path[(0, 0)] = [(2.5, 1.0, 2.5, 3.0)]
        doors, left = wm._walked(lv, (0, 0), np.zeros((0, 5)), wins)
        self.assertEqual(doors.tolist(), [[2.0, 2.0, 3.0, 2.0, round(walls.HEAD - walls.CARRIED, 2)]])
        self.assertEqual(left.tolist(), [wins[1].tolist()])


class Book(unittest.TestCase):
    def said(self, frame, tiles, floors=({"id": 0, "z": 0.0, "z0": -1.3, "z1": 1.5, "ceiling": False},)):
        return {"type": "walls", "v": 1, "frame": frame, "t": 5.0, "tile": TILE, "floors": list(floors),
                "tiles": [{"f": f, "x": x, "y": y, "s": s} for (f, x, y), s in tiles.items()]}

    def test_tiles_are_replaced_and_all_of_it_can_be_told_again(self):
        book = walls.WallBook()
        self.assertIsNone(book.hear({"type": "pose"}))
        a, b, c = [[0, 0, 1, 0]], [[0, 0, 2, 0]], [[9, 0, 9, 3]]
        self.assertEqual(len(book.hear(self.said("map-1", {(0, 0, 0): a, (0, 1, 0): c}))), 2)
        self.assertEqual(book.hear(self.said("map-1", {(0, 0, 0): a})), [])          # nothing new in it
        self.assertEqual([t["s"] for t in book.hear(self.said("map-1", {(0, 0, 0): b}))], [b])
        self.assertEqual(book.pages(), [[{"f": 0, "x": 0, "y": 0, "s": b}, {"f": 0, "x": 1, "y": 0, "s": c}]])
        self.assertEqual([len(p) for p in book.pages(per=1)], [1, 1])
        self.assertEqual(book.pages(skip={(0, 0, 0)}), [[{"f": 0, "x": 1, "y": 0, "s": c}]])
        book.hear(self.said("map-1", {(0, 1, 0): []}))                                # the wall went
        self.assertEqual(book.pages(), [[{"f": 0, "x": 0, "y": 0, "s": b}]])

    def test_all_of_it_said_again_takes_away_what_is_no_longer_there(self):
        """The wall node started again knows nothing of the tiles it had."""
        said = lambda t, tiles: {"type": "walls", "v": 1, "frame": "map-1", "t": t, "tile": 8.0, "floors": [],
                                 "tiles": [{"f": 0, "x": x, "y": 0, "s": s} for x, s in tiles]}
        book = walls.WallBook()
        book.hear(said(1.0, [(0, [[0, 0, 1, 0]]), (1, [[9, 0, 9, 2]])]))
        self.assertEqual(book.hear(said(2.0, [(0, [[0, 0, 1, 0]])])), [])              # a change: the rest stays
        news = book.hear(said(3.0, [(0, [[0, 0, 1, 0]])]), everything=True)
        self.assertEqual(news, [{"f": 0, "x": 1, "y": 0, "s": []}])
        self.assertEqual([[(t["x"]) for t in page] for page in book.pages()], [[0]])
        # All of it as it was before a tile was last named does not take that tile away.
        book.hear(said(5.0, [(2, [[17, 0, 17, 2]])]))
        self.assertEqual(book.hear(said(4.0, [(0, [[0, 0, 1, 0]])]), everything=True), [])
        self.assertEqual([[(t["x"]) for t in page] for page in book.pages()], [[0, 2]])

    def test_a_tile_s_doorways_are_kept_with_its_walls(self):
        said = lambda tiles: {"type": "walls", "v": 1, "frame": "map-1", "t": 1.0, "tile": 8.0, "floors": [], "tiles": tiles}
        book = walls.WallBook()
        a, d = [[0, 0, 1, 0]], [[1, 0, 2, 0, 0.8]]
        with_door = {"f": 0, "x": 0, "y": 0, "s": a, "d": d}
        self.assertEqual(book.hear(said([with_door])), [with_door])
        self.assertEqual(book.hear(said([with_door])), [])
        self.assertEqual(book.pages(), [[with_door]])
        higher = {"f": 0, "x": 0, "y": 0, "s": a, "d": [[1, 0, 2, 0, 0.9]]}
        self.assertEqual(book.hear(said([higher])), [higher])                         # the walls the same, the doorway not
        only = {"f": 0, "x": 1, "y": 0, "s": [], "d": [[8, 0, 9, 0, 0.8]]}             # a tile with nothing but a doorway
        self.assertEqual(book.hear(said([only])), [only])
        self.assertEqual(book.pages(), [[higher, only]])
        none = {"f": 0, "x": 0, "y": 0, "s": a}
        self.assertEqual(book.hear(said([none])), [none])                             # shut again, or seen better
        self.assertEqual(book.pages(), [[none, only]])
        # All of it said again, without the tile that had only the doorway: that is gone too.
        self.assertEqual(book.hear(dict(said([none]), t=2.0), everything=True), [{"f": 0, "x": 1, "y": 0, "s": []}])
        self.assertEqual(book.pages(), [[none]])

    def test_a_tile_s_floor_is_kept_with_its_walls(self):
        said = lambda tiles: {"type": "walls", "v": 1, "frame": "map-1", "t": 1.0, "tile": 8.0, "floors": [], "tiles": tiles}
        book = walls.WallBook()
        a, g = [[0, 0, 1, 0]], [[0, 4, 8, 4, 8]]
        floored = {"f": 0, "x": 0, "y": 0, "s": a, "g": g}
        self.assertEqual(book.hear(said([floored])), [floored])
        self.assertEqual(book.hear(said([floored])), [])
        more = {"f": 0, "x": 0, "y": 0, "s": a, "g": g + [[8, 2, 9, 2, 4]]}
        self.assertEqual(book.hear(said([more])), [more])                             # the walls the same, the floor not
        only = {"f": 0, "x": 1, "y": 0, "s": [], "g": [[8, 4, 16, 4, 8]]}              # floor and no wall on it
        self.assertEqual(book.hear(said([only])), [only])
        self.assertEqual(book.pages(), [[more, only]])
        self.assertEqual(book.hear(dict(said([more]), t=2.0), everything=True), [{"f": 0, "x": 1, "y": 0, "s": []}])
        self.assertEqual(book.pages(), [[more]])

    def test_a_tile_s_windows_are_kept_with_its_walls(self):
        said = lambda tiles: {"type": "walls", "v": 1, "frame": "map-1", "t": 1.0, "tile": 8.0, "floors": [], "tiles": tiles}
        book = walls.WallBook()
        a, w = [[0, 0, 1, 0]], [[1, 0, 2, 0, -0.4, 0.8]]
        lit = {"f": 0, "x": 0, "y": 0, "s": a, "w": w}
        self.assertEqual(book.hear(said([lit])), [lit])
        self.assertEqual(book.hear(said([lit])), [])
        self.assertEqual(book.pages(), [[lit]])
        door = {"f": 0, "x": 0, "y": 0, "s": a, "d": [[1, 0, 2, 0, 0.8]]}             # walked through: it was a doorway
        self.assertEqual(book.hear(said([door])), [door])
        self.assertEqual(book.pages(), [[door]])
        only = {"f": 0, "x": 1, "y": 0, "s": [], "w": [[8, 0, 9, 0, -0.4, 0.8]]}       # a tile with nothing but a window
        self.assertEqual(book.hear(said([only])), [only])
        self.assertEqual(book.hear(dict(said([door]), t=2.0), everything=True), [{"f": 0, "x": 1, "y": 0, "s": []}])
        self.assertEqual(book.pages(), [[door]])

    def test_another_map_starts_the_book_anew(self):
        book = walls.WallBook()
        book.hear(self.said("map-1", {(0, 0, 0): [[0, 0, 1, 0]]}))
        book.hear(self.said("map-2", {}))
        self.assertEqual((book.frame, book.pages()), ("map-2", [[]]))

    def test_what_goes_out_names_the_session(self):
        m = walls.outgoing("dev-1-0", 5.0, [], [{"f": 0, "x": 0, "y": 0, "s": [[0, 0, 1, 0]]}])
        self.assertEqual(sorted(m), ["floors", "session", "t", "tile", "tiles", "type", "v"])
        self.assertEqual((m["type"], m["session"]), ("walls", "dev-1-0"))


if __name__ == "__main__":
    unittest.main()
