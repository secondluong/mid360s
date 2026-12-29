"""Offline two-ride check. Approximate wall bands, not a full Point-LIO run.
Neither the final position nor an assumed zero closure is used for fitting.
"""

import argparse
import math
from pathlib import Path

import numpy as np

import map_frame as mf
from replay_floor import keys, transform
from replay_lift_return import read_log, resting, visit


def undo_fits(poses, fits):
    """Undo the already published corrections, last one first."""
    result = poses.copy()
    for row in reversed(fits):
        x, y, _, degrees, dx, dy = map(float, row[8:14])
        i = np.searchsorted(result[:, 0], float(row[1]), side="right")
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        result[i:, 1:3] = (result[i:, 1:3] - (x+dx, y+dy)) @ np.array([[c, -s], [s, c]]) + (x, y)
        # Z correction isn't in loop1. Remove the one-sample step only
        # for reconstructing the wall slice, not for estimating accuracy.
        result[i:, 3] -= result[i, 3]-result[i-1, 3]
    return result


def history(poses, left, boarded, pivot, fit):
    """Experimental only. Distribute closure over horizontal travel rather
    than elapsed time. Never move Z or overwrite a recorded trajectory."""
    i, j = np.searchsorted(poses[:, 0], (left, boarded))
    if not 0 <= i < j < len(poses):
        raise ValueError("incomplete approach")
    ds = np.linalg.norm(np.diff(poses[i:j+1, 1:3], axis=0), axis=1)
    if not np.isfinite(ds).all() or ds.max() > 1.:
        raise ValueError("discontinuous approach")
    travel = np.cumsum(np.where(ds > .03, ds, 0.))
    if travel[-1] < 50.:
        raise ValueError("not a long walk")
    share = np.zeros(len(poses))
    share[i+1:j+1] = travel/travel[-1]
    share[j+1:] = 1.
    yaw, dx, dy, _ = fit
    move = mf.shift_frame(mf.IDENTITY, yaw, pivot, (dx, dy, 0.))
    anchor = poses[j, 1:3]
    offset = np.asarray(mf.move_point(move, *anchor, 0.)[:2]) - anchor
    # Spread the translation along the walk. Apply the new instance's
    # yaw only from boarding, about the boarding position.
    corrected = poses.copy()
    corrected[:, 1:3] += share[:, None]*offset
    c, s = math.cos(yaw), math.sin(yaw)
    corrected[j:, 1:3] += (poses[j:, 1:3]-anchor) @ np.array([[c-1, s], [-s, c-1]])
    return corrected


def check_later(bags, t0, track, floor, fits, pivot, fit):
    """Score both placements on the same later points; no fitting on them."""
    start = float(fits[-1][1])+1.
    test = [p[(p[:, 2] > at[2]+.2) & (p[:, 2] < at[2]+.85), :2]
            for _, at, p in visit(bags, t0, track, start, start+9.)]
    if len(test) < 80:
        raise ValueError("missing independent validation scans")
    walls = np.concatenate(test)
    baseline = walls
    for row in fits:
        x, y, _, degrees, dx, dy = map(float, row[8:14])
        baseline = transform(baseline, np.array([x, y]), (math.radians(degrees), dx, dy, 0.))
    proposed = transform(walls, pivot[:2], fit)
    ref = np.fromiter(floor.band, np.int64)
    near = np.unique(np.concatenate([ref+d for d in (0, 1, -1, 1 << 32, -(1 << 32))]))
    return [np.isin(keys(xy), near).mean() for xy in (baseline, proposed)]


def replay(folder, output=None):
    path = folder/"elevator-log/ride-1798357038.csv"
    t0, poses = read_log(path)
    with path.open() as f:
        rows = [l.strip().split(",") for l in f if l.startswith(("loop1,", "e,", "arrive1,"))]
    fits = [r for r in rows if r[0] == "loop1"]
    starts = [float(r[3]) for r in rows if r[0] == "e" and r[2] == "start"]
    stops = [float(r[3]) for r in rows if r[0] == "e" and r[2] == "stop"]
    exits = [float(r[1]) for r in rows if r[0] == "arrive1"]
    if not (len(starts) == len(stops) == len(exits) == len(fits) == 2 and fits[0][6] == "boundary"
            and float(fits[0][-1])-float(fits[0][-2]) > mf.LoopCheck.MARGIN):
        raise ValueError("expected the two recorded rides and clipped placements")
    track = undo_fits(poses, fits)
    bags = sorted((folder/"bags").glob("*.bag"))
    old, current = [resting(track, t-2, t) for t in starts]
    floor = mf.Floor(old[2])
    for i, (_, at, points) in enumerate(visit(bags, t0, track, 32.3, starts[0]-.3)):
        if i % 2 == 0:
            floor.add(points, at[2], 0, at[:2])
            floor.band.update(mf.wall_cells(points, at[2], .85).tolist())
    shaft = mf.returning_shaft([old], current, current[2]+stops[1], [floor])
    if shaft is None:
        raise ValueError("shaft not eligible")
    exit_t = exits[1]
    views = list(visit(bags, t0, track, exit_t-11.6, exit_t+10.))
    previous = None
    for a, b in [(exit_t-4., exit_t), (exit_t, exit_t+10.)]:
        scans = [row for row in views if a <= row[0] < b]
        if len(scans) < .9*(b-a)*10:
            raise ValueError("missing lobby scans")
        pivot = scans[-1][1]
        xyz = np.concatenate([r[2] for r in scans])
        status, fit, stats = mf.shaft_fit(floor.band, xyz, pivot, shaft, previous)
        print("view", round(a, 1), status, "yaw dx dy support", np.round([math.degrees(fit[0]), *fit[1:]], 3),
              "cells score rival shaft_gap", np.round(stats, 3))
        if status != ("pending" if previous is None else "confirmed"):
            raise ValueError("unverified return: "+status)
        previous = pivot, fit
    corrected = history(track, exits[0], starts[1], pivot, fit)
    corrected[:, 3] = poses[:, 3]
    gaps = []
    for data in (poses, corrected):
        a, b = [resting(data, t-2, t) for t in starts]
        gaps.append(math.dist(a[:2], b[:2]))
    print("boarding XY separation (not ground truth) %.3f -> %.3f m" % tuple(gaps))
    scores = check_later(bags, t0, track, floor, fits, pivot, fit)
    print("held-out wall overlap %.3f -> %.3f" % tuple(scores))
    if not scores[1] > scores[0]:
        raise ValueError("later walls do not support the change")
    if output:
        with output.open("x") as f:
            np.savetxt(f, np.column_stack((poses, corrected[:, 1:3])), delimiter=",", fmt="%.5f",
                       header="t,recorded_x,recorded_y,z,trial_x,trial_y")
    return gaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    before, after = replay(args.folder, args.output)
    if args.check and not (3.8 < before < 4.3 and after < 1.):
        raise SystemExit("unexpected shaft projection")
